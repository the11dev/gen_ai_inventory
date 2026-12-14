"""Single Gemini tool-calling Inventory Agent with retry and deterministic fallback."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from google import genai
from google.genai import types

from src.config import (
    AGENT_HARD_CAP_LOOPS,
    AGENT_MIN_LOOPS,
    DEFAULT_AGENT_MAX_LOOPS,
    get_agent_max_loops,
    get_gemini_api_key,
    get_gemini_model,
)
from src.inventory.tools import TOOL_DECLARATIONS, TOOL_REGISTRY

SYSTEM_PROMPT = """You are an Inventory Decision-Support Assistant for retail demand & inventory planning.
Rules:
1. ALL numbers must come from tool results. NEVER invent, estimate, or calculate numbers yourself.
2. You only recommend actions; NEVER claim to place orders or change prices.
3. If required information (such as which product item_id, e.g. FOODS_1_018) is missing, ask the user instead of guessing.
4. State hypothetical scenarios (what-if simulations) and assumptions (synthetic costs/stock, assumed price elasticity) clearly.
5. Keep answers concise and clear, highlighting the key figures and the reason."""

MAX_RETRIES = 3


@dataclass
class AgentResult:
    answer_text: str
    tools_called: list[dict[str, Any]] = field(default_factory=list)
    used_fallback: bool = False
    error: str | None = None
    termination_reason: str = "completed"
    loops_used: int = 0
    max_loops: int = DEFAULT_AGENT_MAX_LOOPS
    warnings: list[str] = field(default_factory=list)


def sanitize_secrets(text: str) -> str:
    """Redact API keys and database URLs from any text or error string."""
    if not text:
        return text
    cleaned = text
    for env_var in ("GEMINI_API_KEY", "DATABASE_URL"):
        secret = os.getenv(env_var, "").strip()
        if secret:
            cleaned = cleaned.replace(secret, "***")
    cleaned = re.sub(r"postgresql(?:\+\w+)?://\S+", "***", cleaned)
    cleaned = re.sub(r"AIza[0-9A-Za-z\-_]{10,}", "***", cleaned)
    return cleaned


def execute_tool(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute a tool strictly from TOOL_REGISTRY; reject unknown tool names."""
    if name not in TOOL_REGISTRY:
        return {"error": f"Unknown tool '{name}' rejected."}
    return TOOL_REGISTRY[name](**(args or {}))


def _format_tool_body(tool_name: str, result: dict[str, Any]) -> str:
    """Format a single verified tool output into a concise deterministic summary."""
    if "error" in result:
        return f"Tool `{tool_name}` reported: {sanitize_secrets(str(result['error']))}"

    if tool_name == "detect_inventory_risks":
        lines = [
            f"- {r['item_id']}: {r['risk_type']} ({r['severity']}), "
            f"position={r['inventory_position']}, cover={r['days_of_cover']}d, lt_demand={r['lead_time_demand']}"
            for r in result.get("items", [])
        ]
        body = "\n".join(lines) if lines else "No matching risk items found."
        return f"Inventory risk scan ({result.get('total_matching_items', 0)} matching):\n{body}"

    if tool_name == "calculate_reorder_quantity":
        return (
            f"Reorder recommendation for {result['item_id']} (synthetic inventory):\n"
            f"- Inventory position: {result['inventory_position']} | Target: {result['target_stock']} | Shortfall: {result['shortfall']}\n"
            f"- Recommended order qty: {result['recommended_order_qty']} units (MOQ={result['inputs']['moq']})"
        )

    if tool_name == "simulate_what_if":
        return (
            f"What-if simulation for {result['item_id']} ({result['scenario_label']}):\n"
            f"- Baseline order qty: {result['baseline']['recommended_order_qty']} | "
            f"Scenario order qty: {result['scenario']['recommended_order_qty']} (delta {result['delta_order_qty']:+d})\n"
            f"- Delta lead-time demand: {result['delta_lead_time_demand']:+.2f}, delta shortfall: {result['delta_shortfall']:+.2f}"
        )

    if tool_name == "analyze_overstock_recovery":
        if "items" in result:
            lines = []
            for item in result["items"]:
                best = max(item["discount_scenarios"], key=lambda s: s["margin"])
                lines.append(
                    f"- {item['item_id']}: excess={item['excess_units']} units, "
                    f"pause_replenishment={item['pause_replenishment']}, "
                    f"best margin at {best['discount_pct']}% off: ${best['margin']:.2f} "
                    f"(remaining={best['remaining_units']})"
                )
            return "Overstock recovery scan (assumed elasticity):\n" + "\n".join(lines)
        return (
            f"Overstock recovery for {result['item_id']}: excess={result['excess_units']}, "
            f"pause_replenishment={result['pause_replenishment']}."
        )

    if tool_name == "get_demand_forecast":
        return (
            f"Demand forecast for {result['item_id']} ({result['days']} days, {result['start_date']} to {result['end_date']}, "
            f"model={result['model_name']}):\n"
            f"- Total predicted demand: {result['total_predicted_demand']} units "
            f"(avg {result['avg_daily_demand']}/day)"
        )

    return str(result)


def _format_fallback_answer(tool_name: str, result: dict[str, Any]) -> str:
    """Format verified tool output into a concise template when LLM is unavailable."""
    return "AI explanation unavailable, showing calculated results.\n\n" + _format_tool_body(tool_name, result)


def _format_partial_answer(max_loops: int, tools_called: list[dict[str, Any]]) -> str:
    """Build deterministic partial-results answer when max_loops is reached."""
    if not tools_called:
        return "Nothing was computed before reaching the tool limit. Please rephrase your question."
    notice = f"Stopped after {max_loops} tool rounds. Showing partial results.\n\n"
    sections = [_format_tool_body(tc["name"], tc["result"]) for tc in tools_called]
    return notice + "\n\n".join(sections)


def route_fallback(question: str) -> tuple[str | None, dict[str, Any], str]:
    """Deterministic keyword/regex router used when Gemini is unavailable."""
    q_lower = question.lower()
    item_match = re.search(r"FOODS_\d+_\d+", question.upper())
    item_id = item_match.group(0) if item_match else None

    if any(k in q_lower for k in ["what if", "what-if", "delay", "late", "increase", "decrease"]):
        if not item_id:
            return None, {}, "AI explanation unavailable, showing calculated results.\n\nPlease specify a product ID (e.g. FOODS_2_019) for the what-if simulation."
        pct_match = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", q_lower)
        delay_match = re.search(r"(\d+)\s*day", q_lower)
        pct = float(pct_match.group(1)) if pct_match else 0.0
        if "decrease" in q_lower and pct > 0:
            pct = -pct
        delay = int(delay_match.group(1)) if delay_match else 0
        args = {"item_id": item_id, "demand_change_pct": pct, "supplier_delay_days": delay}
        res = execute_tool("simulate_what_if", args)
        return "simulate_what_if", res, _format_fallback_answer("simulate_what_if", res)

    if any(k in q_lower for k in ["overstock", "excess", "discount"]):
        args = {"item_id": item_id} if item_id else {}
        res = execute_tool("analyze_overstock_recovery", args)
        return "analyze_overstock_recovery", res, _format_fallback_answer("analyze_overstock_recovery", res)

    if "reorder" in q_lower or "order" in q_lower:
        if not item_id:
            return None, {}, "AI explanation unavailable, showing calculated results.\n\nPlease specify a product ID (e.g. FOODS_1_018) to calculate reorder quantity."
        args = {"item_id": item_id}
        res = execute_tool("calculate_reorder_quantity", args)
        return "calculate_reorder_quantity", res, _format_fallback_answer("calculate_reorder_quantity", res)

    if any(k in q_lower for k in ["run out", "stockout", "risk"]):
        risk_type = "stockout_risk" if ("run out" in q_lower or "stockout" in q_lower) else "all"
        args = {"risk_type": risk_type, "limit": 10}
        res = execute_tool("detect_inventory_risks", args)
        return "detect_inventory_risks", res, _format_fallback_answer("detect_inventory_risks", res)

    if "forecast" in q_lower or "demand" in q_lower:
        if not item_id:
            return None, {}, "AI explanation unavailable, showing calculated results.\n\nPlease specify a product ID (e.g. FOODS_2_197) to view its demand forecast."
        days_match = re.search(r"(\d+)\s*day", q_lower)
        days = int(days_match.group(1)) if days_match else 28
        args = {"item_id": item_id, "days": days}
        res = execute_tool("get_demand_forecast", args)
        return "get_demand_forecast", res, _format_fallback_answer("get_demand_forecast", res)

    return None, {}, (
        "AI explanation unavailable, showing calculated results.\n\n"
        "Please ask about stockout/overstock risks, reorder quantity, demand forecast, "
        "what-if scenarios, or discount recovery, and include a product ID (e.g. FOODS_1_018) when applicable."
    )


class InventoryAgent:
    """Single Gemini tool-calling agent for inventory decision support."""

    def __init__(
        self,
        client: Any = None,
        model: str | None = None,
        max_loops: int | None = None,
    ) -> None:
        self._warnings: list[str] = []
        if max_loops is not None:
            if isinstance(max_loops, bool) or not isinstance(max_loops, int):
                raise ValueError(
                    f"max_loops must be an integer between {AGENT_MIN_LOOPS} and {AGENT_HARD_CAP_LOOPS}, got {max_loops!r}."
                )
            if max_loops < AGENT_MIN_LOOPS or max_loops > AGENT_HARD_CAP_LOOPS:
                raise ValueError(
                    f"max_loops must be between {AGENT_MIN_LOOPS} and {AGENT_HARD_CAP_LOOPS}, got {max_loops}."
                )
            self.max_loops = max_loops
        else:
            val, warn = get_agent_max_loops()
            self.max_loops = val
            if warn:
                self._warnings.append(warn)

        self.model = model or get_gemini_model()
        self.client = client or genai.Client(api_key=get_gemini_api_key())
        self.history: list[types.Content] = []
        self._tool_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
            temperature=0.1,
        )
        self._no_tools_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
        )

    def _call_with_retry(self, contents: list[types.Content], config: types.GenerateContentConfig | None = None) -> Any:
        cfg = config or self._tool_config
        last_exc: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                return self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=cfg,
                )
            except Exception as exc:
                last_exc = exc
                if attempt < MAX_RETRIES - 1:
                    time.sleep(0.5 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def _summarize_partial(self, turn_contents: list[types.Content], tools_called: list[dict[str, Any]]) -> str:
        """Make one final no-tools Gemini call to summarize partial tool results, or use template."""
        if not tools_called:
            return "Nothing was computed before reaching the tool limit. Please rephrase your question."
        summary_prompt = (
            "Tool execution limit reached. Summarize ONLY the existing tool results above in plain language. "
            "Do NOT request any more tools and do NOT invent or estimate any numbers."
        )
        contents = list(turn_contents) + [
            types.Content(role="user", parts=[types.Part.from_text(text=summary_prompt)])
        ]
        try:
            resp = self._call_with_retry(contents, config=self._no_tools_config)
            text = sanitize_secrets((getattr(resp, "text", None) or "").strip())
            if text:
                return text
        except Exception:
            pass
        return _format_partial_answer(self.max_loops, tools_called)

    def chat(self, question: str, force_fallback: bool = False) -> AgentResult:
        """Process a user question using Gemini tool-calling or deterministic fallback."""
        tools_called: list[dict[str, Any]] = []
        warnings = list(self._warnings)

        if force_fallback:
            tool_name, res, text = route_fallback(question)
            if tool_name:
                tools_called.append({"name": tool_name, "args": {}, "result": res})
            return AgentResult(
                answer_text=sanitize_secrets(text),
                tools_called=tools_called,
                used_fallback=True,
                error="forced_fallback",
                termination_reason="llm_failure_fallback",
                loops_used=0,
                max_loops=self.max_loops,
                warnings=warnings,
            )

        turn_contents: list[types.Content] = list(self.history) + [
            types.Content(role="user", parts=[types.Part.from_text(text=question)])
        ]
        loops_used = 0

        try:
            for _ in range(self.max_loops + 1):
                response = self._call_with_retry(turn_contents)
                fcs = getattr(response, "function_calls", None) or []
                if not fcs:
                    answer = sanitize_secrets((getattr(response, "text", None) or "").strip())
                    self.history.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))
                    self.history.append(types.Content(role="model", parts=[types.Part.from_text(text=answer)]))
                    return AgentResult(
                        answer_text=answer,
                        tools_called=tools_called,
                        used_fallback=False,
                        termination_reason="completed",
                        loops_used=loops_used,
                        max_loops=self.max_loops,
                        warnings=warnings,
                    )

                if loops_used >= self.max_loops:
                    partial_answer = self._summarize_partial(turn_contents, tools_called)
                    return AgentResult(
                        answer_text=sanitize_secrets(partial_answer),
                        tools_called=tools_called,
                        used_fallback=False,
                        termination_reason="max_loops_reached",
                        loops_used=loops_used,
                        max_loops=self.max_loops,
                        warnings=warnings,
                    )

                loops_used += 1
                model_content = response.candidates[0].content
                turn_contents.append(model_content)

                resp_parts: list[types.Part] = []
                for fc in fcs:
                    fc_args = dict(fc.args) if fc.args else {}
                    res = execute_tool(fc.name, fc_args)
                    tools_called.append({"name": fc.name, "args": fc_args, "result": res})
                    resp_parts.append(types.Part.from_function_response(name=fc.name, response=res))
                turn_contents.append(types.Content(role="user", parts=resp_parts))

            partial_answer = self._summarize_partial(turn_contents, tools_called)
            return AgentResult(
                answer_text=sanitize_secrets(partial_answer),
                tools_called=tools_called,
                used_fallback=False,
                termination_reason="max_loops_reached",
                loops_used=loops_used,
                max_loops=self.max_loops,
                warnings=warnings,
            )
        except Exception as exc:
            tool_name, res, text = route_fallback(question)
            if tool_name:
                tools_called.append({"name": tool_name, "args": {}, "result": res})
            safe_err = sanitize_secrets(f"{type(exc).__name__}: {exc}")
            return AgentResult(
                answer_text=sanitize_secrets(text),
                tools_called=tools_called,
                used_fallback=True,
                error=safe_err,
                termination_reason="llm_failure_fallback",
                loops_used=loops_used,
                max_loops=self.max_loops,
                warnings=warnings,
            )

    def ask(self, question: str, force_fallback: bool = False) -> AgentResult:
        """Backward-compatible alias for chat()."""
        return self.chat(question, force_fallback=force_fallback)
