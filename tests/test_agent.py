"""Minimal unit tests for src/agent/agent.py (no network, mocked LLM)."""

from __future__ import annotations

from types import SimpleNamespace

from src.agent import agent as agent_mod


def test_unknown_tool_rejected() -> None:
    res = agent_mod.execute_tool("drop_database_table", {})
    assert "error" in res
    assert "Unknown tool" in res["error"]


def test_fallback_router_picks_right_tool(monkeypatch) -> None:
    called: list[str] = []

    def _fake_exec(name: str, args=None):
        called.append(name)
        if name == "detect_inventory_risks":
            return {"total_matching_items": 1, "items": [{"item_id": "FOODS_1_018", "risk_type": "stockout_risk", "severity": "high", "inventory_position": 5, "days_of_cover": 1.0, "lead_time_demand": 20.0}]}
        if name == "calculate_reorder_quantity":
            return {"item_id": "FOODS_1_018", "inventory_position": 5, "target_stock": 30, "shortfall": 25, "recommended_order_qty": 30, "inputs": {"moq": 6}}
        return {"item_id": "FOODS_2_197", "days": 14, "start_date": "2016-04-25", "end_date": "2016-05-08", "model_name": "lightgbm", "total_predicted_demand": 100.0, "avg_daily_demand": 7.14}

    monkeypatch.setattr(agent_mod, "execute_tool", _fake_exec)

    t1, _, _ = agent_mod.route_fallback("Which products might run out of stock?")
    t2, _, _ = agent_mod.route_fallback("How much should I reorder for FOODS_1_018?")
    t3, _, _ = agent_mod.route_fallback("Show the demand forecast for FOODS_2_197 for the next 14 days.")
    assert [t1, t2, t3] == ["detect_inventory_risks", "calculate_reorder_quantity", "get_demand_forecast"]


def test_agent_populates_tools_called_with_mocked_llm(monkeypatch) -> None:
    monkeypatch.setattr(
        agent_mod,
        "execute_tool",
        lambda name, args=None: {"item_id": "FOODS_1_018", "recommended_order_qty": 24},
    )

    fc = SimpleNamespace(name="calculate_reorder_quantity", args={"item_id": "FOODS_1_018"})
    resp1 = SimpleNamespace(
        function_calls=[fc],
        candidates=[SimpleNamespace(content=agent_mod.types.Content(role="model", parts=[]))],
    )
    resp2 = SimpleNamespace(function_calls=[], text="Recommend ordering 24 units for FOODS_1_018.")

    class _FakeModels:
        def __init__(self) -> None:
            self._calls = 0

        def generate_content(self, **kwargs):
            self._calls += 1
            return resp1 if self._calls == 1 else resp2

    fake_client = SimpleNamespace(models=_FakeModels())
    ag = agent_mod.InventoryAgent(client=fake_client, model="gemini-2.5-flash")
    out = ag.ask("How much should I reorder for FOODS_1_018?")

    assert out.used_fallback is False
    assert len(out.tools_called) == 1
    assert out.tools_called[0]["name"] == "calculate_reorder_quantity"
    assert "24" in out.answer_text
