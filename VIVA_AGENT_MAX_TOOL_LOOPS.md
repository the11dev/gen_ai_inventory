# Viva Guide — Configurable Agent Tool-Calling Loop Limit (`AGENT_MAX_TOOL_LOOPS`)

This guide explains the design, implementation, trade-offs, and test verification of the configurable `AGENT_MAX_TOOL_LOOPS` feature in **GenAI Inventory Assistant** for your viva.

---

## 1. Problem Statement & Goal

- **Before:** `src/agent/agent.py` had a hardcoded `MAX_TOOL_ITERATIONS = 5`. When the limit was reached, it returned a generic message (`"Reached maximum tool-calling iterations without a final answer."`) with `error="max_iterations_exceeded"`, discarding a clean summary of any partial tool results already computed.
- **After:**
  - The loop limit is configurable via `AGENT_MAX_TOOL_LOOPS` in `.env` or `InventoryAgent(max_loops=...)` within safe bounds (**1 to 10**, default **5**).
  - Reaching the limit **stops executing further tools** and produces a grounded summary of partial results without ever inventing numbers.
  - Every response returns structured execution metadata (`termination_reason`, `loops_used`, `max_loops`, `warnings`) while staying 100% backward-compatible with existing callers.

---

## 2. How the Loop Works (`InventoryAgent.chat()`)

**Definition of 1 loop:** One Gemini model round that requests one or more tool calls (`function_calls`). All tools requested in that round are executed via `execute_tool()` (which rejects unknown tool names) and appended to `tools_called`.

```mermaid
flowchart TD
    A["User Question -> InventoryAgent.chat()"] --> B{"force_fallback?"}
    B -- Yes --> F["route_fallback() -> llm_failure_fallback"]
    B -- No --> C["Call Gemini with tools enabled (3 retries)"]
    C -- API Error --> F
    C -- Text response (no tool calls) --> D["Return AgentResult: completed"]
    C -- Requests tool calls --> E{"loops_used >= max_loops?"}
    E -- No --> G["Increment loops_used, execute tools, append to tools_called"]
    G --> C
    E -- Yes --> H["Stop executing tools -> _summarize_partial()"]
    H --> I{"tools_called empty?"}
    I -- Yes --> J["Return 'Nothing was computed...' (no numbers)"]
    I -- No --> K["1 final Gemini call with tools DISABLED"]
    K -- Success & non-empty --> L["Return AgentResult: max_loops_reached"]
    K -- Fails or empty --> M["_format_partial_answer() template"]
    M --> L
```

---

## 3. File-by-File Changes

### A. `src/config.py` & `.env.example`
- Added constants:
  - `DEFAULT_AGENT_MAX_LOOPS = 5`
  - `AGENT_MIN_LOOPS = 1`
  - `AGENT_HARD_CAP_LOOPS = 10`
- Added `get_agent_max_loops() -> tuple[int, str | None]`:
  - Reads `AGENT_MAX_TOOL_LOOPS` from environment.
  - Missing/blank -> returns `(5, None)`.
  - Non-integer (e.g. `"abc"`) or out-of-range (e.g. `"0"`, `"99"`) -> **never crashes**; returns `(5, warning_string)`.
- Added `# AGENT_MAX_TOOL_LOOPS=5` to `.env.example` as an optional setting.

### B. `src/agent/agent.py`
- **`InventoryAgent.__init__(client=None, model=None, max_loops=None)`**:
  - If `max_loops` is passed explicitly: validates it is an `int` (rejecting `bool`, `float`, `str`) and within `1..10`, raising `ValueError` otherwise.
  - If `max_loops is None`: calls `get_agent_max_loops()` and stores any config warning in `self._warnings`.
- **`AgentResult` dataclass**:
  - Kept unchanged: `answer_text`, `tools_called`, `used_fallback`, `error`.
  - Added (with defaults for backward compatibility): `termination_reason="completed"`, `loops_used=0`, `max_loops=5`, `warnings=[]`.
- **`chat()` & `ask()`**:
  - `chat()` is the primary method; `ask()` is kept as an alias so existing callers continue working unchanged.
- **Partial summary on limit (`_summarize_partial()` & `_format_partial_answer()`)**:
  - Makes **one** final Gemini call with `self._no_tools_config` (tools disabled) instructing it to summarize **only** existing tool results and invent no numbers.
  - If that summarize call fails or returns empty text, `_format_partial_answer()` formats the partial `tools_called` results deterministically with `"Stopped after N tool rounds. Showing partial results."`
  - If `tools_called` is empty, returns `"Nothing was computed before reaching the tool limit. Please rephrase your question."` (containing no numbers).
- **Secret sanitization (`sanitize_secrets()`)**:
  - Redacts `GEMINI_API_KEY`, `DATABASE_URL`, `postgresql://...` URLs, and `AIza...` key patterns from `answer_text` and `error`.

### C. `src/ui/pages_assistant.py`
- Calls `agent.chat(prompt)` and stores `termination_reason`, `loops_used`, `max_loops`, and `error` in `st.session_state.chat_messages`.
- Renders:
  - `st.warning("AI explanation unavailable, showing calculated results (fallback mode).")` when `used_fallback` is `True`.
  - `st.warning(f"Stopped after {max_loops} tool rounds. Showing partial results.")` when `termination_reason == "max_loops_reached"`.
  - `st.error(...)` when `error` is set without fallback.
  - No banner on normal `completed` responses.
  - Inside the `"Tools called"` expander: caption `"{loops_used} of {max_loops} tool rounds used"`.

### D. `scripts/demo_agent.py`
- Prints `Termination: <reason> (<loops_used>/<max_loops> loops)` for each question.
- Added `--max-loops-1` flag, which sets `AGENT_MAX_TOOL_LOOPS=1` and runs the multi-tool excess-inventory question (`Q4`).
  - With default `max_loops=5`: `Q4` takes `2/5` loops (`detect_inventory_risks` -> `analyze_overstock_recovery`) and finishes as `completed`.
  - With `AGENT_MAX_TOOL_LOOPS=1`: `Q4` stops after `1/1` loop (`detect_inventory_risks`), sets `termination_reason="max_loops_reached"`, summarizes the 15 overstocked items, and explicitly states discount recommendations were not generated.

---

## 4. Key Trade-offs & Viva Q&A

1. **Why do one extra no-tools Gemini call on `max_loops_reached` instead of always returning a raw template?**
   - It costs at most 1 extra LLM call (with tools disabled so it cannot loop again), but gives the user a readable natural-language summary of the partial results—while still falling back to `_format_partial_answer()` if that call fails.
2. **Why does an invalid `.env` value fall back to `5` with a warning, whereas `InventoryAgent(max_loops=...)` raises `ValueError`?**
   - A typo in `.env` (`AGENT_MAX_TOOL_LOOPS=abc`) should not crash the Streamlit web app for end users; logging a warning and using `5` keeps the app available. Conversely, programmatic callers passing an invalid `max_loops` directly in Python should fail fast with `ValueError`.
3. **Why enforce a hard cap of `10`?**
   - Prevents accidental infinite/costly tool-calling loops and keeps response latency bounded in an interactive dashboard.
4. **What happens if a tool returns `{"error": ...}` or an unknown tool name is requested?**
   - Unknown tool names are rejected by `execute_tool()` (`{"error": "Unknown tool '...' rejected."}`), returned to the model as a tool response, and still count as a loop so the model cannot spin indefinitely on bad tool calls.
5. **Scope clarification:**
   - This project has **no** Pydantic, ORM API layer, REST endpoints, React frontend, or approvals feature. The UI is Streamlit (`src/ui/`) and the agent entry point is `InventoryAgent.chat()`.

---

## 5. Tests & Verification

- **`tests/test_agent_max_loops.py` (17 tests, no network / no live DB):**
  - Normal completion after 1 round (`completed`, `loops_used=1`).
  - Limit reached at boundaries `max_loops=1`, `5`, `10` (`max_loops_reached`, `len(tools_called) == max_loops`).
  - Final summarize failure falling back to deterministic partial template.
  - Invalid `max_loops` (`0`, `-1`, `11`, `"abc"`, `2.5`) raising `ValueError`.
  - Invalid env values (`"abc"`, `"0"`, `"99"`) falling back to `5` with warning; unset env returning `(5, None)`.
  - Empty `tools_called` at limit returning `"Nothing was computed..."` with no numbers.
  - Gemini failure -> `llm_failure_fallback`, unknown tool rejection, tool error counting as a loop, and secret redaction (`GEMINI_API_KEY` & `DATABASE_URL`).
  - Integration test with mocked DB and real `tools.py` + `calculations.py` verifying identical reorder numbers and `max_loops=1` preservation of real tool output.
- **`tests/test_ui_smoke.py`:**
  - `test_assistant_max_loops_reached_shows_warning_banner` verifies via `AppTest` that the warning banner renders on `max_loops_reached`.
- **Full suite result:** `42 passed` (`python -m pytest -v`).

---

## 6. Commands to Demo in Viva (Windows PowerShell)

```powershell
cd d:\gen-ai_inventory_assistant
.\.venv\Scripts\Activate.ps1

# 1. Run all 42 tests (unit, integration, UI smoke)
python -m pytest -v

# 2. Run live Gemini demo showing normal (2/5 loops) AND AGENT_MAX_TOOL_LOOPS=1 (1/1 loop)
python scripts/demo_agent.py --max-loops-1

# 3. Launch Streamlit UI (open http://localhost:8501 -> AI Assistant page)
streamlit run src/ui/app.py
```
