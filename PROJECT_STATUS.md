# GenAI Inventory Assistant — Project Status & Handover

**As-of Date ("Today"):** `2016-04-24` (M5 dataset end; synthetic inventory snapshot date)  
**Forecast Window:** `2016-04-25` to `2016-05-22` (28 days)

## 1. Purpose & Architecture
Decision-support system for retail inventory & demand planning. **It recommends actions; it never places orders or changes prices.**
- **Google Colab (`colab/`)**: Data preparation and ML model training/evaluation.
- **Local App (`src/`, `scripts/`)**: Synthetic inventory generation, forecasting inference, deterministic inventory calculations, single Gemini tool-calling agent, and Streamlit UI (Phase 4).
- **Supabase PostgreSQL**: Sole database, accessed only via parameterized SQLAlchemy functions in `src/database/queries.py`.
- **Strict Rules**: One LLM agent (`google-genai`), no LangGraph, LLM never calculates numbers and never has direct SQL access.

## 2. Completed Work

### Phase 1: Data Prep & Supabase Load
- **Subset**: Store `CA_1`, category `FOODS`, top `50` items by total sales (`d_1..d_1913`, `95,650` daily_sales rows).
- **Synthetic Data**: `suppliers` (5 rows) and `inventory` (50 rows, `is_synthetic=True`) generated in `src/data/synthetic_inventory.py` because M5 has no inventory data.
- **Supabase Tables (9)**: `stores` (1), `products` (50), `calendar` (1,913), `product_prices` (13,402), `daily_sales` (95,650), `suppliers` (5), `inventory` (50), `demand_forecasts` (2,800), `recommendations`.

### Phase 2: Forecasting Models & Inference
- **Chronological Split (`HORIZON=28`)**: `TRAIN` (`d_1..d_1857`), `VAL` (`d_1858..d_1885`), `TEST` (`d_1886..d_1913`).
- **Model Comparison**:

| Model | VAL WAPE | TEST MAE | TEST RMSE | TEST WAPE |
| :--- | :---: | :---: | :---: | :---: |
| `seasonal_naive` | 0.482 | 7.106 | 10.542 | 0.482 |
| `exponential_smoothing` | 0.389 | 6.578 | 9.984 | 0.446 |
| `lightgbm` (default) | 0.412 | 5.634 | 8.323 | **0.382** |

- **Forecasts Saved**: `2,800` rows (`50 items × 28 days × 2 models`) upserted into `demand_forecasts`.

### Known Issue (Documented, Not Modified)
- Local-vs-Colab parity check in `scripts/verify_forecasting.py`:
  - `lightgbm`: 49/50 items match to `0.000000`; `FOODS_3_635` differs by `~1.06` units due to a `1.275e-06` floating-point residual in `pandas 3.1.2` `rolling(28).std()` on 28 consecutive zero-sales days crossing a tree split near `0.0`.
  - `exponential_smoothing`: `FOODS_3_785` differs by `~0.028` units due to `scipy.optimize` convergence differences between Windows and Linux Colab.
  - Forecasts verified sane (28-day forecast / last-4-week actual ratios ~0.95–1.30).

## 3. File Map
- `src/config.py`: Paths, constants (`RANDOM_SEED`, `STORE_ID`, `OVERSTOCK_COVER_DAYS`), env helpers.
- `src/database/connection.py`: Cached SQLAlchemy engine (`pool_pre_ping=True`) and `test_connection()`.
- `src/database/queries.py`: Controlled parameterized queries + `save_forecasts()` + `save_recommendation()`.
- `src/data/synthetic_inventory.py`: Seeded synthetic suppliers & inventory generator.
- `src/forecasting/forecasting.py`: Shared leak-free feature engineering & inference module (do not modify).
- `src/forecasting/service.py`: Loads models, pulls DB history, generates & summarizes forecasts.
- `src/inventory/calculations.py`: Pure deterministic inventory & what-if math (Phase 3).
- `src/inventory/tools.py`: 5 JSON-returning agent tools + Gemini declarations (Phase 3).
- `src/agent/agent.py`: Single Gemini tool-calling agent with retry & deterministic fallback (Phase 3).
- `scripts/generate_synthetic_inventory.py`, `scripts/load_to_supabase.py`, `scripts/verify_database.py`
- `scripts/generate_forecasts.py`, `scripts/verify_forecasting.py`, `scripts/demo_agent.py`

## 4. Run Commands (In Order)
```powershell
python scripts/generate_synthetic_inventory.py
python scripts/load_to_supabase.py
python scripts/verify_database.py
python scripts/generate_forecasts.py
python scripts/verify_forecasting.py
python scripts/demo_agent.py
python -m pytest -v
```

## 5. Phase 3 Status (Inventory Logic & Agent) — COMPLETE
- **Built**:
  - `src/inventory/calculations.py`: Pure deterministic functions (`inventory_position`, `demand_over_days`, `calculate_reorder`, `days_of_cover`, `classify_risk`, `run_what_if`, `overstock_recovery`) returning inputs, intermediate values, and `calculation_steps`.
  - `src/inventory/tools.py`: 5 JSON-returning agent tools (`get_demand_forecast`, `calculate_reorder_quantity`, `detect_inventory_risks`, `simulate_what_if`, `analyze_overstock_recovery`), `TOOL_REGISTRY`, and `TOOL_DECLARATIONS`, saving verified recommendations to Supabase via `save_recommendation()`.
  - `src/agent/agent.py`: Single Gemini (`gemini-2.5-flash` via `google-genai`) tool-calling agent with 3-retry backoff and deterministic keyword/regex fallback (`route_fallback`).
  - `scripts/demo_agent.py`: 5-question live Gemini demo + 1 forced-fallback test.
- **Tested**:
  - `python -m pytest -v`: **22 passed** (including `tests/test_inventory_calculations.py` and `tests/test_agent.py` with mocked LLM).
  - `python scripts/demo_agent.py`: All 5 live Gemini tool-calling questions + 1 forced-fallback question succeeded.

## 6. Phase 4 Status (Streamlit UI) — COMPLETE
- **Built**:
  - `src/ui/app.py`: Main Streamlit entry point with sidebar radio navigation across 7 pages, mandatory synthetic-data/decision-support banner, and page-level `try/except` error handling.
  - `src/ui/data_loaders.py`: `@st.cache_data(ttl=300)` read wrappers and `@st.cache_resource` agent loader.
  - `src/ui/pages_overview.py`: Dashboard (KPI metrics + top 10 stockout/overstock tables) and Demand Forecasting (90d actual vs 28d forecast Plotly chart + model metrics table).
  - `src/ui/pages_inventory.py`: Inventory Recommendations, Risk Detection (colour-coded severity), What-If Simulation (Plotly comparison bar chart), and Overstock Recovery (discount table + margin bar chart + assumptions).
  - `src/ui/pages_assistant.py`: AI Assistant chat (`st.chat_input`, `st.chat_message`, tool-call expander, fallback warning banner, Clear chat, 3 example buttons).
  - `HOW_TO_RUN.md`: Beginner Windows PowerShell guide.
- **Tested**:
  - `python -m pytest -v`: **24 passed** (including `tests/test_ui_smoke.py` verifying app startup and all 7 pages render without exception via `AppTest`).
  - `streamlit run src/ui/app.py --server.headless true`: Launched on port 8501 and returned `HTTP 200`.
  - **Not tested in automated UI tests**: Interactive button clicks inside the Streamlit browser UI (underlying tool functions were tested in Phase 3 via `demo_agent.py` and unit tests).

## 7. Configurable Agent Loop Limit (`AGENT_MAX_TOOL_LOOPS`)
- **Architecture Note**: This project has **no** Pydantic, ORM API layer, REST endpoints, React frontend, or approvals feature. The UI is Streamlit (`src/ui/`) and the agent entry point is `InventoryAgent.chat()` (with `ask()` preserved as an alias).
- **Changed Files & Functions**:
  - `src/config.py`: Added `DEFAULT_AGENT_MAX_LOOPS = 5`, `AGENT_MIN_LOOPS = 1`, `AGENT_HARD_CAP_LOOPS = 10`, and `get_agent_max_loops()` returning `(value, warning_or_None)`.
  - `.env.example`: Added commented optional `# AGENT_MAX_TOOL_LOOPS=5`.
  - `src/agent/agent.py`: Updated `InventoryAgent.__init__(..., max_loops=None)`, `InventoryAgent.chat()`, `AgentResult` (added `termination_reason`, `loops_used`, `max_loops`, `warnings`), `_summarize_partial()`, `_format_partial_answer()`, and `sanitize_secrets()`.
  - `src/ui/pages_assistant.py`: Added `"X of Y tool rounds used"` caption in the tools expander, `st.warning` for `max_loops_reached`, and `st.error` for `error`.
  - `scripts/demo_agent.py`: Added `--max-loops-1` flag.
  - `tests/test_agent_max_loops.py` & `tests/test_ui_smoke.py`: Added loop-limit, boundary, secret-sanitization, mocked-DB integration, and UI warning-banner tests.
- **Behaviour Table**:

| Scenario | `termination_reason` | `used_fallback` | Answer Source |
| :--- | :--- | :---: | :--- |
| Model finishes before limit | `completed` | `False` | Gemini final text |
| Limit reached while model still wants tools | `max_loops_reached` | `False` | One no-tools Gemini summarize call (or partial template if it fails/empty) |
| Limit reached with 0 tool results | `max_loops_reached` | `False` | `"Nothing was computed..."` (no numbers) |
| Gemini API fails after 3 retries / forced fallback | `llm_failure_fallback` | `True` | Deterministic keyword/regex `route_fallback()` |

- **Key Trade-offs**:
  - **Extra no-tools summarize call vs. template-only**: Costs 1 extra LLM call when `max_loops` is hit, but gives a natural-language summary of partial tool results while falling back to the deterministic template if that call fails.
  - **Bad env value fallback vs. crashing**: `get_agent_max_loops()` falls back to `5` with a warning on invalid `AGENT_MAX_TOOL_LOOPS` so a typo in `.env` never crashes the Streamlit UI, while explicit `InventoryAgent(max_loops=...)` raises `ValueError` for callers.

## 8. Assumptions
- Inventory, supplier lead times, MOQs, and unit costs are synthetic (`is_synthetic=True`).
- Overstock recovery demand uplift uses an assumed price elasticity (`1.5`), not a causal estimate.
