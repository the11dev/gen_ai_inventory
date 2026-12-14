# Viva Guide — GenAI Inventory Assistant

This document summarizes the entire **GenAI Inventory Assistant – Intelligent Inventory & Demand Planning** project, all design decisions, recent enhancements, likely viva questions, and the exact commands to run and test the system on Windows PowerShell.

---

## 1. 30-Second Project Summary (For Viva Intro)

- **What it is:** A retail inventory and demand-planning **decision-support system** built on the Walmart M5 Forecasting Accuracy dataset (`CA_1` store, `FOODS` category, top 50 items).
- **Strict safety rule:** It **recommends** actions—it never places orders or changes prices automatically.
- **Core separation of responsibilities:**
  1. **Machine Learning (`LightGBM` & `Exponential Smoothing`)** predicts 28-day demand.
  2. **Deterministic Python (`src/inventory/calculations.py`)** computes reorder quantities, safety stock, days of cover, stockout/overstock risks, what-if simulations, and overstock discount scenarios.
  3. **One Gemini LLM Agent (`src/agent/agent.py`)** understands natural-language questions, calls verified Python tools, and explains the verified numbers in plain language.
  4. **The LLM never calculates numbers itself and never has direct SQL access.**

---

## 2. Architecture & Data Flow

1. **Google Colab (`colab/`)**:
   - `01_data_preparation.ipynb`: Filters M5 CSVs to `CA_1`, `FOODS`, top 50 items (`95,650` daily rows across `d_1..d_1913`), keeps missing pre-launch prices as `NaN` with `has_price`, and exports Parquet files.
   - `02_model_training.ipynb`: Trains and compares models chronologically with zero data leakage, exports `lightgbm_model.pkl` / `.txt`, `exponential_model.pkl`, `calendar_future.parquet`, `reference_forecast.parquet`, and `model_metrics.json`.
2. **Supabase PostgreSQL (Only Database)**:
   - 9 tables: `stores`, `products`, `calendar`, `product_prices`, `daily_sales`, `suppliers`, `inventory`, `demand_forecasts`, `recommendations`.
   - Accessed exclusively through parameterized SQLAlchemy `text()` queries in `src/database/queries.py`.
3. **Local Application (`src/`, `scripts/`)**:
   - Synthetic inventory & supplier data (`src/data/synthetic_inventory.py`), forecasting inference (`src/forecasting/service.py`), deterministic calculations & tools (`src/inventory/`), Gemini agent (`src/agent/agent.py`), and a 7-page Streamlit + Plotly UI (`src/ui/`).

---

## 3. What Was Built in Each Phase

### Phase 1: Setup, Data Prep & Supabase Load
- `src/config.py`: Project paths, constants (`RANDOM_SEED=42`, `STORE_ID="CA_1"`, `CATEGORY="FOODS"`, `TOP_N_ITEMS=50`), and environment helpers.
- `src/data/synthetic_inventory.py`: Generates 5 synthetic suppliers and 50 synthetic inventory rows (`is_synthetic=True`) based on the last 90 days of real sales (~30% stockout-risk, ~30% overstock, ~40% normal), because M5 has no inventory data.
- `scripts/load_to_supabase.py` & `scripts/verify_database.py`: Loads all tables transactionally and verifies row counts, foreign keys, and days-of-cover distribution.

### Phase 2: Forecasting Models & Inference
- **Chronological Split (`HORIZON = 28`):**
  - `TRAIN`: `d_1..d_1857` (`2011-01-29` to `2016-02-28`)
  - `VAL`: `d_1858..d_1885` (`2016-02-29` to `2016-03-27`)
  - `TEST`: `d_1886..d_1913` (`2016-03-28` to `2016-04-24`)
- **Model Comparison Results:**

| Model | VAL WAPE | TEST MAE | TEST RMSE | TEST WAPE |
| :--- | :---: | :---: | :---: | :---: |
| `seasonal_naive` (baseline) | 0.482 | 7.106 | 10.542 | 0.482 |
| `exponential_smoothing` | 0.389 | 6.578 | 9.984 | 0.446 |
| `lightgbm` (**default**) | 0.412 | 5.634 | 8.323 | **0.382** |

- `scripts/generate_forecasts.py`: Saves `2,800` forecast rows (`50 items × 28 days × 2 models`, `2016-04-25` to `2016-05-22`) into Supabase `demand_forecasts`.
- **Known Parity Note:** 49/50 LightGBM items match Colab to `0.000000`; `FOODS_3_635` differs by `~1.06` units due to a `1.275e-06` floating-point cancellation residual in `pandas 3.1.2` `rolling(28).std()` on 28 consecutive zero-sales days crossing a tree split near `0.0`. `FOODS_3_785` in Exponential Smoothing differs by `~0.028` due to `scipy.optimize` convergence differences between Windows and Linux Colab.

### Phase 3: Deterministic Calculations & Gemini Agent
- `src/inventory/calculations.py`: Pure functions (`inventory_position`, `demand_over_days`, `calculate_reorder`, `days_of_cover`, `classify_risk`, `run_what_if`, `overstock_recovery`). Every function returns its inputs, intermediate values, and `calculation_steps` for transparent explanations.
- `src/inventory/tools.py`: 5 JSON-returning tools (`get_demand_forecast`, `calculate_reorder_quantity`, `detect_inventory_risks`, `simulate_what_if`, `analyze_overstock_recovery`), `TOOL_REGISTRY`, and Gemini `TOOL_DECLARATIONS`.
- `src/agent/agent.py`: Single `InventoryAgent` (`google-genai`, `gemini-2.5-flash`) with 3-retry backoff and deterministic keyword/regex fallback (`route_fallback()`).

### Phase 4: Streamlit Dashboard & AI Assistant UI
- `src/ui/app.py` + `data_loaders.py` + `pages_overview.py` + `pages_inventory.py` + `pages_assistant.py`:
  1. **Dashboard** (KPI cards + top 10 stockout/overstock tables)
  2. **Demand Forecasting** (90-day actual vs 28-day forecast Plotly chart + metrics table)
  3. **Inventory Recommendations** (reorder calculation + numbered steps)
  4. **Risk Detection** (filterable table with severity badges)
  5. **What-If Simulation** (demand % and delay sliders + Plotly bar chart)
  6. **Overstock Recovery** (discount scenarios + margin chart + elasticity assumptions)
  7. **AI Assistant** (chat interface, tool-call expander, fallback banner, 3 example buttons, Clear chat)

### Latest Enhancement: Configurable `AGENT_MAX_TOOL_LOOPS`
- **`src/config.py` & `.env.example`**: Added `DEFAULT_AGENT_MAX_LOOPS = 5`, `AGENT_MIN_LOOPS = 1`, `AGENT_HARD_CAP_LOOPS = 10`, and `get_agent_max_loops()` reading `AGENT_MAX_TOOL_LOOPS` (invalid env values safely fall back to `5` with a warning).
- **`src/agent/agent.py`**:
  - `InventoryAgent(..., max_loops=None)` validates explicit `max_loops` (`1..10`, else `ValueError`).
  - `InventoryAgent.chat()` (with `ask()` kept as an alias) returns `AgentResult` with `termination_reason` (`completed` | `max_loops_reached` | `llm_failure_fallback`), `loops_used`, `max_loops`, and `warnings`.
  - When `max_loops` is reached while the model still requests tools, tool execution stops and **one final no-tools Gemini call** summarizes only existing tool results (falling back to a deterministic partial template if that call fails, or `"Nothing was computed..."` if no tools ran).
  - `sanitize_secrets()` redacts `GEMINI_API_KEY` and `DATABASE_URL` from any error text.
- **`src/ui/pages_assistant.py`**: Displays `"X of Y tool rounds used"` in the tools expander, a warning banner when `termination_reason == "max_loops_reached"`, and `st.error` on errors.
- **Note on Scope:** This project has **no** Pydantic, ORM API layer, REST endpoints, React frontend, or approvals workflow.

---

## 4. Likely Viva Questions & Answers

1. **Why not let the LLM write SQL or calculate reorder quantities directly?**
   - LLMs can hallucinate arithmetic or generate unsafe SQL. Keeping all math in deterministic Python (`calculations.py`) and all DB access in parameterized `queries.py` guarantees 100% reproducible, auditable numbers.
2. **How did you prevent data leakage in ML forecasting?**
   - All lag features (`lag_28`, `lag_35`, `lag_42`, `lag_56`) and rolling statistics (`roll_mean_7/14/28/56`, `roll_std_28`) are shifted by at least 28 days (`HORIZON = 28`), so predicting `d_1914..d_1941` never touches unknown future sales. Verified with a masking leak test in `test_forecasting_module.py`.
3. **Why is LightGBM the default model?**
   - On the held-out `TEST` window (`d_1886..d_1913`), LightGBM achieved the lowest WAPE (**0.382**) compared to Exponential Smoothing (**0.446**) and Seasonal Naive (**0.482**).
4. **What happens if Gemini is down or hits the tool-calling loop limit?**
   - If Gemini fails after 3 retries, `route_fallback()` routes the question via keywords/regex to the exact Python tool and displays `"AI explanation unavailable, showing calculated results."` If `max_loops` is hit, tool execution stops and a final no-tools call (or partial template) summarizes only already-computed tool results.
5. **Is the inventory data real Walmart data?**
   - No. M5 only has sales, calendar, and price data. Inventory, supplier lead times, MOQs, and unit costs are **synthetic** (`is_synthetic=True`), and overstock discount uplift uses an **assumed** price elasticity (`1.5`).

---

## 5. Commands to Run the Project (Windows PowerShell)

Always run from the project root with the virtual environment activated:

```powershell
cd d:\gen-ai_inventory_assistant
.\.venv\Scripts\Activate.ps1
```

### A. Launch the Streamlit Web App (Main Demo)
```powershell
streamlit run src/ui/app.py
```
Open **http://localhost:8501** in your browser. Press `Ctrl + C` in PowerShell to stop.

### B. Run All Automated Tests (`42 passed`)
```powershell
python -m pytest -v
```

### C. Run the CLI Agent Demo (Live Gemini + Fallback + `AGENT_MAX_TOOL_LOOPS=1`)
```powershell
python scripts/demo_agent.py --max-loops-1
```

### D. Verification Scripts (Optional)
```powershell
python scripts/verify_database.py
python scripts/verify_forecasting.py
```

> **Warning:** Do **NOT** re-run `scripts/load_to_supabase.py` during normal demos—it executes `TRUNCATE ... CASCADE`, which clears `demand_forecasts` and `recommendations`. If you ever re-run it, immediately run `python scripts/generate_forecasts.py` afterward to repopulate forecasts.
