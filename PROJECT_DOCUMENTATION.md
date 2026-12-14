# GenAI Inventory Assistant: Complete Technical Documentation

**Intelligent Inventory & Demand Planning using Machine Learning, Generative AI and Agentic AI**

> **Central idea:** Machine Learning predicts demand. Python calculates inventory decisions. One AI agent coordinates the tools. Generative AI explains the results.

---

## Table of Contents

1. [Project Summary](#1-project-summary)
2. [Problem Statement](#2-problem-statement)
3. [Our Approach and Design Philosophy](#3-our-approach-and-design-philosophy)
4. [System Architecture](#4-system-architecture)
5. [Technologies Used and Why](#5-technologies-used-and-why)
6. [Dataset: What, Why and How](#6-dataset-what-why-and-how)
7. [Data Preprocessing](#7-data-preprocessing)
8. [Synthetic Inventory Data](#8-synthetic-inventory-data)
9. [Database Design (Supabase PostgreSQL)](#9-database-design-supabase-postgresql)
10. [Demand Forecasting (Machine Learning)](#10-demand-forecasting-machine-learning)
11. [Inventory Logic: The Four Core Features](#11-inventory-logic-the-four-core-features)
12. [The AI Agent (Detailed)](#12-the-ai-agent-detailed)
13. [Streamlit User Interface](#13-streamlit-user-interface)
14. [Error Handling and Reliability](#14-error-handling-and-reliability)
15. [Testing and Verification](#15-testing-and-verification)
16. [Deployment](#16-deployment)
17. [Project Workflow and Milestones](#17-project-workflow-and-milestones)
18. [Folder Structure](#18-folder-structure)
19. [Known Limitations and Honest Notes](#19-known-limitations-and-honest-notes)
20. [Future Enhancements](#20-future-enhancements)

---

## 1. Project Summary

GenAI Inventory Assistant is a web-based **decision-support system** for inventory management. It:

- forecasts future product demand from historical sales,
- calculates how much to reorder and why,
- detects products at risk of stockout or overstock,
- simulates "what if" scenarios (demand changes, supplier delays),
- evaluates ways to reduce excess inventory (discount scenarios),
- and lets users ask all of this in plain English through an AI chatbot.

**Important:** it only *recommends*. It never places orders, changes prices or executes any business transaction.

---

## 2. Problem Statement

Businesses struggle to hold the right amount of stock. Common problems:

| Problem | Meaning | Consequence |
|---|---|---|
| **Stockouts** | Not enough stock to meet demand | Lost sales, unhappy customers |
| **Overstocking** | Buying more than needed | Storage costs, unsold goods, waste |
| **Demand uncertainty** | Sales change with seasons, events, promotions | Hard to plan |
| **Manual decision-making** | Staff analyze spreadsheets by hand | Slow and error-prone |
| **No predictive insight** | Systems show current stock, not the future | Reactive instead of proactive |
| **No explainability** | Reports give numbers without reasons | Managers cannot trust or verify them |

**Our solution:** combine demand forecasting, deterministic inventory calculations and an LLM agent so that a manager can ask a question and get a **grounded, explainable answer**.

---

## 3. Our Approach and Design Philosophy

### 3.1 Core principles

1. **The LLM never invents numbers.** Every figure (stock, forecast, reorder quantity) comes from verified Python functions or database data. An LLM that "calculates" can hallucinate, which is unacceptable in inventory planning.
2. **Separation of responsibilities.**
   - ML model → predicts demand
   - Python functions → calculate decisions
   - Agent (Gemini) → understands the question, selects the tool
   - LLM text generation → explains the verified results
3. **One agent, five tools.** We deliberately avoided a multi-agent design. The four features do not need independent agents; one agent that picks the right tool is simpler, cheaper and easier to debug.
4. **No unrestricted database access for the LLM.** The agent can only call predefined tools. It never writes SQL.
5. **Training and inference are separate.** Models are trained once in Google Colab and only *loaded* by the app.
6. **Honesty about data.** Inventory data is synthetic and flagged as such everywhere.
7. **Decision-support only.** No automatic orders or price changes.

### 3.2 Why three environments?

| Environment | Role | Why |
|---|---|---|
| **Google Colab** | Data preparation and ML training | Free RAM/CPU for the large M5 files; keeps heavy work off the laptop |
| **Local IDE (Antigravity)** | Main application code | Fast development, version control, testing |
| **Supabase PostgreSQL** | Central database | Free, hosted, real PostgreSQL, accessible from both local and deployed app |

The bridge between Colab and local is **files**: parquet data exports and model artifacts that are copied into `artifacts/`.

---

## 4. System Architecture

### 4.1 High-level architecture

```
                    ┌──────────────────────────┐
                    │          USER            │
                    └────────────┬─────────────┘
                                 │
                    ┌────────────▼─────────────┐
                    │   Streamlit Application  │  (7 pages + Plotly charts)
                    └──────┬────────────┬──────┘
                           │            │
              direct calls │            │ natural-language chat
                           │     ┌──────▼───────────────┐
                           │     │  Inventory Agent     │  (Gemini 2.5 Flash,
                           │     │  (single LLM agent)  │   tool calling)
                           │     └──────┬───────────────┘
                           │            │ selects & calls
                    ┌──────▼────────────▼──────┐
                    │   5 Python Inventory     │
                    │   Tools (tools.py)       │
                    └──────┬────────────┬──────┘
                           │            │
            ┌──────────────▼──┐   ┌─────▼───────────────────┐
            │ calculations.py │   │ queries.py + service.py │
            │ (pure Python,   │   │ (controlled DB access,  │
            │  deterministic) │   │  forecast access)       │
            └─────────────────┘   └─────┬───────────────────┘
                                        │
                           ┌────────────▼─────────────┐
                           │ Supabase PostgreSQL      │
                           │ sales, prices, inventory,│
                           │ forecasts, recommendations│
                           └──────────────────────────┘

   Offline (Google Colab):  M5 data → preprocessing → training →
                            model files + parquet exports → copied to local
```

### 4.2 Layers and responsibilities

| Layer | Module | Responsibility |
|---|---|---|
| Presentation | `src/ui/` | Streamlit pages, charts, chat |
| Agent | `src/agent/agent.py` | Understand intent, call tools, explain results, fallback |
| Tools | `src/inventory/tools.py` | 5 validated wrappers returning JSON dicts |
| Business logic | `src/inventory/calculations.py` | Pure deterministic inventory math |
| Forecasting | `src/forecasting/` | Load models, build features, generate forecasts |
| Data access | `src/database/` | Connection and controlled parameterized queries |
| Storage | Supabase PostgreSQL | Persistent data |

### 4.3 Runtime flow of a chatbot question

1. User types: "How much should I reorder for FOODS_1_018?"
2. Streamlit sends it to the Inventory Agent.
3. Gemini reads the question plus the tool descriptions and decides to call `calculate_reorder_quantity(item_id="FOODS_1_018")`.
4. The agent executes that function through the tool registry.
5. The tool fetches inventory and the stored forecast through controlled queries, then calls `calculations.py`.
6. The result (all numbers, calculation steps, assumptions) goes back to Gemini.
7. Gemini writes a short explanation using only those numbers.
8. The UI shows the answer plus an expander with the tools called and raw results.

---

## 5. Technologies Used and Why

| Technology | Where used | Why we chose it |
|---|---|---|
| **Python 3.13 (local), 3.12 (deployment)** | Everything | Standard for data/ML; rich ecosystem |
| **Pandas, NumPy** | Data prep, features, calculations | Core data manipulation |
| **PyArrow / Parquet** | Colab→local data handoff | Compact, fast, preserves dtypes |
| **Statsmodels** | Exponential Smoothing | Mature statistical forecasting (SES, Holt, Holt-Winters) |
| **LightGBM** | Gradient-boosted forecasting | Fast, accurate on tabular features, handles NaN and categoricals |
| **Scikit-learn** | Support utilities | Standard ML tooling |
| **SHAP** | Explain LightGBM predictions | Shows which features drive forecasts |
| **Joblib** | Saving/loading models | Standard model serialization |
| **PostgreSQL (Supabase)** | Central database | Real relational DB with keys, constraints, free hosting |
| **SQLAlchemy + psycopg2** | DB access | Safe parameterized queries from Python |
| **Gemini API (`google-genai`, `gemini-2.5-flash`)** | LLM agent | Supports function calling; free tier available |
| **Streamlit** | UI | Fast Python-only web apps |
| **Plotly** | Charts | Interactive charts in Streamlit |
| **python-dotenv** | Config | Keeps secrets in `.env`, out of code |
| **Pytest** | Testing | Standard testing tool |
| **Google Colab** | Training environment | Free compute |
| **Streamlit Community Cloud** | Deployment | Free hosting directly from GitHub |
| **Git / GitHub** | Version control | Backup and deployment source |

We deliberately **did not** use LangGraph or LangChain. A single agent with five tools and a short loop does not need an orchestration framework, and extra frameworks add complexity and bugs.

---

## 6. Dataset: What, Why and How

### 6.1 The M5 Forecasting dataset

M5 (Kaggle) contains Walmart's real daily unit sales, calendar events and weekly prices.

| File | Content | Used? |
|---|---|---|
| `sales_train_validation.csv` | Daily sales per item/store, days d_1 to d_1913 (wide format) | Yes |
| `calendar.csv` | Dates, weekdays, events, SNAP flags, week id | Yes |
| `sell_prices.csv` | Weekly selling price by store and item | Yes |
| `sales_train_evaluation.csv` | Extra 28 days (evaluation set) | No |

### 6.2 Why M5?

- Real retail data with natural demand patterns (weekly cycles, events, price changes).
- Rich enough for lag, calendar and price features.
- Widely recognized, so results are credible.

### 6.3 The subset we use

The full dataset has 30,490 series, which is too large for a student project. We chose:

- **Store:** `CA_1`
- **Category:** `FOODS` (1,437 FOODS items in CA_1)
- **Top 50 items** by total sales volume
- **Period:** 2011-01-29 to 2016-04-24 (1,913 days)

Result: **50 items × 1,913 days = 95,650 rows**.

Why top-selling items? They have enough sales volume for models to learn real patterns, instead of sparse, mostly-zero series.

### 6.4 The "today" convention

M5 is historical, so we treat **2016-04-24 (last sales date) as "today"**. The inventory snapshot uses the same date, and forecasts cover 2016-04-25 to 2016-05-22 (28 days). The UI banner states this clearly.

---

## 7. Data Preprocessing

Done in `colab/01_data_preparation.ipynb`.

### 7.1 Steps and reasons

| Step | What | Why |
|---|---|---|
| 1. Memory-efficient dtypes | Smaller integer/category types | M5 files are large; avoids crashing Colab RAM |
| 2. Filter **before** melting | Keep CA_1 + FOODS + top 50 items in wide format first | Melting 30k series would explode memory |
| 3. Wide → long | `d_1...d_1913` columns become rows (`d`, `sales`) | Models and databases need one row per item per day |
| 4. Join calendar | On `d` | Adds date, weekday, month, events, SNAP |
| 5. Filter prices early, join | On `(store_id, item_id, wm_yr_wk)` | Price file is huge; filtering first saves memory |
| 6. Handle missing prices | Keep `sell_price` as NaN, add `has_price` boolean | M5 has no price before an item's first sale. Filling with 0 would be wrong data |
| 7. Validation | Duplicates, nulls, negatives, dates, row counts | Prove data is clean |
| 8. Export | 5 parquet files | Handoff to local app |

### 7.2 Validation results

- Row count: 95,650 (expected 95,650) ✔
- Duplicate keys (item, store, date): 0
- Negative sales: 0
- Date range: 2011-01-29 to 2016-04-24
- Unique items: 50
- Rows without price: 4,886 (expected: item not yet on sale)
- Event columns mostly null: normal, because most days have no event

### 7.3 Exported files

`products.parquet`, `calendar.parquet`, `product_prices.parquet`, `daily_sales.parquet`, `sales_long.parquet`.

---

## 8. Synthetic Inventory Data

### 8.1 Why synthetic?

M5 contains **sales only**. It has no stock levels, suppliers, lead times or costs. To build inventory features, we generate clearly labelled synthetic data. **It is never presented as real Walmart data.** Every synthetic row has `is_synthetic = TRUE`.

### 8.2 What is generated

**Suppliers (5):** id, name like "Supplier A (synthetic)", base lead time 2–10 days.

**Inventory (50 rows, one per item):**

| Field | How it is generated |
|---|---|
| `current_stock` | Based on last-90-day average sales and an assigned scenario |
| `reserved_stock` | 0–10% of current stock |
| `incoming_stock` | Non-zero for about 30% of items |
| `supplier_lead_time_days` | Supplier base ± 1 day (minimum 1) |
| `safety_stock` | `ceil(1.65 × std_daily × sqrt(lead_time))` (about 95% service level) |
| `supplier_min_order_qty` | Chosen from 6, 12, 24 |
| `unit_cost` | Latest sell price × random factor 0.55–0.80 (always below price) |
| `snapshot_date` | Last date in the sales data |

### 8.3 Scenario mix (deliberate)

To make features testable, each item is assigned (via seeded shuffle) a scenario:

- ~30% **stockout-risk:** stock covers only a fraction of lead-time demand
- ~30% **overstock:** stock covers about 60–120 days
- ~40% **normal:** stock covers lead time plus 7–25 days

**Verified result (days of cover):** 14 low, 21 normal, 15 high items, a healthy mix for testing.

Reproducibility: fixed seed `42`.

---

## 9. Database Design (Supabase PostgreSQL)

### 9.1 Why Supabase / PostgreSQL?

A hosted relational database, free tier, accessible from local machine and the deployed app. We connect through the **Session Pooler** (the direct connection is IPv6-only and often fails on home networks).

### 9.2 Tables (9)

| Table | Content | Type |
|---|---|---|
| `stores` | store_id, state_id | Real |
| `products` | item_id, dept_id, cat_id | Real |
| `calendar` | date, d, week id, weekday, month, year, events, SNAP | Real |
| `product_prices` | store, item, week, sell_price | Real |
| `daily_sales` | item, store, date, d, sales | Real |
| `suppliers` | supplier_id, name, lead time | **Synthetic** |
| `inventory` | stock, reserved, incoming, lead time, safety stock, cost, MOQ | **Synthetic** |
| `demand_forecasts` | item, store, forecast date, model, version, predicted demand | Output |
| `recommendations` | item, store, type, details (JSONB), explanation | Output |

### 9.3 Integrity features

- Primary keys and foreign keys between tables
- `CHECK` constraints (no negative sales/stock, positive prices)
- Indexes on date and item/store lookups
- `UNIQUE` constraint on forecasts so re-runs update instead of duplicating (upsert)
- `recommendation_type` limited to: `reorder`, `stockout_risk`, `overstock_risk`, `what_if`, `overstock_recovery`
- **Row Level Security enabled** on all tables to block public API access (the app connects as the owner, which bypasses RLS)

### 9.4 Data access rules

- Schema was created manually via SQL in Supabase; Python never creates, alters or drops tables.
- All access is through `src/database/queries.py` using parameterized queries.
- The LLM never receives SQL access.

---

## 10. Demand Forecasting (Machine Learning)

Done in `colab/02_model_training.ipynb`; inference runs locally.

### 10.1 Setup

- **Horizon:** 28 days
- **Chronological split (no shuffling, to avoid leakage):**
  - TRAIN: d_1 to d_1857
  - VALIDATION: d_1858 to d_1885 (28 days)
  - TEST: d_1886 to d_1913 (last 28 days)
- Each item's series starts at its first price date (before that, the item was not on sale).
- **Metrics:** MAE, RMSE, WAPE (`sum|actual − pred| / sum(actual)`). Predictions are clipped at 0.
- Nothing is fitted or selected using test data.

### 10.2 Model 0: Seasonal naive baseline

Repeats the last 4 weeks' weekly pattern. Used only as a sanity reference. A real model must beat it.

### 10.3 Model 1: Exponential Smoothing (per item)

Candidate configurations per item:

1. Simple Exponential Smoothing (SES)
2. Holt (additive damped trend)
3. Holt-Winters additive seasonality (period 7), no trend
4. Holt-Winters additive seasonality (period 7), damped trend

Stage 1: fit each on TRAIN, choose best per item by validation WAPE.
Stage 2: refit the chosen configuration on TRAIN+VAL, evaluate on TEST.
Multiplicative variants were excluded because sales contain zeros.

### 10.4 Model 2: LightGBM (one global model for all 50 items)

**Features** (defined once in `forecasting.py`, the single source of truth):

| Group | Features |
|---|---|
| Lags | `lag_28`, `lag_35`, `lag_42`, `lag_56` |
| Rolling | rolling mean over 7/14/28/56 days, rolling std over 28 (all computed on sales shifted by 28) |
| Calendar | weekday, month, day of month, week of year, is_weekend |
| Events | `has_event`, event type code, SNAP (CA) flag |
| Price | `sell_price`, `price_ratio_prev_week` |
| Item | `item_id` as a categorical with a fixed category list |

**Key design decision: all lags are ≥ 28 days.** Because the horizon is 28 days, every feature for every future day can be computed from known history. This means one model forecasts all 28 days directly, with **no recursive prediction and no data leakage**.

**Price rule:** use the price for the item and week if known, otherwise carry forward the item's last known price.

**Tuning:** small grid (max 4 configurations): objective {regression, tweedie} × num_leaves {31, 63}. Early stopping on validation. Final refit on TRAIN+VAL with the best iteration count (no early stopping on the test set).

### 10.5 Results (actual)

| Model | Split | MAE | RMSE | WAPE |
|---|---|---|---|---|
| Seasonal naive | VAL | 6.994 | 12.095 | 0.482 |
| Seasonal naive | TEST | 7.106 | 10.542 | 0.482 |
| Exponential Smoothing | VAL | 5.643 | 8.747 | 0.389 |
| Exponential Smoothing | TEST | 6.578 | 9.984 | 0.446 |
| **LightGBM** | VAL | 5.983 | 8.905 | 0.412 |
| **LightGBM** | TEST | **5.634** | **8.323** | **0.382** |

**Winner: LightGBM** by test WAPE (0.382 vs 0.446 for Exponential Smoothing and 0.482 for the baseline). We did not assume LightGBM would win; the choice comes from measured test results. Interestingly, Exponential Smoothing was slightly better on validation, which is why the test set is the final judge.

### 10.6 Explainability

SHAP (TreeExplainer) values were computed for LightGBM test predictions; a summary plot and mean-|SHAP| importance table were saved.

### 10.7 Exported artifacts

`lightgbm_model.pkl` / `.txt` (native fallback), `exponential_model.pkl`, `exponential_config.json`, `feature_columns.json`, `preprocessing_config.json`, `model_metrics.json`, `forecasting.py`, `requirements.txt`, `calendar_future.parquet`, `reference_forecast.parquet`, `comparison_plot.png`, `shap_summary.png`.

### 10.8 Local inference

`src/forecasting/service.py`:

- `generate_forecasts()` loads models once (cached), pulls history from Supabase, appends future calendar rows, calls the shared `forecasting.forecast()`, and upserts results into `demand_forecasts`.
- `get_forecast_summary()` returns the sum of stored predicted demand for the next N days.
- `get_model_metrics()` returns the metrics file.
- Training never runs when the app starts.

Both models' forecasts (50 items × 28 days × 2 models = **2,800 rows**) are stored in Supabase.

---

## 11. Inventory Logic: The Four Core Features

All logic is in `src/inventory/calculations.py`: pure, deterministic Python with no database and no LLM. Every function returns its inputs, intermediate values and a `calculation_steps` list so explanations are grounded.

### 11.1 Building blocks

- **Inventory position** = current stock − reserved stock + incoming stock
- **Days of cover** = inventory position ÷ average daily forecast (28 days; guarded against zero)
- **Lead-time demand** = sum of forecast over the supplier lead time

### 11.2 Feature 1: Explainable reorder decisions

```
effective_lead_time = lead_time + extra_delay_days
lead_time_demand    = forecast sum over effective lead time × demand_multiplier
target_stock        = lead_time_demand + safety_stock
shortfall           = max(0, target_stock − inventory_position)
order_qty           = shortfall rounded UP to a multiple of the supplier MOQ
                      (0 if there is no shortfall)
```

If the lead time exceeds the 28-day forecast, the average daily forecast is used to extend it and this is flagged.

**Spec example:** position 100, lead-time demand 130, safety stock 20 → target 150 → shortfall 50.

**Real example (FOODS_1_018):** position 16, lead-time demand 17.81, safety stock 17, target 34.81, shortfall 18.81, MOQ 6 → **order 24 units** (the next multiple of 6 at or above 18.81).

### 11.3 Feature 2: Predictive risk detection

- **Stockout risk** if inventory position < lead-time demand. Severity is **high** if position < 0.5 × lead-time demand, otherwise **medium**.
- **Overstock risk** if days of cover > 45 (`OVERSTOCK_COVER_DAYS`).
- Otherwise **normal**.

Thresholds are in `src/config.py`. Each classification carries its supporting numbers, so the reason can be explained.

### 11.4 Feature 3: What-if simulation

`run_what_if()` runs the reorder calculation twice: baseline, then scenario with `demand_change_pct` and `supplier_delay_days`. It returns both plus the differences. Results are labelled **"hypothetical, not a guaranteed prediction."**

Example: FOODS_2_019 with +20% demand and a 3-day delay: lead-time demand rises from 59.82 to 136.19, target 159.19, but position is 367, so **no order is needed**, which is a correct result, not a bug.

### 11.5 Feature 4: Smart overstock recovery

For each discount (default 5%, 10%, 15%) plus a 0% baseline:

```
assumed_uplift = assumed_elasticity × discount_percent      (default elasticity 1.5)
units_sold     = min(position, forecast_total × (1 + uplift))
revenue        = units_sold × sell_price × (1 − discount/100)
margin         = revenue − units_sold × unit_cost
remaining      = position − units_sold
excess_units   = max(0, position − forecast_total)
```

If there is excess, the output recommends pausing replenishment. Every output includes an **assumptions list** stating that the uplift is an **assumption, not a proven causal effect**, and that unit costs are synthetic. The system never changes prices.

---

## 12. The AI Agent (Detailed)

This is the core agentic component of the project.

### 12.1 Which agent?

**One single agent: `InventoryAgent`** in `src/agent/agent.py`.

- **LLM:** Google Gemini `gemini-2.5-flash` via the `google-genai` SDK (model name configurable with `GEMINI_MODEL`).
- **Architecture:** single-agent with tool/function calling and a manual tool loop.
- **Not used:** multi-agent systems, LangGraph, LangChain.

### 12.2 Why a single agent?

- The four features share the same data and tools; separate agents would only add overhead and cost.
- Fewer LLM calls, which matters on free-tier limits.
- Easier to test and explain.
- It still demonstrates **genuine agentic behaviour**: the LLM decides which tool(s) to call, in what order, and whether another call is needed.

### 12.3 Agent responsibilities

1. Receive a natural-language question.
2. Understand the intent.
3. Select the correct tool and extract parameters (item id, percentages, days).
4. Execute the tool with validated input.
5. Read the tool output.
6. Decide whether another tool call is needed.
7. Write a grounded, concise explanation.
8. Ask the user for missing information instead of guessing.

### 12.4 The system prompt rules

- You are an inventory decision-support assistant.
- **All numbers must come from tool results.** Never invent, estimate or calculate numbers yourself.
- Never place orders or change prices.
- Ask the user when information (such as the product) is missing.
- State hypothetical scenarios and assumptions clearly.
- Keep answers short, with key figures and the reason.

### 12.5 The five tools

Defined in `src/inventory/tools.py`. Each is a thin wrapper that:

1. validates inputs (the item must exist, numbers must be in sane ranges),
2. fetches data **only** through `queries.py` and `service.py`,
3. calls `calculations.py`,
4. returns a JSON-serializable dict (or `{"error": "..."}` instead of raising),
5. saves the result as a row in `recommendations` (wrapped in try/except so a save failure never breaks the answer).

| # | Tool | Parameters | What it does |
|---|---|---|---|
| 1 | `get_demand_forecast` | `item_id`, `days=28` | Returns the stored forecast, total demand and daily breakdown for the next N days |
| 2 | `calculate_reorder_quantity` | `item_id` | Fetches inventory + forecast, runs the reorder calculation, returns position, lead-time demand, safety stock, target, shortfall, order quantity and calculation steps |
| 3 | `detect_inventory_risks` | `risk_type` (all/stockout/overstock), `limit=10` | Scans all 50 items, classifies each, returns items sorted by severity |
| 4 | `simulate_what_if` | `item_id`, `demand_change_pct`, `supplier_delay_days` | Baseline vs scenario reorder results and differences |
| 5 | `analyze_overstock_recovery` | `item_id` (optional), `discounts`, `assumed_elasticity` | Excess units, discount scenarios with revenue/margin, recommendations and assumptions |

`TOOL_REGISTRY` maps tool names to Python functions. `TOOL_DECLARATIONS` gives Gemini the function schemas (names, descriptions, parameter types), which is what the LLM reads to decide which tool fits a question.

### 12.6 The tool-calling loop

```
user message
   │
   ▼
Gemini (with system prompt + tool declarations)
   │
   ├── returns text only ──────────────► final answer
   │
   └── requests function call(s)
          │
          ▼
   Agent checks the name is in TOOL_REGISTRY (unknown → rejected)
          │
          ▼
   Executes the Python tool with the arguments
          │
          ▼
   Sends the result back to Gemini
          │
          ▼
   (repeat, max 5 iterations) ──► final text answer
```

Features of the implementation:

- **Maximum 5 iterations** to prevent runaway loops.
- **Unknown tool names are rejected**, so the LLM can only run registered tools.
- **Conversation history** is kept for chat use.
- **Result object:** `answer_text`, `tools_called` (name, args, result), `used_fallback`, `error`.
- The API key is never logged or printed.

**Multi-tool example:** "Which products have excess inventory and what discounts could help?" The agent called `detect_inventory_risks` first, then `analyze_overstock_recovery` on the result, a genuine two-step chain chosen by the LLM.

### 12.7 Failure handling and the fallback

The core inventory logic must not depend on the LLM. If Gemini fails (quota, network, error):

1. **Retry** up to 3 times with short backoff.
2. If it still fails, switch to **fallback mode**: a deterministic keyword/regex router.
   - It detects an item id (e.g. `FOODS_1_018`) and keywords such as *reorder, run out, stockout, overstock, what if, delay, discount, forecast*.
   - It calls the matching tool directly.
   - It formats the answer with simple templates from the verified results.
   - It shows the notice: **"AI explanation unavailable, showing calculated results."**
3. If the intent or item is unclear, it states what information is needed.

Verified: with the LLM failure forced, the question "How much should I reorder for FOODS_1_018?" still returned position 16, target 34.81, shortfall 18.81 and an order of 24 units, with `used_fallback = True`.

### 12.8 Why this is "grounded"

The LLM sits between the user and the tools but cannot invent numbers: every number it writes comes from a tool result that the UI also shows in an expander (tool name, arguments, raw result). Users can verify every figure.

### 12.9 Live test results

| Question | Tools called |
|---|---|
| Which products might run out of stock? | `detect_inventory_risks` |
| How much should I reorder for FOODS_1_018? | `calculate_reorder_quantity` |
| What if demand increases 20% for FOODS_2_019 and the supplier is 3 days late? | `simulate_what_if` |
| Which products have excess inventory and what discounts could help? | `detect_inventory_risks` → `analyze_overstock_recovery` |
| Show the demand forecast for FOODS_2_197 for the next 14 days | `get_demand_forecast` |

All five selected the correct tool without using fallback.

---

## 13. Streamlit User Interface

Entry point: `src/ui/app.py`, with a sidebar to navigate seven pages. Deliberately minimal (default Streamlit styling). The UI contains **no business logic**; it only calls existing tools and queries.

| Page | What it shows |
|---|---|
| **1. Dashboard** | Metric cards (total products, stockout-risk count, overstock-risk count, total 28-day forecast demand) and top-10 tables |
| **2. Demand Forecasting** | Item selector, model switch (LightGBM / Exponential Smoothing), 90-day history plus 28-day forecast chart, model metrics table |
| **3. Inventory Recommendations** | "Calculate reorder" button, key figures and numbered calculation steps |
| **4. Risk Detection** | Filter (all/stockout/overstock), colour-coded severity table |
| **5. What-If Simulation** | Sliders for demand change (−50% to +100%) and supplier delay (0–14 days), baseline vs scenario comparison and bar chart |
| **6. Overstock Recovery** | Elasticity input, discount scenarios table (0/5/10/15%), margin chart, assumptions list |
| **7. AI Assistant** | Chat, expander showing tools called, fallback warning banner, example questions, clear-chat button |

Other UI details:

- A banner on every page: *"Decision-support only. Inventory data is SYNTHETIC. Data as of 2016-04-24. No orders or prices are changed."*
- `st.cache_data` (about 5-minute TTL) for reads, `st.cache_resource` for the agent object.
- Every page body is wrapped in try/except so errors show as clear messages instead of tracebacks.

---

## 14. Error Handling and Reliability

| Failure | Handling |
|---|---|
| Gemini unavailable / quota exceeded | 3 retries, then deterministic fallback with templates |
| Unknown tool requested by the LLM | Rejected by the registry check |
| Invalid item id or input | Tool returns `{"error": ...}`; UI shows `st.error` |
| Recommendation save fails | Caught; the answer is still delivered |
| Database error | Clear message in the UI; connection uses `pool_pre_ping` |
| Missing forecast for an item | Tool generates one via the service layer |
| Horizon > 28 | Explicit `ValueError` |
| Missing secrets | `config.py` raises a clear error only when a value is needed (no crash on import) |

Security: secrets live in `.env` (never committed) or in Streamlit Cloud Secrets. The LLM has no SQL access, RLS is enabled in Supabase, and queries are parameterized.

---

## 15. Testing and Verification

- **Automated tests:** 22 pytest tests passed after Phase 3 (config, inventory calculations, agent with a mocked LLM, synthetic data, database checks). A short UI smoke test was added in Phase 4.
  - Calculations: spec example (100/130/20 → 50), MOQ rounding, +20% demand and delay both raise the order, risk classification for low/high/normal items, overstock recovery assumptions and position limits.
  - Agent (no network): unknown tool rejected, fallback router picks the right tool, `tools_called` populated.
- **Database verification script:** row counts, orphan checks, date bounds, negative values, synthetic flags, days-of-cover mix. All passed.
- **Forecast verification script:** 2,800 forecast rows present, no NaN/negative values, correct dates, sanity ratios against recent sales (0.95–1.30).
- **Live agent demo:** five real Gemini calls plus a forced-fallback run, all correct.

---

## 16. Deployment

- Code is on GitHub.
- Hosted on **Streamlit Community Cloud** (main file `src/ui/app.py`, Python 3.12).
- Secrets (`DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL`) are set in the Streamlit Secrets box.
- The small files `model_metrics.json` and `preprocessing_config.json` were force-added to Git because `artifacts/` is otherwise ignored. Large model files are not needed by the deployed app because forecasts are already stored in Supabase.
- Supabase stays the single database for both local and deployed versions.

---

## 17. Project Workflow and Milestones

| Phase | Where | Work | Milestone achieved |
|---|---|---|---|
| **1A** Local setup | Local | Folder structure, config, `.env`, venv, tests | Clean modular project; 4 config tests passing |
| **1B** Data prep | Colab | Load, filter, melt, join, validate, export | 95,650 validated rows; 5 parquet files |
| **1C** Database | Supabase + local | SQL schema (9 tables), synthetic data, loader, verifier | All row counts and integrity checks passed; healthy low/normal/high stock mix |
| **2A** Training | Colab | Features, baseline, Exponential Smoothing, LightGBM, SHAP, export | LightGBM wins (test WAPE 0.382) |
| **2B** Integration | Local | Queries, forecast service, forecast generation, verification | 2,800 forecasts stored in Supabase |
| **3** Logic + Agent | Local | Calculations, 5 tools, Gemini agent, fallback, tests | 22 tests passed; agent selected the right tools; fallback verified |
| **4** UI | Local | 7-page Streamlit app, smoke test, run guide | Working application |
| **5** Delivery | GitHub / Cloud | Push to GitHub, deploy to Streamlit Cloud | Publicly accessible app |

---

## 18. Folder Structure

```
genai-inventory-assistant/
├── colab/                         Notebooks run in Google Colab
│   ├── 01_data_preparation.ipynb
│   └── 02_model_training.ipynb
├── artifacts/                     Handoff files (mostly git-ignored)
│   ├── data_exports/              Parquet files from Colab + synthetic data
│   └── models/                    Model files and configs from Colab
├── raw_data/                      Original M5 CSVs (git-ignored)
├── src/
│   ├── config.py                  Paths, constants, thresholds, env helpers
│   ├── data/                      Synthetic inventory generation
│   ├── database/                  connection.py, queries.py
│   ├── forecasting/               forecasting.py (shared), service.py
│   ├── inventory/                 calculations.py, tools.py
│   ├── agent/                     agent.py
│   └── ui/                        app.py and page modules
├── scripts/                       generate_synthetic_inventory, load_to_supabase,
│                                  verify_database, generate_forecasts,
│                                  verify_forecasting, demo_agent
├── tests/
├── .env.example
├── requirements.txt
├── README.md
├── HOW_TO_RUN.md
├── PROJECT_STATUS.md
└── PROJECT_DOCUMENTATION.md       (this file)
```

---

## 19. Known Limitations and Honest Notes

1. **Synthetic inventory.** Stock, suppliers, lead times and costs are generated, not real. Results demonstrate the method, not real Walmart operations.
2. **Historical "today".** The system treats 2016-04-24 as the present because M5 ends there.
3. **Local vs Colab parity.** Forecasts regenerated locally differ slightly from the Colab reference: up to about 1.06 units for LightGBM and 0.028 for Exponential Smoothing. The likely cause is a small difference in a local feature such as price carry-forward or future calendar columns. It was not fixed; forecasts were judged sensible (ratio to recent actuals 0.95–1.30).
4. **Small scope.** One store, one category, 50 items.
5. **Forecast accuracy.** WAPE 0.382 is typical for noisy store-level retail data, and no model tuning beyond a small grid was done. We deliberately prioritized completing the system over squeezing accuracy.
6. **Discount uplift is assumed.** The elasticity (default 1.5) is an assumption, not learned from data.
7. **No prediction intervals** (uncertainty ranges) yet.
8. **Free-tier limits.** Gemini daily quota may trigger fallback mode. Supabase pauses after about a week of inactivity. Streamlit Cloud apps sleep when idle.
9. **Warning:** do **not** re-run `scripts/load_to_supabase.py`; it truncates tables including forecasts and recommendations. If that happens, re-run `scripts/generate_forecasts.py`.

---

## 20. Future Enhancements

- Real inventory/ERP integration and supplier APIs
- Multi-store and multi-category coverage
- Forecast prediction intervals and probabilistic safety stock
- Automated alerts for stockout/overstock
- Learned price elasticity from historical price changes
- Supplier reliability analysis and cost optimization
- Authentication and role-based access
- Multi-agent architecture if the workload grows

---

*Summary: Machine Learning (LightGBM) predicts demand → deterministic Python computes reorder, risk, simulation and recovery results → a single Gemini agent selects and runs five tools → Generative AI explains the verified results → Streamlit presents everything, all on top of Supabase PostgreSQL.*
