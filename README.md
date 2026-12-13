# GenAI Powered Inventory Assistant – Intelligent Inventory & Demand Planning

A decision-support system for retail inventory and demand planning. It **recommends** actions—it never places orders or changes prices automatically.

**Core idea:** Machine Learning predicts demand. Deterministic Python functions calculate inventory decisions. One LLM agent coordinates the tools, and Generative AI explains verified results in plain language.

## Architecture

1. **Google Colab (`colab/`)**: Data preparation and all ML training (loading M5 Forecasting Accuracy data, cleaning, feature engineering, training & comparing Exponential Smoothing and LightGBM models, and exporting parquet data and model artifacts).
2. **Local Application (`src/`)**: Synthetic inventory & supplier data generation, Supabase data loading, forecasting inference, deterministic inventory & what-if simulation tools, Gemini-powered Inventory Agent, and Streamlit + Plotly dashboard & chatbot UI.
3. **Supabase PostgreSQL**: The sole database, accessed exclusively through controlled SQLAlchemy functions (never direct LLM SQL access).

## Setup Instructions (Windows)

1. **Create a virtual environment:**
   ```powershell
   python -m venv .venv
   ```

2. **Activate the virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your credentials:
   ```powershell
   Copy-Item .env.example .env
   ```
   - `DATABASE_URL`: Your Supabase PostgreSQL Session Pooler connection string.
   - `GEMINI_API_KEY`: Your Google Gemini API key.

## Colab to Local File Handoff

Google Colab and the local application communicate via exported files placed manually into `artifacts/`:

- **Parquet data exports** (cleaned sales, features, forecasts, evaluation metrics) $\rightarrow$ place in `artifacts/data_exports/`
- **Trained model artifacts** (serialized Exponential Smoothing and LightGBM models) $\rightarrow$ place in `artifacts/models/`

## Phase 1 Step C: Synthetic Inventory & Supabase Loading

Run these commands in order from the project root (with `.venv` activated):

```powershell
# 1. Generate synthetic suppliers and inventory from sales_long.parquet
python scripts/generate_synthetic_inventory.py

# 2. Load M5 parquet exports and synthetic data into Supabase PostgreSQL
python scripts/load_to_supabase.py

# 3. Verify row counts, foreign-key integrity, and inventory distribution in Supabase
python scripts/verify_database.py

# 4. Run unit and database integration tests
python -m pytest -v
```

## Colab-to-Local Export Placement

| Colab Export Folder | Local Destination | Contents |
| :--- | :--- | :--- |
| `gen_ai_inventory/exports/` | `artifacts/data_exports/` | `products.parquet`, `calendar.parquet`, `product_prices.parquet`, `daily_sales.parquet`, `sales_long.parquet` |
| `gen_ai_inventory/model_export/` | `artifacts/models/` | `lightgbm_model.pkl`, `lightgbm_model.txt`, `exponential_model.pkl`, `exponential_config.json`, `feature_columns.json`, `preprocessing_config.json`, `model_metrics.json`, `calendar_future.parquet`, `reference_forecast.parquet`, `requirements.txt`, plots |
| `gen_ai_inventory/model_export/forecasting.py` | `src/forecasting/forecasting.py` | Shared feature engineering & inference module (must match training) |

## Phase 2 Step B: Forecasting Inference & Verification

```powershell
# 1. Generate 28-day forecasts for both models and save to Supabase
python scripts/generate_forecasts.py

# 2. Verify local-vs-Colab parity, stored forecasts, and sanity ratios
python scripts/verify_forecasting.py

# 3. Run all unit and integration tests
python -m pytest -v
```

## Phase 3: Inventory Calculations & Gemini Agent

```powershell
# 1. Run the 5-question live Gemini agent demo (+ forced fallback)
python scripts/demo_agent.py

# 2. Run all unit and integration tests
python -m pytest -v
```

## Phase 4: Streamlit Dashboard & AI Assistant UI

```powershell
# Start the Streamlit web application
streamlit run src/ui/app.py
```

## Running with Docker

Ensure `.env` exists (`Copy-Item .env.example .env` with `DATABASE_URL` and `GEMINI_API_KEY`) and any exported models/data are placed under `artifacts/`, then run:

```powershell
# Build and start the Streamlit UI on http://localhost:8501
docker compose up --build
```

Or build and run directly with `docker`:

```powershell
docker build -t genai-inventory-assistant .
docker run --rm -p 8501:8501 --env-file .env -v "${PWD}/artifacts:/app/artifacts" genai-inventory-assistant
```

To run tests or scripts inside the container:

```powershell
docker compose run --rm app pytest -v
```

See [HOW_TO_RUN.md](HOW_TO_RUN.md) for a complete beginner-friendly Windows PowerShell guide.
