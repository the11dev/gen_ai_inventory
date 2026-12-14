# GenAI-Powered Inventory Assistant
### Intelligent Inventory Management & Demand Planning System

An AI-driven decision-support platform designed to improve retail inventory management through demand forecasting, inventory optimization, and intelligent recommendations.

The system combines machine learning, deterministic business logic, and Generative AI to help users make informed inventory decisions. It provides actionable recommendations without automatically executing purchase orders, modifying prices, or making changes to inventory.

**Core Concept:** Machine Learning models forecast future product demand, Python-based business logic determines optimal inventory decisions, and a Gemini-powered AI agent orchestrates these capabilities while translating verified results into clear, human-readable insights.

---

## System Architecture

The application is organized into three primary components:

1. **Google Colab (`colab/`) – Data Processing & Model Development**
   - Load and preprocess the M5 Forecasting Accuracy dataset.
   - Perform data cleaning and feature engineering.
   - Train and evaluate Exponential Smoothing and LightGBM forecasting models.
   - Compare model performance using appropriate evaluation metrics.
   - Export processed datasets in Parquet format and trained model artifacts for local deployment.

2. **Local Application (`src/`) – Business Logic & Application Layer**
   - Generate synthetic inventory records and supplier information.
   - Load datasets and inventory records into Supabase.
   - Perform demand forecasting through trained model inference.
   - Implement deterministic inventory calculations and what-if simulations.
   - Integrate a Gemini-powered Inventory Assistant for tool orchestration and natural-language explanations.
   - Provide an interactive dashboard and conversational interface using Streamlit and Plotly.

3. **Supabase PostgreSQL – Database Layer**
   - Serve as the centralized and persistent data storage system.
   - Store product information, sales history, supplier details, inventory records, and forecast results.
   - Access database operations exclusively through controlled SQLAlchemy-based Python functions.
   - Prevent direct database query generation or execution by the LLM agent.

---

## Installation & Configuration (Windows)

Follow these steps to configure the project locally.

### 1. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 2. Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Required Packages

```powershell
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a local `.env` file using the provided example configuration:

```powershell
Copy-Item .env.example .env
```

Update the following environment variables with your credentials:

- `DATABASE_URL`: Supabase PostgreSQL Session Pooler connection string.
- `GEMINI_API_KEY`: Google Gemini API key.

---

## Colab-to-Local Artifact Integration

Model development and training are performed independently in Google Colab, while forecasting inference and application execution take place locally.

The integration between these environments is managed through manually exported files.

Place the exported artifacts in the following directories:

- **Processed datasets and Parquet exports:** `artifacts/data_exports/`
- **Trained forecasting models and configuration files:** `artifacts/models/`

This approach separates model training from application execution and allows the local application to consume trained models without repeating the entire training process.

---

## Phase 1 – Step C: Synthetic Data Generation & Database Initialization

This phase establishes the initial inventory dataset and populates the Supabase database.

Execute the following commands sequentially from the project root with the virtual environment activated.

```powershell
# 1. Generate synthetic supplier and inventory records using sales_long.parquet
python scripts/generate_synthetic_inventory.py

# 2. Import M5 datasets and synthetic inventory records into Supabase
python scripts/load_to_supabase.py

# 3. Validate database records, foreign-key relationships, and inventory distribution
python scripts/verify_database.py

# 4. Execute unit tests and database integration tests
python -m pytest -v
```

---

## Colab-to-Local Export Mapping

Transfer the generated files from Google Colab to their corresponding locations in the local project.

| Google Colab Source | Local Project Destination | Exported Contents |
|---|---|---|
| `gen_ai_inventory/exports/` | `artifacts/data_exports/` | `products.parquet`, `calendar.parquet`, `product_prices.parquet`, `daily_sales.parquet`, `sales_long.parquet` |
| `gen_ai_inventory/model_export/` | `artifacts/models/` | Model files, preprocessing configurations, feature definitions, evaluation metrics, future calendar data, reference forecasts, requirements, and visualization plots |
| `gen_ai_inventory/model_export/forecasting.py` | `src/forecasting/forecasting.py` | Shared feature engineering and model inference implementation |

**Important:** The local forecasting module must remain consistent with the feature engineering and preprocessing pipeline used during model training in Google Colab. Any mismatch can result in incorrect predictions or inference errors.

---

## Phase 2 – Step B: Forecast Generation & Validation

This phase integrates the trained forecasting models into the local application and verifies prediction consistency.

Run the following commands in sequence:

```powershell
# 1. Generate 28-day demand forecasts using both trained models and persist results in Supabase
python scripts/generate_forecasts.py

# 2. Validate Colab-to-local prediction parity, stored forecasts, and sanity ratios
python scripts/verify_forecasting.py

# 3. Execute the complete unit and integration test suite
python -m pytest -v
```

---

## Phase 3: Inventory Optimization & Gemini Agent Integration

This phase introduces deterministic inventory decision-making capabilities and integrates the Gemini-powered AI agent.

The agent coordinates predefined Python tools to retrieve information, evaluate inventory scenarios, and generate context-aware explanations.

Run the following commands:

```powershell
# 1. Execute the five-question Gemini agent demonstration, including the forced fallback scenario
python scripts/demo_agent.py

# 2. Run the complete unit and integration test suite
python -m pytest -v
```

---

## Phase 4: Interactive Dashboard & AI Assistant

The final phase introduces the user-facing application, combining inventory analytics, demand forecasts, and conversational AI capabilities.

Launch the Streamlit application using:

```powershell
streamlit run src/ui/app.py

# Run all unit, integration, and UI smoke tests
python -m pytest -v

# Run agent demo (including optional AGENT_MAX_TOOL_LOOPS=1 check)
python scripts/demo_agent.py --max-loops-1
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
See [PROJECT_STATUS.md](PROJECT_STATUS.md) for architecture notes, `AGENT_MAX_TOOL_LOOPS` configuration (`1..10`, default `5`), and trade-offs.
