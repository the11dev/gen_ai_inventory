# How to Run — GenAI Inventory Assistant (Windows PowerShell)

> **Decision-support only.** Inventory, supplier lead times, MOQs, and unit costs are **SYNTHETIC** (`is_synthetic=True`). Data is as of **2016-04-24** (M5 dataset end); forecasts cover **2016-04-25 to 2016-05-22**. No orders are placed and no prices are changed.

---

## a) One-Time Setup

1. Open **Windows PowerShell** and navigate to the project folder:
   ```powershell
   cd d:\gen-ai_inventory_assistant
   ```
2. Create and activate the virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install all required packages:
   ```powershell
   pip install -r requirements.txt
   ```
4. Create your `.env` file from `.env.example`:
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and fill in:
   - `DATABASE_URL`: Your Supabase PostgreSQL **Session Pooler** connection string (`postgresql://...`).
   - `GEMINI_API_KEY`: Your Google Gemini API key.
   - *(Optional)* `GEMINI_MODEL`: Defaults to `gemini-2.5-flash`.

---

## b) Start the App

With `.venv` activated, run:
```powershell
streamlit run src/ui/app.py
```
Then open your browser to:
**http://localhost:8501**

---

## c) Stop & Restart the Next Day

- **To stop the app:** Click inside the PowerShell window and press **`Ctrl + C`**.
- **To restart the next day:**
  ```powershell
  cd d:\gen-ai_inventory_assistant
  .\.venv\Scripts\Activate.ps1
  streamlit run src/ui/app.py
  ```

---

## d) Guide to the 7 Pages

1. **Dashboard**: Shows KPI cards (total products, stockout-risk items, overstock-risk items, total 28-day forecast demand) plus tables for the top 10 stockout-risk and top 10 overstock-risk items.
2. **Demand Forecasting**: Select a product and switch between `lightgbm` (default) and `exponential_smoothing` to view a Plotly line chart of the last 90 days of actual sales plus the 28-day forecast, along with the Colab validation/test metrics table.
3. **Inventory Recommendations**: Select a product and click **Calculate reorder** to see its inventory position, lead-time demand, target stock, shortfall, recommended order quantity (rounded up to MOQ), and numbered calculation steps.
4. **Risk Detection**: Filter by `all`, `stockout_risk`, or `overstock_risk` to inspect all matching items with colour-coded severity (`🔴 high`, `🟠 medium`, `🟢 low`) and days of cover.
5. **What-If Simulation**: Select a product, adjust the **Demand Change (%)** and **Supplier Delay (days)** sliders, and click **Run simulation** to compare baseline vs. hypothetical scenario in two columns and a Plotly bar chart.
6. **Overstock Recovery**: Select **All overstocked** or a specific product, set **Assumed Price Elasticity** (default `1.5`), and click **Analyze** to view 0%, 5%, 10%, and 15% discount scenarios, a Plotly margin chart, and the required assumptions.
7. **AI Assistant**: Ask natural-language questions in the chat box (or click one of the 3 example buttons). Expand **Tools called** under any answer to inspect the exact verified tool inputs/outputs, or click **Clear chat** to reset.

---

## e) 8 Example Questions for the AI Assistant

1. `Which products might run out of stock?`
2. `How much should I reorder for FOODS_1_018?`
3. `What if demand increases by 20% for FOODS_2_019 and the supplier is 3 days late?`
4. `Which products have excess inventory and what discounts could help?`
5. `Show the demand forecast for FOODS_2_197 for the next 14 days.`
6. `What is the reorder recommendation for FOODS_3_785?`
7. `What happens if demand drops by 15% for FOODS_3_635?`
8. `Analyze overstock recovery for FOODS_3_295 with 10% and 20% discounts.`

---

## f) Troubleshooting

- **Supabase project paused**: Free-tier Supabase projects pause after inactivity. Log into the Supabase dashboard, click **Restore project**, wait 1–2 minutes, and refresh the app.
- **Gemini errors or quota exceeded**: The agent retries 3 times automatically, then switches to **deterministic fallback mode**—routing your question via keywords/regex to the exact Python tool and displaying `"AI explanation unavailable, showing calculated results"` with a warning banner.
- **`ModuleNotFoundError` / "module not found"**: Make sure your virtual environment is activated (`.\.venv\Scripts\Activate.ps1`) and you are running from `d:\gen-ai_inventory_assistant`.
- **Port 8501 already in use**: Either close the other Streamlit window or run on another port:
  ```powershell
  streamlit run src/ui/app.py --server.port 8502
  ```

---

## g) Important Warning About `load_to_supabase.py`

> **DO NOT run `scripts/load_to_supabase.py` again** during normal use—it runs `TRUNCATE ... CASCADE`, which **wipes `demand_forecasts` and `recommendations`**.

If you ever need to reload the base tables and regenerate forecasts, run:
```powershell
python scripts/generate_forecasts.py
```
afterward to repopulate `demand_forecasts`.
