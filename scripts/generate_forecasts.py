"""Generate 28-day forecasts for all 50 items for both models and save to Supabase."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.connection import test_connection
from src.forecasting.service import generate_forecasts


def main() -> None:
    if not test_connection():
        sys.exit(1)

    for model_name in ["lightgbm", "exponential_smoothing"]:
        df = generate_forecasts(item_ids=None, model_name=model_name, horizon=28, save=True)
        min_dt = df["forecast_date"].min().date()
        max_dt = df["forecast_date"].max().date()
        total_sum = df["predicted_demand"].sum()

        print(f"=== {model_name} ===")
        print(f"  Rows saved        : {len(df):,}")
        print(f"  Forecast dates    : {min_dt} to {max_dt}")
        print(f"  Total forecast sum: {total_sum:,.2f}")
        print("  Sample rows (first 5):")
        print(df.head(5).to_string(index=False))
        print()


if __name__ == "__main__":
    main()
