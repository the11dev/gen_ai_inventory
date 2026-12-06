"""Verify forecasting parity, stored Supabase forecasts, and sanity ratios."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, STORE_ID
from src.database import queries
from src.database.connection import test_connection
from src.forecasting.service import generate_forecasts, get_model_metrics


def main() -> None:
    if not test_connection():
        sys.exit(1)

    failures: list[str] = []

    def record(name: str, passed: bool, detail: str) -> None:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")
        if not passed:
            failures.append(f"{name}: {detail}")

    ref_path = MODELS_DIR / "reference_forecast.parquet"
    ref_df = pd.read_parquet(ref_path)
    ref_df["forecast_date"] = pd.to_datetime(ref_df["forecast_date"])

    print("=== 1. LOCAL VS COLAB PARITY CHECK ===")
    tolerances = {
        "lightgbm": 1e-6,
        "exponential_smoothing": 1e-4,
    }
    for model_name, tol in tolerances.items():
        local_df = generate_forecasts(item_ids=None, model_name=model_name, horizon=28, save=False)
        ref_sub = (
            ref_df[ref_df["model_name"] == model_name]
            .sort_values(["item_id", "forecast_date"])
            .reset_index(drop=True)
        )
        local_sub = local_df.sort_values(["item_id", "forecast_date"]).reset_index(drop=True)
        merged = local_sub.merge(
            ref_sub,
            on=["item_id", "store_id", "forecast_date", "model_name"],
            suffixes=("_local", "_ref"),
        )
        max_diff = float(np.max(np.abs(merged["predicted_demand_local"] - merged["predicted_demand_ref"])))
        record(
            f"Parity ({model_name})",
            len(merged) == len(ref_sub) and max_diff <= tol,
            f"matched={len(merged)}/{len(ref_sub)}, max_abs_diff={max_diff:.2e} (tol={tol:.0e})",
        )

    print("\n=== 2. SUPABASE DEMAND_FORECASTS COMPLETENESS ===")
    stored_df = queries.get_latest_forecasts(store_id=STORE_ID)
    record("Total stored rows", len(stored_df) == 2800, f"actual={len(stored_df):,}, expected=2,800")

    n_items = stored_df["item_id"].nunique()
    n_models = stored_df["model_name"].nunique()
    has_nan = bool(stored_df["predicted_demand"].isna().any())
    has_neg = bool((stored_df["predicted_demand"] < 0).any())
    min_dt = str(stored_df["forecast_date"].min().date())
    max_dt = str(stored_df["forecast_date"].max().date())

    record("Items x Models", n_items == 50 and n_models == 2, f"items={n_items}, models={n_models}")
    record("No NaN or negative predictions", not has_nan and not has_neg, f"nan={has_nan}, neg={has_neg}")
    record(
        "Forecast date range",
        min_dt == "2016-04-25" and max_dt == "2016-05-22",
        f"{min_dt} to {max_dt}",
    )

    print("\n=== 3. MODEL COMPARISON (FROM model_metrics.json) ===")
    metrics = get_model_metrics()
    default_model = metrics["best_model"]
    rows = [
        {"model": "seasonal_naive", "split": "VAL", **metrics["baseline_metrics"]["val"]},
        {"model": "seasonal_naive", "split": "TEST", **metrics["baseline_metrics"]["test"]},
        {"model": "exponential_smoothing", "split": "VAL", **metrics["exponential_smoothing"]["val"]},
        {"model": "exponential_smoothing", "split": "TEST", **metrics["exponential_smoothing"]["test"]},
        {"model": "lightgbm", "split": "VAL", **metrics["lightgbm"]["val"]},
        {"model": "lightgbm", "split": "TEST", **metrics["lightgbm"]["test"]},
    ]
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Default model (best TEST WAPE): {default_model}")

    print("\n=== 4. SANITY CHECK: NEXT 28D FORECAST VS LAST 4W ACTUALS (5 ITEMS) ===")
    sales_hist = queries.get_sales_history(store_id=STORE_ID)
    last_28_start = sales_hist["date"].max() - pd.Timedelta(days=27)
    recent_28 = (
        sales_hist[sales_hist["date"] >= last_28_start]
        .groupby("item_id")["sales"]
        .agg(last_4w_avg_daily="mean")
    )
    recent_28["last_4w_scaled_28d"] = recent_28["last_4w_avg_daily"] * 28.0

    default_fc = (
        stored_df[stored_df["model_name"] == default_model]
        .groupby("item_id")["predicted_demand"]
        .sum()
        .rename("forecast_28d")
    )
    sanity = recent_28.join(default_fc).head(5).copy()
    sanity["ratio_fc_to_actual"] = sanity["forecast_28d"] / sanity["last_4w_scaled_28d"]
    print(sanity[["last_4w_scaled_28d", "forecast_28d", "ratio_fc_to_actual"]].round(2).to_string())

    print("\n" + ("ALL CHECKS PASSED." if not failures else f"FAILED ({len(failures)} checks): {failures}"))
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
