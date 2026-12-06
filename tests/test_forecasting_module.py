"""Unit tests for src/forecasting/forecasting.py (no DB required)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.config import MODELS_DIR
from src.forecasting import forecasting


def _make_synthetic_inputs(n_days: int = 90) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    dates = pd.date_range("2016-01-01", periods=n_days + 30, freq="D")
    cal_df = pd.DataFrame(
        {
            "date": dates,
            "wm_yr_wk": [11601 + (i // 7) for i in range(len(dates))],
            "wday": [((i % 7) + 1) for i in range(len(dates))],
            "month": dates.month,
            "snap_ca": [i % 2 for i in range(len(dates))],
            "event_name_1": [None] * len(dates),
            "event_type_1": [None] * len(dates),
        }
    )
    items = ["ITEM_A", "ITEM_B"]
    sales_rows = []
    price_rows = []
    for item in items:
        base = 10.0 if item == "ITEM_A" else 5.0
        for i, dt in enumerate(dates[:n_days]):
            sales_rows.append(
                {
                    "item_id": item,
                    "store_id": "CA_1",
                    "date": dt,
                    "sales": base + (i % 10),
                }
            )
        for wk in cal_df["wm_yr_wk"].unique():
            price_rows.append(
                {
                    "store_id": "CA_1",
                    "item_id": item,
                    "wm_yr_wk": int(wk),
                    "sell_price": 2.50 if item == "ITEM_A" else 4.00,
                }
            )
    return pd.DataFrame(sales_rows), cal_df, pd.DataFrame(price_rows), items


def test_feature_columns_match_json() -> None:
    with open(MODELS_DIR / "feature_columns.json", encoding="utf-8") as f:
        meta = json.load(f)
    assert forecasting.get_feature_columns() == meta["feature_columns"]


def test_horizon_gt_28_raises_value_error() -> None:
    sales_df, cal_df, prices_df, items = _make_synthetic_inputs()
    too_many_dates = pd.date_range("2016-04-01", periods=29, freq="D")

    with pytest.raises(ValueError, match="HORIZON"):
        forecasting.build_feature_frame(
            sales_df=sales_df,
            calendar_df=cal_df,
            prices_df=prices_df,
            item_ids=items,
            store_id="CA_1",
            future_dates=too_many_dates,
        )

    with pytest.raises(ValueError, match="horizon"):
        forecasting.forecast(
            item_ids=items,
            model_name="lightgbm",
            sales_df=sales_df,
            calendar_df=cal_df,
            prices_df=prices_df,
            horizon=29,
            lightgbm_model=object(),
        )


def test_manual_lag_and_non_negative_predictions() -> None:
    sales_df, cal_df, prices_df, items = _make_synthetic_inputs(n_days=90)
    feat_df = forecasting.build_feature_frame(
        sales_df=sales_df,
        calendar_df=cal_df,
        prices_df=prices_df,
        item_ids=items,
        store_id="CA_1",
    )

    sub = feat_df[feat_df["item_id"] == "ITEM_A"].sort_values("date").reset_index(drop=True)
    # Row at index 60: lag_28 must equal sales at index 32; lag_56 must equal sales at index 4
    assert sub.loc[60, "lag_28"] == pytest.approx(sub.loc[32, "sales"])
    assert sub.loc[60, "lag_35"] == pytest.approx(sub.loc[25, "sales"])
    assert sub.loc[60, "lag_42"] == pytest.approx(sub.loc[18, "sales"])
    assert sub.loc[60, "lag_56"] == pytest.approx(sub.loc[4, "sales"])

    manual_roll7 = sub.loc[26:32, "sales"].mean()
    assert sub.loc[60, "roll_mean_7"] == pytest.approx(manual_roll7)

    class _NegModel:
        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.full(len(X), -5.0)

    preds = forecasting.predict_lightgbm(_NegModel(), sub.tail(10))
    assert np.all(preds >= 0.0)


def test_future_rows_have_no_leakage() -> None:
    sales_df, cal_df, prices_df, items = _make_synthetic_inputs(n_days=90)
    cutoff = pd.Timestamp("2016-03-01")
    window_dates = pd.date_range(cutoff, periods=28, freq="D")

    orig_feat = forecasting.build_feature_frame(
        sales_df=sales_df,
        calendar_df=cal_df,
        prices_df=prices_df,
        item_ids=items,
        store_id="CA_1",
    )
    masked_sales = sales_df.copy()
    masked_sales.loc[masked_sales["date"] >= cutoff, "sales"] = np.nan
    masked_feat = forecasting.build_feature_frame(
        sales_df=masked_sales,
        calendar_df=cal_df,
        prices_df=prices_df,
        item_ids=items,
        store_id="CA_1",
    )

    cols = forecasting.get_feature_columns()
    a = orig_feat[orig_feat["date"].isin(window_dates)][cols].reset_index(drop=True)
    b = masked_feat[masked_feat["date"].isin(window_dates)][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
