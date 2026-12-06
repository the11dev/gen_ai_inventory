"""Reusable feature engineering and forecasting inference module.

Contains NO training code and NO database access.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt, SimpleExpSmoothing

HORIZON: int = 28
LAGS: list[int] = [28, 35, 42, 56]
ROLL_WINDOWS: list[int] = [7, 14, 28, 56]
ROLL_STD_WINDOW: int = 28

EVENT_TYPE_MAP: dict[str, int] = {
    "None": 0,
    "Cultural": 1,
    "National": 2,
    "Religious": 3,
    "Sporting": 4,
}

FEATURE_COLUMNS: list[str] = [
    "lag_28",
    "lag_35",
    "lag_42",
    "lag_56",
    "roll_mean_7",
    "roll_mean_14",
    "roll_mean_28",
    "roll_mean_56",
    "roll_std_28",
    "wday",
    "month",
    "day_of_month",
    "is_weekend",
    "week_of_year",
    "has_event",
    "event_type_1",
    "snap_ca",
    "sell_price",
    "price_ratio_prev_week",
    "item_id",
]


def get_feature_columns() -> list[str]:
    """Return an ordered copy of FEATURE_COLUMNS."""
    return list(FEATURE_COLUMNS)


def build_feature_frame(
    sales_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    item_ids: list[str],
    store_id: str,
    future_dates: list[Any] | pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Build leak-free feature frame for historical and optional future dates.

    Price rule:
        For any (store_id, item_id, date), use the sell_price matching the
        calendar wm_yr_wk in prices_df if available; otherwise carry forward
        (ffill) the last known sell_price for that item.

    Lag & rolling rule:
        All lags (>= 28 days) and rolling statistics (computed on sales
        shifted by 28 days) only access sales at least 28 days prior, so
        future horizons up to HORIZON (28) never require unknown future sales.
    """
    fixed_items = list(item_ids)
    hist = sales_df[["item_id", "store_id", "date", "sales"]].copy()
    hist = hist[(hist["store_id"] == store_id) & (hist["item_id"].isin(fixed_items))].copy()
    hist["date"] = pd.to_datetime(hist["date"])
    hist["sales"] = hist["sales"].astype("float64")

    if future_dates is not None:
        future_dt = pd.to_datetime(sorted(pd.unique(pd.Series(future_dates))))
        if len(future_dt) == 0:
            raise ValueError("future_dates was provided but is empty.")
        if len(future_dt) > HORIZON:
            raise ValueError(
                f"Requested horizon {len(future_dt)} exceeds maximum HORIZON={HORIZON}."
            )
        future_rows = pd.MultiIndex.from_product(
            [fixed_items, [store_id], future_dt],
            names=["item_id", "store_id", "date"],
        ).to_frame(index=False)
        future_rows["sales"] = np.nan
        df = pd.concat([hist, future_rows], ignore_index=True)
    else:
        df = hist

    df["item_id"] = pd.Categorical(df["item_id"], categories=fixed_items)
    df = df.sort_values(["item_id", "date"], kind="mergesort").reset_index(drop=True)

    # Normalize calendar columns to lowercase
    cal = calendar_df.copy()
    cal.columns = [c.lower() for c in cal.columns]
    cal["date"] = pd.to_datetime(cal["date"])
    cal_cols = ["date", "wm_yr_wk", "wday", "month", "snap_ca", "event_name_1", "event_type_1"]
    df = df.merge(cal[cal_cols], on="date", how="left", validate="many_to_one")

    # Normalize prices and merge on (store_id, item_id, wm_yr_wk)
    prices = prices_df.copy()
    prices.columns = [c.lower() for c in prices.columns]
    prices = prices[(prices["store_id"] == store_id) & (prices["item_id"].isin(fixed_items))]
    prices = prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]].drop_duplicates(
        subset=["store_id", "item_id", "wm_yr_wk"]
    )
    prices["item_id"] = pd.Categorical(prices["item_id"], categories=fixed_items)

    df = df.merge(
        prices,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
        validate="many_to_one",
    )

    # Carry forward last known sell_price per item (never backfill before first sale)
    df = df.sort_values(["item_id", "date"], kind="mergesort").reset_index(drop=True)
    df["sell_price"] = df.groupby("item_id", observed=False)["sell_price"].ffill().astype("float64")
    prev_week_price = df.groupby("item_id", observed=False)["sell_price"].shift(7)
    df["price_ratio_prev_week"] = np.where(
        prev_week_price.notna() & (prev_week_price > 0),
        df["sell_price"] / prev_week_price,
        np.nan,
    )

    # Lag and rolling features (all shifted by >= 28 days)
    grouped_sales = df.groupby("item_id", observed=False)["sales"]
    for lag in LAGS:
        df[f"lag_{lag}"] = grouped_sales.shift(lag)

    df["_shifted_28"] = grouped_sales.shift(28)
    grouped_shifted = df.groupby("item_id", observed=False)["_shifted_28"]
    for window in ROLL_WINDOWS:
        df[f"roll_mean_{window}"] = grouped_shifted.transform(
            lambda s, w=window: s.rolling(w, min_periods=1).mean()
        )
    df["roll_std_28"] = grouped_shifted.transform(
        lambda s: s.rolling(ROLL_STD_WINDOW, min_periods=2).std()
    )
    df = df.drop(columns=["_shifted_28"])

    # Calendar & event features
    df["day_of_month"] = df["date"].dt.day.astype("int8")
    df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype("int8")
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype("int16")
    df["has_event"] = df["event_name_1"].notna().astype("int8")
    df["event_type_1"] = (
        df["event_type_1"].fillna("None").map(EVENT_TYPE_MAP).fillna(0).astype("int8")
    )
    df["wday"] = df["wday"].astype("int8")
    df["month"] = df["month"].astype("int8")
    df["snap_ca"] = df["snap_ca"].astype("int8")

    return df


def load_lightgbm(path: str | Path) -> Any:
    """Load pickled LightGBM model, falling back to native lightgbm_model.txt Booster."""
    model_path = Path(path)
    try:
        return joblib.load(model_path)
    except Exception:
        txt_path = model_path.with_name("lightgbm_model.txt")
        if not txt_path.is_file():
            raise
        return lgb.Booster(model_file=str(txt_path))


def load_exponential(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load pickled per-item Exponential Smoothing configuration dictionary."""
    return joblib.load(Path(path))


def predict_lightgbm(model: Any, feature_frame_future: pd.DataFrame) -> np.ndarray:
    """Predict non-negative demand using a loaded LightGBM model or Booster."""
    X = feature_frame_future[FEATURE_COLUMNS]
    preds = model.predict(X)
    return np.clip(np.asarray(preds, dtype=np.float64), 0.0, None)


def _fit_and_forecast_es_single(
    series: np.ndarray,
    cfg: dict[str, Any],
    horizon: int,
) -> np.ndarray:
    """Fit a single statsmodels exponential smoothing config and forecast horizon days."""
    model_type = cfg["model_type"]
    if model_type == "SES":
        fitted = SimpleExpSmoothing(series, initialization_method="estimated").fit()
    elif model_type == "Holt":
        fitted = Holt(
            series,
            damped_trend=bool(cfg.get("damped_trend", True)),
            initialization_method="estimated",
        ).fit()
    elif model_type == "HW":
        fitted = ExponentialSmoothing(
            series,
            trend=cfg.get("trend", None),
            damped_trend=bool(cfg.get("damped_trend", False)),
            seasonal=cfg.get("seasonal", "add"),
            seasonal_periods=int(cfg.get("seasonal_periods", 7)),
            initialization_method="estimated",
        ).fit()
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    return np.clip(np.asarray(fitted.forecast(horizon), dtype=np.float64), 0.0, None)


def predict_exponential(
    config_per_item: dict[str, dict[str, Any]],
    sales_history_df: pd.DataFrame,
    horizon: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Refit saved per-item ES configs on history and forecast horizon days."""
    if horizon < 1 or horizon > HORIZON:
        raise ValueError(f"horizon must be between 1 and {HORIZON}, got {horizon}")

    hist = sales_history_df.copy()
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist.sort_values(["item_id", "date"])

    fallback_items: list[str] = []
    records: list[dict[str, Any]] = []

    for item_id, cfg in config_per_item.items():
        item_hist = hist[hist["item_id"] == item_id]
        series = item_hist["sales"].to_numpy(dtype=np.float64)
        store_id = str(item_hist["store_id"].iloc[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                preds = _fit_and_forecast_es_single(series, cfg, horizon)
            except Exception:
                fallback_items.append(item_id)
                try:
                    preds = _fit_and_forecast_es_single(series, {"model_type": "SES"}, horizon)
                except Exception:
                    mean_val = float(np.mean(series[-28:])) if len(series) > 0 else 0.0
                    preds = np.full(horizon, max(0.0, mean_val), dtype=np.float64)

        for step_idx, val in enumerate(preds):
            records.append(
                {
                    "item_id": item_id,
                    "store_id": store_id,
                    "step": step_idx,
                    "predicted_demand": float(val),
                }
            )

    return pd.DataFrame(records), fallback_items


def forecast(
    item_ids: list[str],
    model_name: str,
    sales_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    horizon: int,
    lightgbm_model: Any = None,
    exponential_config: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Generate horizon-day demand forecasts for item_ids using the requested model."""
    if horizon < 1 or horizon > HORIZON:
        raise ValueError(f"horizon must be between 1 and {HORIZON}, got {horizon}")

    hist = sales_df[sales_df["item_id"].isin(item_ids)].copy()
    hist["date"] = pd.to_datetime(hist["date"])
    store_id = str(hist["store_id"].iloc[0])
    last_hist_date = hist["date"].max()

    cal = calendar_df.copy()
    cal.columns = [c.lower() for c in cal.columns]
    cal["date"] = pd.to_datetime(cal["date"])
    future_dates = sorted(cal[cal["date"] > last_hist_date]["date"].unique())[:horizon]
    if len(future_dates) < horizon:
        raise ValueError(
            f"calendar_df only has {len(future_dates)} future dates after {last_hist_date.date()}, need {horizon}."
        )

    if model_name == "lightgbm":
        if lightgbm_model is None:
            raise ValueError("lightgbm_model must be provided when model_name='lightgbm'.")
        full_df = build_feature_frame(
            sales_df=hist,
            calendar_df=cal,
            prices_df=prices_df,
            item_ids=item_ids,
            store_id=store_id,
            future_dates=future_dates,
        )
        future_df = full_df[full_df["date"].isin(future_dates)].copy()
        future_df["predicted_demand"] = predict_lightgbm(lightgbm_model, future_df)
        future_df["model_name"] = "lightgbm"
        out = future_df[["item_id", "store_id", "date", "model_name", "predicted_demand"]].rename(
            columns={"date": "forecast_date"}
        )
        out["item_id"] = out["item_id"].astype(str)
        return out.sort_values(["item_id", "forecast_date"]).reset_index(drop=True)

    if model_name == "exponential_smoothing":
        if exponential_config is None:
            raise ValueError("exponential_config must be provided when model_name='exponential_smoothing'.")
        subset_cfg = {k: exponential_config[k] for k in item_ids}
        preds_df, _ = predict_exponential(subset_cfg, hist, horizon)
        date_map = dict(enumerate(future_dates))
        preds_df["forecast_date"] = preds_df["step"].map(date_map)
        preds_df["model_name"] = "exponential_smoothing"
        out = preds_df[["item_id", "store_id", "forecast_date", "model_name", "predicted_demand"]]
        return out.sort_values(["item_id", "forecast_date"]).reset_index(drop=True)

    raise ValueError(f"Unsupported model_name '{model_name}'. Expected 'lightgbm' or 'exponential_smoothing'.")
