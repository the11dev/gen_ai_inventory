"""Forecasting inference service connecting Supabase data, exported models, and forecasting.py."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import MODELS_DIR, STORE_ID
from src.database import queries
from src.forecasting import forecasting

VALID_MODEL_ALIASES: dict[str, str] = {
    "lightgbm": "lightgbm",
    "exponential": "exponential_smoothing",
    "exponential_smoothing": "exponential_smoothing",
}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required model metadata file not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def get_model_metrics() -> dict[str, Any]:
    """Return parsed contents of artifacts/models/model_metrics.json."""
    return _read_json(MODELS_DIR / "model_metrics.json")


@lru_cache(maxsize=1)
def _get_feature_metadata() -> dict[str, Any]:
    return _read_json(MODELS_DIR / "feature_columns.json")


@lru_cache(maxsize=1)
def _get_preprocessing_config() -> dict[str, Any]:
    return _read_json(MODELS_DIR / "preprocessing_config.json")


@lru_cache(maxsize=1)
def _load_lightgbm_cached() -> Any:
    path = MODELS_DIR / "lightgbm_model.pkl"
    if not path.is_file() and not path.with_name("lightgbm_model.txt").is_file():
        raise FileNotFoundError(f"LightGBM model artifacts not found in {MODELS_DIR}")
    return forecasting.load_lightgbm(path)


@lru_cache(maxsize=1)
def _load_exponential_cached() -> dict[str, dict[str, Any]]:
    path = MODELS_DIR / "exponential_model.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Exponential Smoothing model artifact not found: {path}")
    return forecasting.load_exponential(path)


@lru_cache(maxsize=1)
def _load_future_calendar() -> pd.DataFrame:
    path = MODELS_DIR / "calendar_future.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Future calendar file not found: {path}")
    df = pd.read_parquet(path)
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    return df


def _trim_to_first_priced_date(
    sales_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    prices_df: pd.DataFrame,
) -> pd.DataFrame:
    """Match training series-start rule: trim each item to its first date with a sell_price."""
    cal_wk = calendar_df[["date", "wm_yr_wk"]].copy()
    merged = sales_df.merge(cal_wk, on="date", how="left").merge(
        prices_df, on=["store_id", "item_id", "wm_yr_wk"], how="left"
    )
    first_priced = merged.dropna(subset=["sell_price"]).groupby("item_id")["date"].min()
    work = sales_df.copy()
    work["_first_priced"] = work["item_id"].map(first_priced)
    trimmed = work[work["date"] >= work["_first_priced"]].drop(columns=["_first_priced"])
    return trimmed.reset_index(drop=True)


def _resolve_model_name(model_name: str | None) -> str:
    if model_name is None:
        raw = str(get_model_metrics()["best_model"]).strip().lower()
    else:
        raw = str(model_name).strip().lower()
    if raw not in VALID_MODEL_ALIASES:
        raise ValueError(
            f"Unsupported model_name '{model_name}'. Choose from: {sorted(VALID_MODEL_ALIASES)}."
        )
    return VALID_MODEL_ALIASES[raw]


def _get_model_version() -> str:
    pre = _get_preprocessing_config()
    metrics = get_model_metrics()
    as_of = str(pre.get("as_of_date", "unknown"))
    trained = str(metrics.get("training_date_utc", "unknown"))[:19]
    return f"{as_of}_{trained}"


def generate_forecasts(
    item_ids: Sequence[str] | None = None,
    model_name: str | None = None,
    horizon: int = 28,
    save: bool = True,
) -> pd.DataFrame:
    """Generate demand forecasts from Supabase history and optionally save to demand_forecasts."""
    if not isinstance(horizon, int) or horizon < 1 or horizon > forecasting.HORIZON:
        raise ValueError(
            f"horizon must be an integer between 1 and {forecasting.HORIZON}, got {horizon}."
        )

    canonical_model = _resolve_model_name(model_name)
    fixed_item_ids: list[str] = list(_get_feature_metadata()["item_id_categories"])

    if item_ids is not None:
        if isinstance(item_ids, str):
            requested_items = [item_ids]
        else:
            requested_items = [str(i).strip() for i in item_ids]
        if not requested_items:
            raise ValueError("item_ids must not be empty.")
        unknown = sorted(set(requested_items) - set(fixed_item_ids))
        if unknown:
            raise ValueError(f"Unknown item_id(s) not in trained model categories: {unknown}")
    else:
        requested_items = fixed_item_ids

    # Fetch history from Supabase via controlled queries
    sales_hist = queries.get_sales_history(item_ids=requested_items, store_id=STORE_ID)
    prices_hist = queries.get_prices(item_ids=requested_items, store_id=STORE_ID)
    cal_hist = queries.get_calendar()
    cal_future = _load_future_calendar()
    cal_all = pd.concat([cal_hist, cal_future], ignore_index=True)

    sales_trimmed = _trim_to_first_priced_date(sales_hist, cal_hist, prices_hist)

    if canonical_model == "lightgbm":
        lgb_model = _load_lightgbm_cached()
        # Pass fixed 50-item category list so LightGBM Categorical dtypes match training
        forecast_df = forecasting.forecast(
            item_ids=fixed_item_ids,
            model_name="lightgbm",
            sales_df=sales_trimmed,
            calendar_df=cal_all,
            prices_df=prices_hist,
            horizon=horizon,
            lightgbm_model=lgb_model,
        )
        forecast_df = forecast_df[forecast_df["item_id"].isin(requested_items)].reset_index(drop=True)
    else:
        es_config = _load_exponential_cached()
        forecast_df = forecasting.forecast(
            item_ids=requested_items,
            model_name="exponential_smoothing",
            sales_df=sales_trimmed,
            calendar_df=cal_all,
            prices_df=prices_hist,
            horizon=horizon,
            exponential_config=es_config,
        )

    forecast_df["model_version"] = _get_model_version()

    if save:
        queries.save_forecasts(forecast_df)

    return forecast_df


def get_forecast_summary(
    item_id: str,
    days: int = 28,
    model_name: str | None = None,
) -> float:
    """Return total predicted demand for item_id over the next `days` from stored forecasts."""
    if not isinstance(days, int) or days < 1 or days > forecasting.HORIZON:
        raise ValueError(
            f"days must be an integer between 1 and {forecasting.HORIZON}, got {days}."
        )
    canonical_model = _resolve_model_name(model_name)
    df = queries.get_latest_forecasts(
        item_id=item_id,
        store_id=STORE_ID,
        model_name=canonical_model,
    )
    if df.empty:
        raise ValueError(
            f"No stored forecast found for item_id='{item_id}', model_name='{canonical_model}'. "
            "Run generate_forecasts() first."
        )
    df = df.sort_values("forecast_date").head(days)
    return float(df["predicted_demand"].sum())
