"""Integration tests for src/forecasting/service.py (skipped if DATABASE_URL unset)."""

from __future__ import annotations

import os

import pytest

import src.config  # noqa: F401 - loads .env if present
from src.forecasting import service

pytestmark = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="DATABASE_URL not set",
)


def test_get_model_metrics() -> None:
    metrics = service.get_model_metrics()
    assert metrics["best_model"] in {"lightgbm", "exponential_smoothing"}
    assert "lightgbm" in metrics and "exponential_smoothing" in metrics


def test_generate_forecasts_single_item_and_validation() -> None:
    df = service.generate_forecasts(
        item_ids=["FOODS_1_018"],
        model_name="lightgbm",
        horizon=7,
        save=False,
    )
    assert len(df) == 7
    assert (df["predicted_demand"] >= 0.0).all()

    with pytest.raises(ValueError, match="horizon"):
        service.generate_forecasts(item_ids=["FOODS_1_018"], horizon=29, save=False)


def test_get_forecast_summary() -> None:
    total = service.get_forecast_summary("FOODS_1_018", days=7)
    assert isinstance(total, float)
    assert total >= 0.0
