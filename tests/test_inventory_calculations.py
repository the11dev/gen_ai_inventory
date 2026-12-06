"""Minimal unit tests for src/inventory/calculations.py."""

from __future__ import annotations

from src.inventory import calculations


def test_reorder_spec_example_and_moq_rounding() -> None:
    fc = [13.0] * 28  # 10 days = 130.0
    res = calculations.calculate_reorder(
        position=100,
        lead_time_days=10,
        daily_forecast=fc,
        safety_stock=20,
        moq=1,
    )
    assert res["lead_time_demand"] == 130.0
    assert res["shortfall"] == 50.0
    assert res["recommended_order_qty"] == 50

    res_moq = calculations.calculate_reorder(
        position=100,
        lead_time_days=10,
        daily_forecast=fc,
        safety_stock=20,
        moq=12,
    )
    assert res_moq["recommended_order_qty"] == 60


def test_what_if_demand_and_delay_raise_order() -> None:
    fc = [10.0] * 28
    sim_demand = calculations.run_what_if(
        position=50, lead_time_days=5, daily_forecast=fc, safety_stock=10, moq=6,
        demand_change_pct=20.0, delay_days=0,
    )
    assert sim_demand["delta_order_qty"] > 0

    sim_delay = calculations.run_what_if(
        position=50, lead_time_days=5, daily_forecast=fc, safety_stock=10, moq=6,
        demand_change_pct=0.0, delay_days=3,
    )
    assert sim_delay["delta_order_qty"] > 0


def test_classify_risk_all_three_cases() -> None:
    fc = [10.0] * 28
    low = calculations.classify_risk(position=20, lead_time_days=5, daily_forecast=fc, safety_stock=10)
    assert low["risk_type"] == "stockout_risk"
    assert low["severity"] == "high"

    high = calculations.classify_risk(position=600, lead_time_days=5, daily_forecast=fc, safety_stock=10)
    assert high["risk_type"] == "overstock_risk"

    normal = calculations.classify_risk(position=150, lead_time_days=5, daily_forecast=fc, safety_stock=10)
    assert normal["risk_type"] == "normal"


def test_overstock_recovery_assumptions_and_position_limit() -> None:
    fc = [5.0] * 28  # 140 total
    res = calculations.overstock_recovery(
        position=160,
        daily_forecast=fc,
        unit_cost=1.0,
        sell_price=2.0,
        discounts=(5, 10, 15),
        assumed_elasticity=1.5,
    )
    assert len(res["assumptions"]) >= 2
    assert res["pause_replenishment"] is True
    for s in res["discount_scenarios"]:
        assert s["units_sold"] <= 160
