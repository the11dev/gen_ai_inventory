"""Pure deterministic inventory calculations (no DB, no LLM)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.config import HIGH_STOCKOUT_RATIO, OVERSTOCK_COVER_DAYS


def inventory_position(
    current_stock: int,
    reserved_stock: int,
    incoming_stock: int,
) -> int:
    """Compute net inventory position: current - reserved + incoming."""
    return int(current_stock) - int(reserved_stock) + int(incoming_stock)


def demand_over_days(
    daily_forecast: Sequence[float],
    start_offset: int,
    days: int,
) -> tuple[float, bool]:
    """Sum daily forecast over [start_offset, start_offset + days).

    If the window extends beyond len(daily_forecast), extend remaining days
    with the mean daily forecast and return extended=True.
    """
    if start_offset < 0 or days < 0:
        raise ValueError("start_offset and days must be non-negative.")
    if days == 0:
        return 0.0, False
    fc = [max(0.0, float(x)) for x in daily_forecast]
    if not fc:
        return 0.0, False

    end = start_offset + days
    in_window = fc[start_offset:end]
    total = float(sum(in_window))
    missing_days = end - max(start_offset, len(fc))
    extended = missing_days > 0
    if extended:
        avg_daily = float(sum(fc) / len(fc))
        total += missing_days * avg_daily
    return total, extended


def days_of_cover(position: float, daily_forecast: Sequence[float]) -> float:
    """Compute days of cover = position / average daily forecast (guarded against zero)."""
    fc = [max(0.0, float(x)) for x in daily_forecast]
    avg_daily = (sum(fc) / len(fc)) if fc else 0.0
    if avg_daily <= 0.0:
        return 0.0 if position <= 0 else 999.0
    return round(max(0.0, float(position)) / avg_daily, 2)


def calculate_reorder(
    position: int,
    lead_time_days: int,
    daily_forecast: Sequence[float],
    safety_stock: int,
    moq: int,
    demand_multiplier: float = 1.0,
    extra_delay_days: int = 0,
) -> dict[str, object]:
    """Calculate deterministic reorder quantity and intermediate steps."""
    if lead_time_days < 1:
        raise ValueError("lead_time_days must be >= 1.")
    if moq < 1:
        raise ValueError("moq must be >= 1.")
    if demand_multiplier < 0:
        raise ValueError("demand_multiplier must be >= 0.")

    effective_lead_time = max(1, int(lead_time_days) + int(extra_delay_days))
    base_lt_demand, extended = demand_over_days(daily_forecast, 0, effective_lead_time)
    lead_time_demand = round(base_lt_demand * float(demand_multiplier), 2)
    target = round(lead_time_demand + float(safety_stock), 2)
    shortfall = round(max(0.0, target - float(position)), 2)
    order_qty = int(math.ceil(shortfall / moq) * moq) if shortfall > 0 else 0

    steps = [
        f"effective_lead_time = {lead_time_days} + {extra_delay_days} = {effective_lead_time} days",
        f"lead_time_demand = {base_lt_demand:.2f} * {demand_multiplier:.2f} = {lead_time_demand:.2f} units"
        + (" (extended beyond 28d forecast using avg daily)" if extended else ""),
        f"target_stock = {lead_time_demand:.2f} + {safety_stock} (safety_stock) = {target:.2f} units",
        f"shortfall = max(0, {target:.2f} - {position}) = {shortfall:.2f} units",
        f"order_qty = ceil({shortfall:.2f} / {moq}) * {moq} = {order_qty} units",
    ]

    return {
        "inputs": {
            "position": int(position),
            "lead_time_days": int(lead_time_days),
            "safety_stock": int(safety_stock),
            "moq": int(moq),
            "demand_multiplier": float(demand_multiplier),
            "extra_delay_days": int(extra_delay_days),
        },
        "effective_lead_time_days": effective_lead_time,
        "extended_beyond_forecast": extended,
        "lead_time_demand": lead_time_demand,
        "target_stock": target,
        "shortfall": shortfall,
        "recommended_order_qty": order_qty,
        "calculation_steps": steps,
    }


def classify_risk(
    position: int,
    lead_time_days: int,
    daily_forecast: Sequence[float],
    safety_stock: int,
    overstock_cover_days: float = OVERSTOCK_COVER_DAYS,
    high_stockout_ratio: float = HIGH_STOCKOUT_RATIO,
) -> dict[str, object]:
    """Classify item inventory risk into stockout_risk, overstock_risk, or normal."""
    lt_demand, _ = demand_over_days(daily_forecast, 0, max(1, int(lead_time_days)))
    lt_demand = round(lt_demand, 2)
    doc = days_of_cover(position, daily_forecast)

    if position < lt_demand:
        risk_type = "stockout_risk"
        severity = "high" if position < high_stockout_ratio * lt_demand else "medium"
        reason = f"position ({position}) < lead_time_demand ({lt_demand:.2f})"
    elif doc > overstock_cover_days:
        risk_type = "overstock_risk"
        severity = "high" if doc > 2.0 * overstock_cover_days else "medium"
        reason = f"days_of_cover ({doc:.1f}d) > threshold ({overstock_cover_days:.1f}d)"
    else:
        risk_type = "normal"
        severity = "low"
        reason = f"position ({position}) >= lead_time_demand ({lt_demand:.2f}) and cover ({doc:.1f}d) <= {overstock_cover_days:.1f}d"

    return {
        "inputs": {
            "position": int(position),
            "lead_time_days": int(lead_time_days),
            "safety_stock": int(safety_stock),
            "overstock_cover_days": float(overstock_cover_days),
        },
        "risk_type": risk_type,
        "severity": severity,
        "lead_time_demand": lt_demand,
        "days_of_cover": doc,
        "calculation_steps": [
            f"lead_time_demand ({lead_time_days}d) = {lt_demand:.2f}",
            f"days_of_cover = {doc:.2f} days",
            f"classification = {risk_type} ({severity}): {reason}",
        ],
    }


def run_what_if(
    position: int,
    lead_time_days: int,
    daily_forecast: Sequence[float],
    safety_stock: int,
    moq: int,
    demand_change_pct: float = 0.0,
    delay_days: int = 0,
) -> dict[str, object]:
    """Compare baseline reorder calculation against a hypothetical demand/delay scenario."""
    baseline = calculate_reorder(
        position=position,
        lead_time_days=lead_time_days,
        daily_forecast=daily_forecast,
        safety_stock=safety_stock,
        moq=moq,
    )
    multiplier = max(0.0, 1.0 + float(demand_change_pct) / 100.0)
    scenario = calculate_reorder(
        position=position,
        lead_time_days=lead_time_days,
        daily_forecast=daily_forecast,
        safety_stock=safety_stock,
        moq=moq,
        demand_multiplier=multiplier,
        extra_delay_days=int(delay_days),
    )

    delta_demand = round(float(scenario["lead_time_demand"]) - float(baseline["lead_time_demand"]), 2)
    delta_shortfall = round(float(scenario["shortfall"]) - float(baseline["shortfall"]), 2)
    delta_order = int(scenario["recommended_order_qty"]) - int(baseline["recommended_order_qty"])

    return {
        "scenario_label": "hypothetical, not a guaranteed prediction",
        "inputs": {
            "demand_change_pct": float(demand_change_pct),
            "delay_days": int(delay_days),
        },
        "baseline": baseline,
        "scenario": scenario,
        "delta_lead_time_demand": delta_demand,
        "delta_shortfall": delta_shortfall,
        "delta_order_qty": delta_order,
        "calculation_steps": [
            f"baseline_order_qty = {baseline['recommended_order_qty']} (lead_time_demand={baseline['lead_time_demand']})",
            f"scenario_order_qty = {scenario['recommended_order_qty']} (demand_change={demand_change_pct:+.1f}%, delay=+{delay_days}d)",
            f"delta_order_qty = {delta_order:+d}, delta_shortfall = {delta_shortfall:+.2f}",
        ],
    }


def overstock_recovery(
    position: int,
    daily_forecast: Sequence[float],
    unit_cost: float,
    sell_price: float,
    discounts: Sequence[float] = (5, 10, 15),
    assumed_elasticity: float = 1.5,
    horizon_days: int = 28,
) -> dict[str, object]:
    """Simulate discount recovery scenarios for excess inventory."""
    forecast_total, _ = demand_over_days(daily_forecast, 0, horizon_days)
    forecast_total = round(forecast_total, 2)
    excess_units = round(max(0.0, float(position) - forecast_total), 2)
    pause_replenishment = excess_units > 0.0

    base_units = round(min(float(position), forecast_total), 2)
    base_rev = round(base_units * float(sell_price), 2)
    base_margin = round(base_rev - base_units * float(unit_cost), 2)
    base_rem = round(max(0.0, float(position) - base_units), 2)

    baseline = {
        "discount_pct": 0.0,
        "assumed_uplift_pct": 0.0,
        "discounted_price": round(float(sell_price), 2),
        "units_sold": base_units,
        "revenue": base_rev,
        "margin": base_margin,
        "remaining_units": base_rem,
    }

    scenarios: list[dict[str, object]] = []
    for d in discounts:
        d_val = float(d)
        uplift = float(assumed_elasticity) * (d_val / 100.0)
        units_sold = round(min(float(position), forecast_total * (1.0 + uplift)), 2)
        disc_price = round(float(sell_price) * (1.0 - d_val / 100.0), 2)
        rev = round(units_sold * disc_price, 2)
        margin = round(rev - units_sold * float(unit_cost), 2)
        rem = round(max(0.0, float(position) - units_sold), 2)
        scenarios.append(
            {
                "discount_pct": d_val,
                "assumed_uplift_pct": round(uplift * 100.0, 2),
                "discounted_price": disc_price,
                "units_sold": units_sold,
                "revenue": rev,
                "margin": margin,
                "remaining_units": rem,
                "delta_units_vs_baseline": round(units_sold - base_units, 2),
                "delta_margin_vs_baseline": round(margin - base_margin, 2),
            }
        )

    return {
        "inputs": {
            "position": int(position),
            "unit_cost": round(float(unit_cost), 2),
            "sell_price": round(float(sell_price), 2),
            "assumed_elasticity": float(assumed_elasticity),
            "horizon_days": int(horizon_days),
        },
        "forecast_total": forecast_total,
        "excess_units": excess_units,
        "pause_replenishment": pause_replenishment,
        "baseline_0pct": baseline,
        "discount_scenarios": scenarios,
        "assumptions": [
            f"Demand uplift is an ASSUMPTION (price elasticity = {assumed_elasticity}), not a proven causal effect.",
            "Unit costs and stock levels are synthetic (is_synthetic=True), not real Walmart data.",
        ],
        "calculation_steps": [
            f"forecast_total ({horizon_days}d) = {forecast_total:.2f}, position = {position}, excess_units = {excess_units:.2f}",
            f"baseline (0% discount): units_sold={base_units:.2f}, margin={base_margin:.2f}, remaining={base_rem:.2f}",
            f"evaluated {len(scenarios)} discount scenarios: {[s['discount_pct'] for s in scenarios]}%",
        ],
    }
