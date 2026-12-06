"""Agent-callable inventory decision tools wrapping queries, forecasting, and calculations."""

from __future__ import annotations

from typing import Any

from src.config import STORE_ID
from src.database import queries
from src.forecasting import service as forecast_service
from src.inventory import calculations


def _get_daily_forecast_list(item_id: str, days: int = 28) -> list[float]:
    """Fetch stored latest forecast for item_id (default model), generating if absent."""
    default_model = str(forecast_service.get_model_metrics()["best_model"])
    df = queries.get_latest_forecasts(item_id=item_id, store_id=STORE_ID, model_name=default_model)
    if df.empty:
        df = forecast_service.generate_forecasts(item_ids=[item_id], model_name=default_model, horizon=28, save=True)
    df = df.sort_values("forecast_date").head(days)
    return [float(x) for x in df["predicted_demand"].tolist()]


def _get_latest_sell_price(item_id: str) -> float:
    prices = queries.get_prices(item_ids=[item_id], store_id=STORE_ID)
    if prices.empty:
        raise ValueError(f"No sell_price found for {item_id}")
    return float(prices.sort_values("wm_yr_wk")["sell_price"].iloc[-1])


def _safe_save_rec(item_id: str, rec_type: str, details: dict[str, Any], explanation: str) -> None:
    try:
        queries.save_recommendation(item_id, STORE_ID, rec_type, details, explanation)
    except Exception:
        pass


def get_demand_forecast(item_id: str, days: int = 28) -> dict[str, Any]:
    """Return stored demand forecast summary and daily series for an item."""
    try:
        days = int(days)
        if days < 1 or days > 28:
            return {"error": f"days must be between 1 and 28, got {days}."}
        default_model = str(forecast_service.get_model_metrics()["best_model"])
        df = queries.get_latest_forecasts(item_id=item_id, store_id=STORE_ID, model_name=default_model)
        if df.empty:
            df = forecast_service.generate_forecasts(item_ids=[item_id], model_name=default_model, horizon=28, save=True)
        df = df.sort_values("forecast_date").head(days)
        daily = [round(float(x), 2) for x in df["predicted_demand"].tolist()]
        return {
            "item_id": item_id,
            "store_id": STORE_ID,
            "model_name": default_model,
            "days": len(daily),
            "start_date": str(df["forecast_date"].min().date()),
            "end_date": str(df["forecast_date"].max().date()),
            "total_predicted_demand": round(sum(daily), 2),
            "avg_daily_demand": round(sum(daily) / len(daily), 2) if daily else 0.0,
            "daily_forecast": daily,
        }
    except Exception as exc:
        return {"error": str(exc)}


def calculate_reorder_quantity(item_id: str) -> dict[str, Any]:
    """Calculate deterministic reorder quantity for a single item."""
    try:
        inv_df = queries.get_inventory(item_id=item_id, store_id=STORE_ID)
        if inv_df.empty:
            return {"error": f"No inventory record found for {item_id}."}
        row = inv_df.iloc[0]
        fc = _get_daily_forecast_list(item_id, 28)
        pos = calculations.inventory_position(row["current_stock"], row["reserved_stock"], row["incoming_stock"])
        res = calculations.calculate_reorder(
            position=pos,
            lead_time_days=int(row["supplier_lead_time_days"]),
            daily_forecast=fc,
            safety_stock=int(row["safety_stock"]),
            moq=int(row["supplier_min_order_qty"]),
        )
        out = {
            "item_id": item_id,
            "store_id": STORE_ID,
            "is_synthetic_inventory": bool(row["is_synthetic"]),
            "current_stock": int(row["current_stock"]),
            "reserved_stock": int(row["reserved_stock"]),
            "incoming_stock": int(row["incoming_stock"]),
            "inventory_position": pos,
            **res,
        }
        _safe_save_rec(item_id, "reorder", out, f"Recommended order qty: {res['recommended_order_qty']}")
        return out
    except Exception as exc:
        return {"error": str(exc)}


def detect_inventory_risks(risk_type: str = "all", limit: int = 10) -> dict[str, Any]:
    """Scan all 50 items and return those with stockout or overstock risks, sorted by severity."""
    try:
        valid_types = {"all", "stockout_risk", "overstock_risk", "normal"}
        if risk_type not in valid_types:
            return {"error": f"risk_type must be one of {sorted(valid_types)}."}
        limit = max(1, min(50, int(limit)))

        inv_df = queries.get_inventory(store_id=STORE_ID)
        default_model = str(forecast_service.get_model_metrics()["best_model"])
        fc_df = queries.get_latest_forecasts(store_id=STORE_ID, model_name=default_model)
        fc_map = {
            str(iid): [float(x) for x in grp.sort_values("forecast_date")["predicted_demand"].tolist()]
            for iid, grp in fc_df.groupby("item_id")
        }

        items_out: list[dict[str, Any]] = []
        for _, row in inv_df.iterrows():
            iid = str(row["item_id"])
            fc = fc_map.get(iid) or _get_daily_forecast_list(iid, 28)
            pos = calculations.inventory_position(row["current_stock"], row["reserved_stock"], row["incoming_stock"])
            risk = calculations.classify_risk(
                position=pos,
                lead_time_days=int(row["supplier_lead_time_days"]),
                daily_forecast=fc,
                safety_stock=int(row["safety_stock"]),
            )
            if risk_type == "all" and risk["risk_type"] == "normal":
                continue
            if risk_type != "all" and risk["risk_type"] != risk_type:
                continue
            items_out.append(
                {
                    "item_id": iid,
                    "inventory_position": pos,
                    "risk_type": risk["risk_type"],
                    "severity": risk["severity"],
                    "days_of_cover": risk["days_of_cover"],
                    "lead_time_demand": risk["lead_time_demand"],
                }
            )

        sev_rank = {"high": 0, "medium": 1, "low": 2}
        items_out.sort(key=lambda r: (sev_rank.get(r["severity"], 3), r["days_of_cover"]))
        return {
            "store_id": STORE_ID,
            "filter_risk_type": risk_type,
            "total_matching_items": len(items_out),
            "items": items_out[:limit],
            "is_synthetic_inventory": True,
        }
    except Exception as exc:
        return {"error": str(exc)}


def simulate_what_if(
    item_id: str,
    demand_change_pct: float = 0.0,
    supplier_delay_days: int = 0,
) -> dict[str, Any]:
    """Simulate a hypothetical demand change (%) and/or supplier delay (days) for an item."""
    try:
        inv_df = queries.get_inventory(item_id=item_id, store_id=STORE_ID)
        if inv_df.empty:
            return {"error": f"No inventory record found for {item_id}."}
        row = inv_df.iloc[0]
        fc = _get_daily_forecast_list(item_id, 28)
        pos = calculations.inventory_position(row["current_stock"], row["reserved_stock"], row["incoming_stock"])
        sim = calculations.run_what_if(
            position=pos,
            lead_time_days=int(row["supplier_lead_time_days"]),
            daily_forecast=fc,
            safety_stock=int(row["safety_stock"]),
            moq=int(row["supplier_min_order_qty"]),
            demand_change_pct=float(demand_change_pct),
            delay_days=int(supplier_delay_days),
        )
        out = {"item_id": item_id, "store_id": STORE_ID, "is_synthetic_inventory": True, **sim}
        _safe_save_rec(item_id, "what_if", out, f"What-if delta order qty: {sim['delta_order_qty']:+d}")
        return out
    except Exception as exc:
        return {"error": str(exc)}


def analyze_overstock_recovery(
    item_id: str | None = None,
    discounts: list[float] | None = None,
    assumed_elasticity: float | None = None,
) -> dict[str, Any]:
    """Analyze discount recovery scenarios for an overstocked item or top overstocked items."""
    try:
        disc = tuple(discounts) if discounts else (5, 10, 15)
        elast = float(assumed_elasticity) if assumed_elasticity is not None else 1.5

        if item_id is None:
            risks = detect_inventory_risks(risk_type="overstock_risk", limit=5)
            if "error" in risks:
                return risks
            target_items = [r["item_id"] for r in risks["items"]]
            if not target_items:
                return {"message": "No overstocked items detected.", "items": []}
            results = [analyze_overstock_recovery(iid, list(disc), elast) for iid in target_items]
            return {
                "store_id": STORE_ID,
                "analyzed_count": len(results),
                "items": results,
                "assumptions": [
                    f"Demand uplift is an ASSUMPTION (elasticity={elast}), not a proven causal effect.",
                    "Unit costs and stock levels are synthetic (is_synthetic=True).",
                ],
            }

        inv_df = queries.get_inventory(item_id=item_id, store_id=STORE_ID)
        if inv_df.empty:
            return {"error": f"No inventory record found for {item_id}."}
        row = inv_df.iloc[0]
        fc = _get_daily_forecast_list(item_id, 28)
        pos = calculations.inventory_position(row["current_stock"], row["reserved_stock"], row["incoming_stock"])
        sell_price = _get_latest_sell_price(item_id)
        rec = calculations.overstock_recovery(
            position=pos,
            daily_forecast=fc,
            unit_cost=float(row["unit_cost"]),
            sell_price=sell_price,
            discounts=disc,
            assumed_elasticity=elast,
        )
        out = {"item_id": item_id, "store_id": STORE_ID, **rec}
        _safe_save_rec(item_id, "overstock_recovery", out, f"Excess units: {rec['excess_units']}")
        return out
    except Exception as exc:
        return {"error": str(exc)}


TOOL_REGISTRY: dict[str, Any] = {
    "get_demand_forecast": get_demand_forecast,
    "calculate_reorder_quantity": calculate_reorder_quantity,
    "detect_inventory_risks": detect_inventory_risks,
    "simulate_what_if": simulate_what_if,
    "analyze_overstock_recovery": analyze_overstock_recovery,
}

TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "get_demand_forecast",
        "description": "Get the ML demand forecast for a product (e.g. FOODS_1_018) over the next 1 to 28 days.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "item_id": {"type": "STRING", "description": "Product ID like FOODS_1_018."},
                "days": {"type": "INTEGER", "description": "Forecast horizon in days (1-28, default 28)."},
            },
            "required": ["item_id"],
        },
    },
    {
        "name": "calculate_reorder_quantity",
        "description": "Calculate deterministic reorder quantity, target stock, and shortfall for a product.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "item_id": {"type": "STRING", "description": "Product ID like FOODS_1_018."},
            },
            "required": ["item_id"],
        },
    },
    {
        "name": "detect_inventory_risks",
        "description": "Scan all 50 products for stockout_risk or overstock_risk, sorted by severity.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "risk_type": {
                    "type": "STRING",
                    "description": "Filter: 'all', 'stockout_risk', 'overstock_risk', or 'normal'.",
                },
                "limit": {"type": "INTEGER", "description": "Max items to return (1-50, default 10)."},
            },
        },
    },
    {
        "name": "simulate_what_if",
        "description": "Simulate a hypothetical demand change (%) and/or supplier delay (days) for a product.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "item_id": {"type": "STRING", "description": "Product ID like FOODS_2_019."},
                "demand_change_pct": {"type": "NUMBER", "description": "Percent demand change, e.g. 20 for +20%."},
                "supplier_delay_days": {"type": "INTEGER", "description": "Extra supplier delay in days."},
            },
            "required": ["item_id"],
        },
    },
    {
        "name": "analyze_overstock_recovery",
        "description": "Analyze excess inventory and hypothetical discount recovery scenarios for an item or top overstocked items.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "item_id": {"type": "STRING", "description": "Optional Product ID. Omit to scan top overstocked items."},
                "discounts": {
                    "type": "ARRAY",
                    "items": {"type": "NUMBER"},
                    "description": "Discount percentages to evaluate (default [5, 10, 15]).",
                },
                "assumed_elasticity": {"type": "NUMBER", "description": "Assumed price elasticity (default 1.5)."},
            },
        },
    },
]
