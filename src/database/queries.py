"""Controlled, parameterized SQLAlchemy queries for Supabase PostgreSQL.

The LLM agent never receives direct SQL access; all database reads and writes
go through these validated functions.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import pandas as pd
from psycopg2.extras import execute_values
from sqlalchemy import text

from src.database.connection import get_engine


def _validate_store_id(store_id: str) -> str:
    if not isinstance(store_id, str) or not store_id.strip():
        raise ValueError("store_id must be a non-empty string.")
    return store_id.strip()


def _validate_item_ids(item_ids: Sequence[str] | None, conn) -> list[str] | None:
    """Validate that all requested item_ids exist in the products table."""
    if item_ids is None:
        return None
    if isinstance(item_ids, str):
        items = [item_ids]
    else:
        items = [str(i).strip() for i in item_ids]
    if not items or any(not i for i in items):
        raise ValueError("item_ids must be a non-empty sequence of item IDs.")

    known_rows = conn.execute(text("SELECT item_id FROM products")).fetchall()
    known = {r[0] for r in known_rows}
    unknown = sorted(set(items) - known)
    if unknown:
        raise ValueError(f"Unknown item_id(s): {unknown}")
    return items


def get_products() -> pd.DataFrame:
    """Fetch all products ordered by item_id."""
    engine = get_engine()
    with engine.connect() as conn:
        return pd.read_sql(
            text("SELECT item_id, dept_id, cat_id FROM products ORDER BY item_id"),
            conn,
        )


def get_calendar() -> pd.DataFrame:
    """Fetch historical calendar rows ordered by date."""
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(
            text(
                "SELECT date, d, wm_yr_wk, weekday, wday, month, year, "
                "event_name_1, event_type_1, event_name_2, event_type_2, "
                "snap_ca, snap_tx, snap_wi "
                "FROM calendar ORDER BY date"
            ),
            conn,
        )
    df["date"] = pd.to_datetime(df["date"])
    return df


def get_sales_history(
    item_ids: Sequence[str] | None = None,
    store_id: str = "CA_1",
) -> pd.DataFrame:
    """Fetch historical daily sales for the specified store and optional item_ids."""
    store = _validate_store_id(store_id)
    engine = get_engine()
    with engine.connect() as conn:
        validated_items = _validate_item_ids(item_ids, conn)
        if validated_items is None:
            sql = text(
                "SELECT item_id, store_id, date, d, sales "
                "FROM daily_sales "
                "WHERE store_id = :store_id "
                "ORDER BY item_id, date"
            )
            params: dict[str, object] = {"store_id": store}
        else:
            sql = text(
                "SELECT item_id, store_id, date, d, sales "
                "FROM daily_sales "
                "WHERE store_id = :store_id AND item_id = ANY(:item_ids) "
                "ORDER BY item_id, date"
            )
            params = {"store_id": store, "item_ids": validated_items}
        df = pd.read_sql(sql, conn, params=params)
    df["date"] = pd.to_datetime(df["date"])
    return df


def get_prices(
    item_ids: Sequence[str] | None = None,
    store_id: str = "CA_1",
) -> pd.DataFrame:
    """Fetch weekly sell prices for the specified store and optional item_ids."""
    store = _validate_store_id(store_id)
    engine = get_engine()
    with engine.connect() as conn:
        validated_items = _validate_item_ids(item_ids, conn)
        if validated_items is None:
            sql = text(
                "SELECT store_id, item_id, wm_yr_wk, sell_price "
                "FROM product_prices "
                "WHERE store_id = :store_id "
                "ORDER BY item_id, wm_yr_wk"
            )
            params: dict[str, object] = {"store_id": store}
        else:
            sql = text(
                "SELECT store_id, item_id, wm_yr_wk, sell_price "
                "FROM product_prices "
                "WHERE store_id = :store_id AND item_id = ANY(:item_ids) "
                "ORDER BY item_id, wm_yr_wk"
            )
            params = {"store_id": store, "item_ids": validated_items}
        df = pd.read_sql(sql, conn, params=params)
    df["sell_price"] = df["sell_price"].astype(float)
    return df


def get_inventory(
    item_id: str | None = None,
    store_id: str = "CA_1",
) -> pd.DataFrame:
    """Fetch synthetic inventory snapshot for the store and optional single item_id."""
    store = _validate_store_id(store_id)
    engine = get_engine()
    with engine.connect() as conn:
        validated_items = _validate_item_ids([item_id] if item_id is not None else None, conn)
        if validated_items is None:
            sql = text(
                "SELECT item_id, store_id, supplier_id, snapshot_date, current_stock, "
                "reserved_stock, incoming_stock, supplier_lead_time_days, safety_stock, "
                "unit_cost, supplier_min_order_qty, is_synthetic "
                "FROM inventory "
                "WHERE store_id = :store_id "
                "ORDER BY item_id"
            )
            params: dict[str, object] = {"store_id": store}
        else:
            sql = text(
                "SELECT item_id, store_id, supplier_id, snapshot_date, current_stock, "
                "reserved_stock, incoming_stock, supplier_lead_time_days, safety_stock, "
                "unit_cost, supplier_min_order_qty, is_synthetic "
                "FROM inventory "
                "WHERE store_id = :store_id AND item_id = :item_id"
            )
            params = {"store_id": store, "item_id": validated_items[0]}
        df = pd.read_sql(sql, conn, params=params)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["unit_cost"] = df["unit_cost"].astype(float)
    return df


def save_forecasts(df: pd.DataFrame) -> int:
    """Upsert forecast rows into demand_forecasts and return number of rows written."""
    required_cols = {
        "item_id",
        "store_id",
        "forecast_date",
        "model_name",
        "model_version",
        "predicted_demand",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Forecast DataFrame missing required columns: {sorted(missing)}")
    if df.empty:
        return 0
    if df["predicted_demand"].isna().any():
        raise ValueError("predicted_demand contains NaN values.")
    if (df["predicted_demand"] < 0).any():
        raise ValueError("predicted_demand contains negative values.")

    work = df[
        [
            "item_id",
            "store_id",
            "forecast_date",
            "model_name",
            "model_version",
            "predicted_demand",
        ]
    ].copy()
    work["forecast_date"] = pd.to_datetime(work["forecast_date"]).dt.date
    work["predicted_demand"] = work["predicted_demand"].astype(float)
    rows = list(work.itertuples(index=False, name=None))

    upsert_sql = """
        INSERT INTO demand_forecasts (
            item_id, store_id, forecast_date, model_name, model_version, predicted_demand
        )
        VALUES %s
        ON CONFLICT (item_id, store_id, forecast_date, model_name, model_version)
        DO UPDATE SET
            predicted_demand = EXCLUDED.predicted_demand,
            generated_at = CURRENT_TIMESTAMP
    """

    engine = get_engine()
    with engine.begin() as conn:
        raw_conn = conn.connection
        with raw_conn.cursor() as cur:
            execute_values(cur, upsert_sql, rows, page_size=1000)
    return len(rows)


def get_latest_forecasts(
    item_id: str | None = None,
    store_id: str = "CA_1",
    model_name: str | None = None,
) -> pd.DataFrame:
    """Fetch the most recent forecasts per (item_id, store_id, forecast_date, model_name)."""
    store = _validate_store_id(store_id)
    engine = get_engine()
    with engine.connect() as conn:
        validated_items = _validate_item_ids([item_id] if item_id is not None else None, conn)

        clauses = ["store_id = :store_id"]
        params: dict[str, object] = {"store_id": store}
        if validated_items is not None:
            clauses.append("item_id = :item_id")
            params["item_id"] = validated_items[0]
        if model_name is not None:
            clauses.append("model_name = :model_name")
            params["model_name"] = model_name

        where_sql = " AND ".join(clauses)
        sql = text(
            f"""
            SELECT DISTINCT ON (item_id, store_id, forecast_date, model_name)
                forecast_id, item_id, store_id, forecast_date,
                model_name, model_version, predicted_demand, generated_at
            FROM demand_forecasts
            WHERE {where_sql}
            ORDER BY item_id, store_id, forecast_date, model_name, generated_at DESC
            """
        )
        df = pd.read_sql(sql, conn, params=params)

    if not df.empty:
        df["forecast_date"] = pd.to_datetime(df["forecast_date"])
        df["predicted_demand"] = df["predicted_demand"].astype(float)
        df = df.sort_values(["item_id", "forecast_date", "model_name"]).reset_index(drop=True)
    return df


VALID_RECOMMENDATION_TYPES = {
    "reorder",
    "stockout_risk",
    "overstock_risk",
    "what_if",
    "overstock_recovery",
}


def save_recommendation(
    item_id: str,
    store_id: str,
    recommendation_type: str,
    details_dict: dict[str, object],
    explanation: str = "",
) -> None:
    """Insert a verified recommendation record into Supabase recommendations table."""
    if recommendation_type not in VALID_RECOMMENDATION_TYPES:
        raise ValueError(f"Invalid recommendation_type: {recommendation_type}")
    store = _validate_store_id(store_id)
    sql = text(
        """
        INSERT INTO recommendations (
            item_id, store_id, recommendation_type, details, explanation
        )
        VALUES (
            :item_id, :store_id, :recommendation_type, CAST(:details AS jsonb), :explanation
        )
        """
    )
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(
            sql,
            {
                "item_id": item_id,
                "store_id": store,
                "recommendation_type": recommendation_type,
                "details": json.dumps(details_dict),
                "explanation": explanation,
            },
        )
