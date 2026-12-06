"""Load prepared M5 parquet files and synthetic inventory into Supabase PostgreSQL."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EXPORTS_DIR
from src.database.connection import get_engine, test_connection

REQUIRED_PARQUETS = [
    "products.parquet",
    "calendar.parquet",
    "product_prices.parquet",
    "daily_sales.parquet",
    "suppliers.parquet",
    "synthetic_inventory.parquet",
]

LOAD_ORDER = [
    "stores",
    "products",
    "calendar",
    "product_prices",
    "suppliers",
    "daily_sales",
    "inventory",
]


def _get_table_columns(conn, table_name: str) -> set[str]:
    """Fetch existing column names for a public schema table."""
    rows = conn.execute(
        text(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = :tbl"
        ),
        {"tbl": table_name},
    ).fetchall()
    return {row[0] for row in rows}


def _clean_nulls_for_sql(df: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas NaN/NaT/NA to Python None for psycopg2 compatibility."""
    cleaned = df.copy()
    for col in cleaned.columns:
        if pd.api.types.is_string_dtype(cleaned[col]) or cleaned[col].dtype == object:
            cleaned[col] = cleaned[col].astype(object).where(pd.notna(cleaned[col]), None)
    return cleaned


def _prepare_tables(exports_dir: Path, calendar_table_cols: set[str]) -> dict[str, pd.DataFrame]:
    """Read parquet files, normalize column names/dtypes, and return table DataFrames."""
    products_raw = pd.read_parquet(exports_dir / "products.parquet")
    products_raw.columns = [c.lower() for c in products_raw.columns]

    stores_df = (
        products_raw[["store_id", "state_id"]]
        .drop_duplicates()
        .sort_values("store_id")
        .reset_index(drop=True)
    )
    products_df = (
        products_raw[["item_id", "dept_id", "cat_id"]]
        .drop_duplicates()
        .sort_values("item_id")
        .reset_index(drop=True)
    )

    calendar_df = pd.read_parquet(exports_dir / "calendar.parquet")
    calendar_df.columns = [c.lower() for c in calendar_df.columns]
    if len(calendar_df) != 1913:
        raise ValueError(f"Expected 1913 rows in calendar.parquet (d_1..d_1913), got {len(calendar_df)}")
    calendar_df["date"] = pd.to_datetime(calendar_df["date"]).dt.date
    for col in ["wm_yr_wk", "wday", "month", "year", "snap_ca", "snap_tx", "snap_wi"]:
        if col in calendar_df.columns:
            calendar_df[col] = calendar_df[col].astype(int)
    # Keep only columns that exist in the Supabase calendar table
    calendar_cols = [c for c in calendar_df.columns if c in calendar_table_cols]
    calendar_df = calendar_df[calendar_cols]

    prices_df = pd.read_parquet(exports_dir / "product_prices.parquet")
    prices_df.columns = [c.lower() for c in prices_df.columns]
    prices_df["wm_yr_wk"] = prices_df["wm_yr_wk"].astype(int)
    prices_df["sell_price"] = prices_df["sell_price"].astype(float)

    suppliers_df = pd.read_parquet(exports_dir / "suppliers.parquet")
    suppliers_df.columns = [c.lower() for c in suppliers_df.columns]
    suppliers_df["supplier_id"] = suppliers_df["supplier_id"].astype(int)
    suppliers_df["base_lead_time_days"] = suppliers_df["base_lead_time_days"].astype(int)
    suppliers_df["is_synthetic"] = suppliers_df["is_synthetic"].astype(bool)

    daily_sales_df = pd.read_parquet(exports_dir / "daily_sales.parquet")
    daily_sales_df.columns = [c.lower() for c in daily_sales_df.columns]
    daily_sales_df["date"] = pd.to_datetime(daily_sales_df["date"]).dt.date
    daily_sales_df["sales"] = daily_sales_df["sales"].astype(int)

    inventory_df = pd.read_parquet(exports_dir / "synthetic_inventory.parquet")
    inventory_df.columns = [c.lower() for c in inventory_df.columns]
    inventory_df["snapshot_date"] = pd.to_datetime(inventory_df["snapshot_date"]).dt.date
    for col in [
        "supplier_id",
        "current_stock",
        "reserved_stock",
        "incoming_stock",
        "supplier_lead_time_days",
        "safety_stock",
        "supplier_min_order_qty",
    ]:
        inventory_df[col] = inventory_df[col].astype(int)
    inventory_df["unit_cost"] = inventory_df["unit_cost"].astype(float)
    inventory_df["is_synthetic"] = inventory_df["is_synthetic"].astype(bool)

    tables = {
        "stores": stores_df,
        "products": products_df,
        "calendar": calendar_df,
        "product_prices": prices_df,
        "suppliers": suppliers_df,
        "daily_sales": daily_sales_df,
        "inventory": inventory_df,
    }
    return {name: _clean_nulls_for_sql(df) for name, df in tables.items()}


def main() -> None:
    missing = [f for f in REQUIRED_PARQUETS if not (EXPORTS_DIR / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required parquet files in {EXPORTS_DIR}: {missing}")

    print("Testing Supabase PostgreSQL connection...")
    if not test_connection():
        sys.exit(1)
    print("Connection OK.\n")

    engine = get_engine()
    start_time = time.perf_counter()

    with engine.connect() as conn:
        table_schemas = {tbl: _get_table_columns(conn, tbl) for tbl in LOAD_ORDER}

    for tbl, cols in table_schemas.items():
        if not cols:
            raise RuntimeError(
                f"Table '{tbl}' does not exist in Supabase public schema. "
                "Stopping without altering schema."
            )

    tables = _prepare_tables(EXPORTS_DIR, table_schemas["calendar"])

    # Verify all DataFrame columns exist in the target Supabase tables
    for tbl in LOAD_ORDER:
        df_cols = set(tables[tbl].columns)
        extra_cols = df_cols - table_schemas[tbl]
        if extra_cols:
            raise RuntimeError(
                f"Column mismatch for table '{tbl}': {sorted(extra_cols)} not found in Supabase table. "
                "Stopping without altering schema."
            )

    print("WARNING: Truncating tables with CASCADE (this also clears demand_forecasts and recommendations).")

    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE stores, products, calendar, product_prices, "
                "suppliers, daily_sales, inventory CASCADE"
            )
        )
        for tbl in LOAD_ORDER:
            df = tables[tbl]
            df.to_sql(
                name=tbl,
                con=conn,
                if_exists="append",
                index=False,
                method="multi",
                chunksize=2000,
            )
            print(f"  Loaded {tbl:16s}: {len(df):,d} rows")

    elapsed = time.perf_counter() - start_time
    print(f"\nAll tables loaded successfully in {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
