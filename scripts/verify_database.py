"""Verify loaded data integrity in Supabase PostgreSQL."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EXPORTS_DIR
from src.database.connection import get_engine, test_connection


def main() -> None:
    if not test_connection():
        sys.exit(1)

    engine = get_engine()
    failures: list[str] = []

    def record(name: str, passed: bool, detail: str) -> None:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")
        if not passed:
            failures.append(f"{name}: {detail}")

    expected_counts = {
        "stores": 1,
        "products": len(pd.read_parquet(EXPORTS_DIR / "products.parquet")),
        "calendar": len(pd.read_parquet(EXPORTS_DIR / "calendar.parquet")),
        "daily_sales": len(pd.read_parquet(EXPORTS_DIR / "daily_sales.parquet")),
        "product_prices": len(pd.read_parquet(EXPORTS_DIR / "product_prices.parquet")),
        "suppliers": len(pd.read_parquet(EXPORTS_DIR / "suppliers.parquet")),
        "inventory": len(pd.read_parquet(EXPORTS_DIR / "synthetic_inventory.parquet")),
    }

    with engine.connect() as conn:
        print("=== 1. ROW COUNTS ===")
        for tbl, expected in expected_counts.items():
            actual = int(conn.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar_one())
            record(f"Row count ({tbl})", actual == expected, f"actual={actual:,}, expected={expected:,}")

        print("\n=== 2. ORPHAN CHECKS ===")
        orphan_queries = {
            "daily_sales -> products": (
                "SELECT COUNT(*) FROM daily_sales ds "
                "LEFT JOIN products p ON ds.item_id = p.item_id WHERE p.item_id IS NULL"
            ),
            "daily_sales -> stores": (
                "SELECT COUNT(*) FROM daily_sales ds "
                "LEFT JOIN stores s ON ds.store_id = s.store_id WHERE s.store_id IS NULL"
            ),
            "inventory -> products": (
                "SELECT COUNT(*) FROM inventory i "
                "LEFT JOIN products p ON i.item_id = p.item_id WHERE p.item_id IS NULL"
            ),
            "inventory -> suppliers": (
                "SELECT COUNT(*) FROM inventory i "
                "LEFT JOIN suppliers s ON i.supplier_id = s.supplier_id WHERE s.supplier_id IS NULL"
            ),
            "product_prices -> products": (
                "SELECT COUNT(*) FROM product_prices pp "
                "LEFT JOIN products p ON pp.item_id = p.item_id WHERE p.item_id IS NULL"
            ),
        }
        for label, sql in orphan_queries.items():
            cnt = int(conn.execute(text(sql)).scalar_one())
            record(f"Orphans ({label})", cnt == 0, f"orphan_rows={cnt}")

        print("\n=== 3. DATE BOUNDS, NEGATIVES & SYNTHETIC FLAG ===")
        min_date, max_date = conn.execute(
            text("SELECT MIN(date), MAX(date) FROM daily_sales")
        ).one()
        record("daily_sales date range", min_date is not None and max_date is not None, f"{min_date} to {max_date}")

        neg_sales = int(conn.execute(text("SELECT COUNT(*) FROM daily_sales WHERE sales < 0")).scalar_one())
        record("No negative daily_sales", neg_sales == 0, f"negative_rows={neg_sales}")

        neg_inv = int(
            conn.execute(
                text(
                    "SELECT COUNT(*) FROM inventory WHERE "
                    "current_stock < 0 OR reserved_stock < 0 OR incoming_stock < 0 "
                    "OR supplier_lead_time_days < 1 OR safety_stock < 0 OR unit_cost <= 0"
                )
            ).scalar_one()
        )
        record("No negative inventory values", neg_inv == 0, f"invalid_rows={neg_inv}")

        non_synth_inv = int(
            conn.execute(text("SELECT COUNT(*) FROM inventory WHERE is_synthetic IS NOT TRUE")).scalar_one()
        )
        record("inventory.is_synthetic all True", non_synth_inv == 0, f"non_synthetic_rows={non_synth_inv}")

        print("\n=== 4. DAYS-OF-COVER DISTRIBUTION (LAST 90 DAYS) ===")
        doc_df = pd.read_sql(
            text(
                """
                WITH recent_sales AS (
                    SELECT
                        item_id,
                        store_id,
                        GREATEST(AVG(sales)::numeric, 0.2) AS avg_daily
                    FROM daily_sales
                    WHERE date >= (SELECT MAX(date) - INTERVAL '89 days' FROM daily_sales)
                    GROUP BY item_id, store_id
                )
                SELECT
                    i.item_id,
                    (i.current_stock - i.reserved_stock + i.incoming_stock) AS net_available,
                    rs.avg_daily,
                    ROUND(((i.current_stock - i.reserved_stock + i.incoming_stock) / rs.avg_daily)::numeric, 2) AS days_of_cover
                FROM inventory i
                JOIN recent_sales rs
                  ON i.item_id = rs.item_id AND i.store_id = rs.store_id
                ORDER BY days_of_cover
                """
            ),
            conn,
        )
        buckets = pd.cut(
            doc_df["days_of_cover"].astype(float),
            bins=[-1, 10, 45, float("inf")],
            labels=["low (<10d)", "normal (10-45d)", "high (>45d)"],
        )
        bucket_counts = buckets.value_counts().reindex(["low (<10d)", "normal (10-45d)", "high (>45d)"], fill_value=0)
        for label, cnt in bucket_counts.items():
            print(f"  {label:18s}: {int(cnt)} items")
        has_all_buckets = all(int(cnt) > 0 for cnt in bucket_counts.values)
        record("Days-of-cover mix (low/normal/high)", has_all_buckets, dict(bucket_counts.astype(int)))

        print("\n=== 5. SAMPLE JOIN (INVENTORY + PRODUCTS + LATEST PRICE) ===")
        sample_df = pd.read_sql(
            text(
                """
                WITH latest_price AS (
                    SELECT DISTINCT ON (store_id, item_id)
                        store_id,
                        item_id,
                        sell_price
                    FROM product_prices
                    ORDER BY store_id, item_id, wm_yr_wk DESC
                )
                SELECT
                    i.item_id,
                    p.dept_id,
                    i.current_stock,
                    i.reserved_stock,
                    i.incoming_stock,
                    i.unit_cost,
                    lp.sell_price AS latest_sell_price
                FROM inventory i
                JOIN products p ON i.item_id = p.item_id
                LEFT JOIN latest_price lp
                  ON i.store_id = lp.store_id AND i.item_id = lp.item_id
                ORDER BY i.item_id
                LIMIT 5
                """
            ),
            conn,
        )
        print(sample_df.to_string(index=False))

    print("\n" + ("ALL CHECKS PASSED." if not failures else f"FAILED ({len(failures)} checks): {failures}"))
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
