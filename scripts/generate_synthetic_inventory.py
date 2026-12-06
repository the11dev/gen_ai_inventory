"""Generate synthetic suppliers and inventory parquet files from sales_long.parquet."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EXPORTS_DIR, RANDOM_SEED
from src.data.synthetic_inventory import generate_and_save_synthetic_data


def main() -> None:
    suppliers_df, inventory_df, labels_df = generate_and_save_synthetic_data(
        exports_dir=EXPORTS_DIR,
        seed=RANDOM_SEED,
    )

    print("Synthetic data generation complete.")
    print(f"  Suppliers saved: {len(suppliers_df)} rows -> {EXPORTS_DIR / 'suppliers.parquet'}")
    print(f"  Inventory saved: {len(inventory_df)} rows -> {EXPORTS_DIR / 'synthetic_inventory.parquet'}")
    print(f"  Labels saved   : {len(labels_df)} rows -> {EXPORTS_DIR / 'synthetic_design_labels.csv'}")

    print("\nCounts per scenario:")
    for scenario, count in labels_df["scenario"].value_counts().items():
        print(f"  {scenario:15s}: {count}")

    numeric_cols = [
        "current_stock",
        "reserved_stock",
        "incoming_stock",
        "supplier_lead_time_days",
        "safety_stock",
        "unit_cost",
        "supplier_min_order_qty",
    ]
    print("\nNumeric column summary (min / median / max):")
    for col in numeric_cols:
        series = inventory_df[col]
        print(
            f"  {col:25s}: min={series.min():.2f}, "
            f"median={series.median():.2f}, max={series.max():.2f}"
        )

    print("\nSample inventory rows (first 5):")
    print(inventory_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
