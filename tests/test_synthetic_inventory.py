"""Unit tests for synthetic inventory and supplier generation (no DB required)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.synthetic_inventory import INVENTORY_COLUMNS, build_synthetic_inventory


@pytest.fixture()
def sample_sales_long() -> pd.DataFrame:
    """Create a deterministic 50-item, 100-day sales_long fixture."""
    rng = np.random.default_rng(123)
    dates = pd.date_range("2016-01-16", periods=100, freq="D")
    rows: list[dict[str, object]] = []
    for i in range(1, 51):
        item_id = f"FOODS_3_{i:03d}"
        dept_id = f"FOODS_{(i % 3) + 1}"
        sell_price = round(float(rng.uniform(1.5, 8.0)), 2)
        for d_idx, dt in enumerate(dates, start=1):
            rows.append(
                {
                    "item_id": item_id,
                    "store_id": "CA_1",
                    "dept_id": dept_id,
                    "date": dt,
                    "sales": int(rng.integers(0, 15)),
                    "sell_price": sell_price if d_idx > 2 or i > 1 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def test_reproducibility_same_seed(sample_sales_long: pd.DataFrame) -> None:
    sup1, inv1, lbl1 = build_synthetic_inventory(sample_sales_long, seed=42)
    sup2, inv2, lbl2 = build_synthetic_inventory(sample_sales_long, seed=42)

    pd.testing.assert_frame_equal(sup1, sup2)
    pd.testing.assert_frame_equal(inv1, inv2)
    pd.testing.assert_frame_equal(lbl1, lbl2)


def test_structure_and_constraints(sample_sales_long: pd.DataFrame) -> None:
    suppliers_df, inventory_df, labels_df = build_synthetic_inventory(
        sample_sales_long, seed=42
    )

    assert len(suppliers_df) == 5
    assert list(suppliers_df["supplier_id"]) == [1, 2, 3, 4, 5]
    assert suppliers_df["is_synthetic"].all()
    assert suppliers_df["base_lead_time_days"].between(2, 10).all()

    assert len(inventory_df) == 50
    assert list(inventory_df.columns) == INVENTORY_COLUMNS
    assert inventory_df["is_synthetic"].all()
    assert (inventory_df["snapshot_date"] == sample_sales_long["date"].max().date()).all()

    # Non-negative checks
    for col in ["current_stock", "reserved_stock", "incoming_stock", "safety_stock"]:
        assert (inventory_df[col] >= 0).all()
    assert (inventory_df["reserved_stock"] <= inventory_df["current_stock"]).all()
    assert (inventory_df["unit_cost"] > 0).all()
    assert inventory_df["supplier_lead_time_days"].between(1, 11).all()
    assert inventory_df["supplier_min_order_qty"].isin([6, 12, 24]).all()

    # unit_cost < latest sell_price
    latest_prices = (
        sample_sales_long.dropna(subset=["sell_price"])
        .sort_values("date")
        .groupby("item_id")["sell_price"]
        .last()
    )
    merged = inventory_df.merge(latest_prices, on="item_id", how="left")
    assert (merged["unit_cost"] < merged["sell_price"]).all()

    # All three scenarios present with >= 8 items each
    counts = labels_df["scenario"].value_counts()
    for scenario in ["stockout_risk", "overstock", "normal"]:
        assert counts.get(scenario, 0) >= 8
