"""Integration tests for Supabase PostgreSQL connection and loaded row counts."""

from __future__ import annotations

import os

import pytest
from sqlalchemy import text

import src.config  # noqa: F401 - loads .env if present
from src.database.connection import get_engine
from src.database.connection import test_connection as check_db_connection

pytestmark = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="DATABASE_URL not set",
)


def test_db_connection() -> None:
    assert check_db_connection() is True


def test_loaded_row_counts() -> None:
    expected = {
        "stores": 1,
        "products": 50,
        "calendar": 1913,
        "daily_sales": 95650,
        "product_prices": 13402,
        "suppliers": 5,
        "inventory": 50,
    }
    engine = get_engine()
    with engine.connect() as conn:
        for table, expected_count in expected.items():
            actual = int(conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one())
            assert actual == expected_count, f"{table}: expected {expected_count}, got {actual}"
