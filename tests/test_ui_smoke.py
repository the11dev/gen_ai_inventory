"""Minimal UI smoke test using streamlit.testing.v1.AppTest."""

from __future__ import annotations

import os

import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT

APP_PATH = str(ROOT / "src" / "ui" / "app.py")

ALL_PAGES = [
    "Dashboard",
    "Demand Forecasting",
    "Inventory Recommendations",
    "Risk Detection",
    "What-If Simulation",
    "Overstock Recovery",
    "AI Assistant",
]


def test_app_starts_without_exception() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception


@pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="DATABASE_URL not set")
def test_all_pages_render_without_exception() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    for page in ALL_PAGES:
        at.sidebar.radio("nav_page").set_value(page).run()
        assert not at.exception, f"Page '{page}' raised exception: {at.exception}"
