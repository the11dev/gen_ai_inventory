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


def test_assistant_max_loops_reached_shows_warning_banner(monkeypatch) -> None:
    from src.agent.agent import AgentResult

    class _FakeAgent:
        history = []

        def chat(self, prompt: str) -> AgentResult:
            return AgentResult(
                answer_text="Partial summary.",
                tools_called=[{"name": "calculate_reorder_quantity", "args": {"item_id": "FOODS_1_018"}, "result": {"recommended_order_qty": 24}}],
                used_fallback=False,
                termination_reason="max_loops_reached",
                loops_used=1,
                max_loops=1,
            )

    monkeypatch.setattr("src.ui.data_loaders.get_agent", lambda: _FakeAgent())
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.radio("nav_page").set_value("AI Assistant").run()
    at.chat_input[0].set_value("Reorder FOODS_1_018?").run()
    assert not at.exception
    assert any("Stopped after 1 tool rounds" in w.value for w in at.warning)
