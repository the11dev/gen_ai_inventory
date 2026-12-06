"""Main Streamlit entry point for GenAI Inventory Assistant."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.ui.data_loaders import show_banner
from src.ui.pages_assistant import render_assistant
from src.ui.pages_inventory import (
    render_overstock_recovery,
    render_recommendations,
    render_risk_detection,
    render_what_if,
)
from src.ui.pages_overview import render_dashboard, render_forecasting

PAGES = {
    "Dashboard": render_dashboard,
    "Demand Forecasting": render_forecasting,
    "Inventory Recommendations": render_recommendations,
    "Risk Detection": render_risk_detection,
    "What-If Simulation": render_what_if,
    "Overstock Recovery": render_overstock_recovery,
    "AI Assistant": render_assistant,
}


def main() -> None:
    st.set_page_config(page_title="GenAI Inventory Assistant", layout="wide")
    st.sidebar.title("Navigation")
    selected = st.sidebar.radio("Go to", list(PAGES.keys()), key="nav_page")

    show_banner()
    try:
        PAGES[selected]()
    except Exception as exc:
        st.error(f"Unable to render '{selected}': {exc}")


if __name__ == "__main__":
    main()
