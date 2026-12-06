"""Cached data loaders and shared UI banner for Streamlit pages."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.agent.agent import InventoryAgent
from src.config import STORE_ID
from src.database import queries
from src.forecasting import service as forecast_service
from src.inventory import tools


def show_banner() -> None:
    """Display mandatory decision-support and synthetic-data notice."""
    st.info(
        "Decision-support only. Inventory data is SYNTHETIC. "
        "Data as of 2016-04-24 (M5 dataset end). No orders or prices are changed."
    )


@st.cache_data(ttl=300)
def load_products() -> pd.DataFrame:
    return queries.get_products()


@st.cache_data(ttl=300)
def load_inventory() -> pd.DataFrame:
    return queries.get_inventory(store_id=STORE_ID)


@st.cache_data(ttl=300)
def load_sales_history(item_id: str) -> pd.DataFrame:
    return queries.get_sales_history(item_ids=[item_id], store_id=STORE_ID)


@st.cache_data(ttl=300)
def load_latest_forecasts(model_name: str | None = None, item_id: str | None = None) -> pd.DataFrame:
    return queries.get_latest_forecasts(item_id=item_id, store_id=STORE_ID, model_name=model_name)


@st.cache_data(ttl=300)
def load_model_metrics() -> dict[str, Any]:
    return forecast_service.get_model_metrics()


@st.cache_data(ttl=300)
def load_risks(risk_type: str = "all", limit: int = 50) -> dict[str, Any]:
    return tools.detect_inventory_risks(risk_type=risk_type, limit=limit)


@st.cache_resource
def get_agent() -> InventoryAgent:
    return InventoryAgent()
