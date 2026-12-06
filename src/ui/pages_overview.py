"""Dashboard and Demand Forecasting pages."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui import data_loaders


def render_dashboard() -> None:
    st.header("Dashboard")
    products_df = data_loaders.load_products()
    metrics = data_loaders.load_model_metrics()
    default_model = str(metrics["best_model"])
    forecasts_df = data_loaders.load_latest_forecasts(model_name=default_model)

    stockout_res = data_loaders.load_risks(risk_type="stockout_risk", limit=50)
    overstock_res = data_loaders.load_risks(risk_type="overstock_risk", limit=50)
    if "error" in stockout_res:
        st.error(stockout_res["error"])
        return
    if "error" in overstock_res:
        st.error(overstock_res["error"])
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Products", len(products_df))
    c2.metric("Stockout Risk Items", stockout_res["total_matching_items"])
    c3.metric("Overstock Risk Items", overstock_res["total_matching_items"])
    total_fc = float(forecasts_df["predicted_demand"].sum()) if not forecasts_df.empty else 0.0
    c4.metric(f"28d Forecast ({default_model})", f"{total_fc:,.0f}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Top 10 Stockout-Risk Items")
        st.dataframe(pd.DataFrame(stockout_res["items"][:10]), use_container_width=True)
    with col_right:
        st.subheader("Top 10 Overstock-Risk Items")
        st.dataframe(pd.DataFrame(overstock_res["items"][:10]), use_container_width=True)


def render_forecasting() -> None:
    st.header("Demand Forecasting")
    products_df = data_loaders.load_products()
    item_ids = products_df["item_id"].tolist()
    metrics = data_loaders.load_model_metrics()
    default_model = str(metrics["best_model"])

    st.caption(f"Default production model (lowest TEST WAPE): **{default_model}**")
    col1, col2 = st.columns([2, 1])
    with col1:
        item_id = st.selectbox("Select Product", item_ids, key="fc_item")
    with col2:
        model_name = st.radio(
            "Model",
            ["lightgbm", "exponential_smoothing"],
            index=0 if default_model == "lightgbm" else 1,
            key="fc_model",
        )

    sales_df = data_loaders.load_sales_history(item_id).sort_values("date")
    last_90 = sales_df.tail(90)
    fc_df = data_loaders.load_latest_forecasts(model_name=model_name, item_id=item_id).sort_values("forecast_date")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=last_90["date"], y=last_90["sales"], mode="lines", name="Actual Sales (Last 90d)")
    )
    if not fc_df.empty:
        fig.add_trace(
            go.Scatter(
                x=fc_df["forecast_date"],
                y=fc_df["predicted_demand"],
                mode="lines+markers",
                name=f"Forecast ({model_name})",
            )
        )
    fig.update_layout(title=f"{item_id}: Last 90 Days Actual vs 28-Day Forecast", xaxis_title="Date", yaxis_title="Units")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model Evaluation Metrics (Colab Validation & Test)")
    rows = [
        {"model": "seasonal_naive", "split": "VAL", **metrics["baseline_metrics"]["val"]},
        {"model": "seasonal_naive", "split": "TEST", **metrics["baseline_metrics"]["test"]},
        {"model": "exponential_smoothing", "split": "VAL", **metrics["exponential_smoothing"]["val"]},
        {"model": "exponential_smoothing", "split": "TEST", **metrics["exponential_smoothing"]["test"]},
        {"model": "lightgbm", "split": "VAL", **metrics["lightgbm"]["val"]},
        {"model": "lightgbm", "split": "TEST", **metrics["lightgbm"]["test"]},
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
