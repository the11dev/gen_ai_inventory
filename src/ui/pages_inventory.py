"""Inventory Recommendations, Risk Detection, What-If, and Overstock Recovery pages."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.inventory import tools
from src.ui import data_loaders

SEVERITY_BADGE = {"high": "🔴 high", "medium": "🟠 medium", "low": "🟢 low"}


def render_recommendations() -> None:
    st.header("Inventory Recommendations")
    item_ids = data_loaders.load_products()["item_id"].tolist()
    item_id = st.selectbox("Select Product", item_ids, key="rec_item")

    if st.button("Calculate reorder", key="btn_reorder"):
        res = tools.calculate_reorder_quantity(item_id)
        if "error" in res:
            st.error(res["error"])
            return
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Inventory Position", res["inventory_position"])
        c2.metric("Lead-Time Demand", f"{res['lead_time_demand']:.2f}")
        c3.metric("Target Stock", f"{res['target_stock']:.2f}")
        c4.metric("Shortfall", f"{res['shortfall']:.2f}")
        c5.metric("Recommended Order", res["recommended_order_qty"])

        st.subheader("Calculation Steps")
        for idx, step in enumerate(res["calculation_steps"], start=1):
            st.write(f"{idx}. {step}")


def render_risk_detection() -> None:
    st.header("Risk Detection")
    choice = st.radio("Filter Risk Type", ["all", "stockout_risk", "overstock_risk"], horizontal=True, key="risk_filter")
    res = data_loaders.load_risks(risk_type=choice, limit=50)
    if "error" in res:
        st.error(res["error"])
        return

    items = res["items"]
    st.write(f"Matching items: **{res['total_matching_items']}**")
    if not items:
        st.info("No matching risk items.")
        return

    df = pd.DataFrame(items)
    df["severity"] = df["severity"].map(lambda s: SEVERITY_BADGE.get(s, s))
    st.dataframe(df, use_container_width=True)


def render_what_if() -> None:
    st.header("What-If Simulation")
    st.caption("Hypothetical, not a guaranteed prediction.")
    item_ids = data_loaders.load_products()["item_id"].tolist()
    item_id = st.selectbox("Select Product", item_ids, key="wi_item")
    demand_pct = st.slider("Demand Change (%)", -50, 100, 20, step=5, key="wi_pct")
    delay_days = st.slider("Supplier Delay (days)", 0, 14, 3, step=1, key="wi_delay")

    if st.button("Run simulation", key="btn_whatif"):
        res = tools.simulate_what_if(item_id=item_id, demand_change_pct=demand_pct, supplier_delay_days=delay_days)
        if "error" in res:
            st.error(res["error"])
            return

        base = res["baseline"]
        scen = res["scenario"]
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Baseline")
            st.metric("Lead-Time Demand", f"{base['lead_time_demand']:.2f}")
            st.metric("Shortfall", f"{base['shortfall']:.2f}")
            st.metric("Recommended Order", base["recommended_order_qty"])
        with c2:
            st.subheader(f"Scenario ({demand_pct:+d}% demand, +{delay_days}d delay)")
            st.metric("Lead-Time Demand", f"{scen['lead_time_demand']:.2f}", delta=f"{res['delta_lead_time_demand']:+.2f}")
            st.metric("Shortfall", f"{scen['shortfall']:.2f}", delta=f"{res['delta_shortfall']:+.2f}")
            st.metric("Recommended Order", scen["recommended_order_qty"], delta=f"{res['delta_order_qty']:+d}")

        metrics_names = ["Lead-Time Demand", "Shortfall", "Recommended Order"]
        fig = go.Figure(
            data=[
                go.Bar(name="Baseline", x=metrics_names, y=[base["lead_time_demand"], base["shortfall"], base["recommended_order_qty"]]),
                go.Bar(name="Scenario", x=metrics_names, y=[scen["lead_time_demand"], scen["shortfall"], scen["recommended_order_qty"]]),
            ]
        )
        fig.update_layout(barmode="group", title=f"{item_id}: Baseline vs Hypothetical Scenario")
        st.plotly_chart(fig, use_container_width=True)


def render_overstock_recovery() -> None:
    st.header("Overstock Recovery")
    item_ids = data_loaders.load_products()["item_id"].tolist()
    selection = st.selectbox("Select Product", ["All overstocked"] + item_ids, key="or_item")
    elasticity = st.number_input("Assumed Price Elasticity", min_value=0.1, max_value=5.0, value=1.5, step=0.1, key="or_elast")

    if st.button("Analyze", key="btn_overstock"):
        target = None if selection == "All overstocked" else selection
        res = tools.analyze_overstock_recovery(item_id=target, assumed_elasticity=float(elasticity))
        if "error" in res:
            st.error(res["error"])
            return

        items_list = res["items"] if "items" in res else [res]
        if not items_list:
            st.info("No overstocked items detected.")
            return

        for item_res in items_list:
            st.subheader(f"{item_res['item_id']} (Excess: {item_res['excess_units']} units | Pause Replenishment: {item_res['pause_replenishment']})")
            rows = [item_res["baseline_0pct"]] + item_res["discount_scenarios"]
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)

            fig = go.Figure(
                data=[go.Bar(x=[f"{r['discount_pct']}%" for r in rows], y=[r["margin"] for r in rows])]
            )
            fig.update_layout(title=f"{item_res['item_id']}: Gross Margin by Discount (%)", xaxis_title="Discount", yaxis_title="Margin ($)")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Assumptions")
        for a in items_list[0].get("assumptions", []):
            st.write(f"- {a}")
