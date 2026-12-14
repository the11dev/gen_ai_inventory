"""AI Assistant chat page using InventoryAgent."""

from __future__ import annotations

import streamlit as st

from src.ui import data_loaders

EXAMPLE_QUESTIONS = [
    "Which products might run out of stock?",
    "How much should I reorder for FOODS_1_018?",
    "What if demand increases by 20% for FOODS_2_019 and the supplier is 3 days late?",
]


def _handle_prompt(prompt: str) -> None:
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    agent = data_loaders.get_agent()
    with st.spinner("Analyzing with tools..."):
        res = agent.chat(prompt)
    st.session_state.chat_messages.append(
        {
            "role": "assistant",
            "content": res.answer_text,
            "tools_called": res.tools_called,
            "used_fallback": res.used_fallback,
            "termination_reason": res.termination_reason,
            "loops_used": res.loops_used,
            "max_loops": res.max_loops,
            "error": res.error,
        }
    )


def render_assistant() -> None:
    st.header("AI Assistant")
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    top_cols = st.columns([1, 3])
    with top_cols[0]:
        if st.button("Clear chat", key="btn_clear_chat"):
            st.session_state.chat_messages = []
            data_loaders.get_agent().history.clear()

    ex_cols = st.columns(3)
    clicked_example = None
    for idx, q in enumerate(EXAMPLE_QUESTIONS):
        if ex_cols[idx].button(q, key=f"ex_q_{idx}"):
            clicked_example = q

    if clicked_example:
        _handle_prompt(clicked_example)

    prompt = st.chat_input("Ask about stockouts, reorders, forecasts, what-if scenarios, or overstock discounts...")
    if prompt:
        _handle_prompt(prompt)

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            if msg.get("used_fallback"):
                st.warning("AI explanation unavailable, showing calculated results (fallback mode).")
            elif msg.get("termination_reason") == "max_loops_reached":
                st.warning(f"Stopped after {msg.get('max_loops', 5)} tool rounds. Showing partial results.")
            elif msg.get("error"):
                st.error(msg["error"])
            st.write(msg["content"])
            if msg["role"] == "assistant" and msg.get("tools_called"):
                with st.expander("Tools called"):
                    st.caption(f"{msg.get('loops_used', 0)} of {msg.get('max_loops', 5)} tool rounds used")
                    for tc in msg["tools_called"]:
                        st.json(tc)
