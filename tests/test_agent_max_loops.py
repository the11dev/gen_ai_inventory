"""Tests for configurable max_loops in InventoryAgent (no network, no live DB)."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from src import config
from src.agent import agent as agent_mod
from src.inventory import tools


def _fc_resp(name: str = "calculate_reorder_quantity", args: dict | None = None):
    fc = SimpleNamespace(name=name, args=args or {"item_id": "FOODS_1_018"})
    return SimpleNamespace(
        function_calls=[fc],
        candidates=[SimpleNamespace(content=agent_mod.types.Content(role="model", parts=[]))],
    )


def _text_resp(text: str):
    return SimpleNamespace(function_calls=[], text=text)


def test_normal_completion_after_one_round(monkeypatch) -> None:
    monkeypatch.setattr(agent_mod, "execute_tool", lambda n, a=None: {"item_id": "FOODS_1_018", "recommended_order_qty": 24})
    calls = {"n": 0}

    class _Models:
        def generate_content(self, **kwargs):
            calls["n"] += 1
            return _fc_resp() if calls["n"] == 1 else _text_resp("Order 24 units.")

    ag = agent_mod.InventoryAgent(client=SimpleNamespace(models=_Models()), model="gemini-2.5-flash", max_loops=5)
    res = ag.chat("Reorder FOODS_1_018?")
    assert res.termination_reason == "completed"
    assert res.loops_used == 1
    assert res.max_loops == 5
    assert res.used_fallback is False
    assert len(res.tools_called) == 1
    assert hasattr(res, "answer_text") and hasattr(res, "tools_called") and hasattr(res, "used_fallback") and hasattr(res, "error")


@pytest.mark.parametrize("limit", [1, 5, 10])
def test_limit_reached_boundaries_with_summarize_call(monkeypatch, limit: int) -> None:
    monkeypatch.setattr(agent_mod, "execute_tool", lambda n, a=None: {"item_id": "FOODS_1_018", "recommended_order_qty": 24})

    class _AlwaysToolModels:
        def generate_content(self, **kwargs):
            cfg = kwargs.get("config")
            if getattr(cfg, "tools", None):
                return _fc_resp()
            return _text_resp(f"Summary after {limit} rounds: order 24 units.")

    ag = agent_mod.InventoryAgent(client=SimpleNamespace(models=_AlwaysToolModels()), model="gemini-2.5-flash", max_loops=limit)
    res = ag.chat("Loop forever")
    assert res.termination_reason == "max_loops_reached"
    assert res.loops_used == limit
    assert res.max_loops == limit
    assert len(res.tools_called) == limit
    assert "24" in res.answer_text


def test_limit_reached_summarize_failure_uses_partial_template(monkeypatch) -> None:
    monkeypatch.setattr(
        agent_mod,
        "execute_tool",
        lambda n, a=None: {
            "item_id": "FOODS_1_018",
            "inventory_position": 16,
            "target_stock": 34.81,
            "shortfall": 18.81,
            "recommended_order_qty": 24,
            "inputs": {"moq": 6},
        },
    )
    monkeypatch.setattr(agent_mod.time, "sleep", lambda _: None)

    class _FailSummaryModels:
        def generate_content(self, **kwargs):
            cfg = kwargs.get("config")
            if getattr(cfg, "tools", None):
                return _fc_resp()
            raise RuntimeError("summary failed")

    ag = agent_mod.InventoryAgent(client=SimpleNamespace(models=_FailSummaryModels()), model="gemini-2.5-flash", max_loops=2)
    res = ag.chat("Reorder FOODS_1_018")
    assert res.termination_reason == "max_loops_reached"
    assert res.loops_used == 2
    assert "Stopped after 2 tool rounds. Showing partial results." in res.answer_text
    assert "24" in res.answer_text


@pytest.mark.parametrize("bad_val", [0, -1, 11, "abc", 2.5])
def test_invalid_max_loops_raises(bad_val) -> None:
    with pytest.raises(ValueError):
        agent_mod.InventoryAgent(client=SimpleNamespace(models=None), model="gemini-2.5-flash", max_loops=bad_val)


@pytest.mark.parametrize("bad_env", ["abc", "0", "99"])
def test_invalid_env_falls_back_with_warning(monkeypatch, bad_env: str) -> None:
    monkeypatch.setenv("AGENT_MAX_TOOL_LOOPS", bad_env)
    val, warn = config.get_agent_max_loops()
    assert val == 5
    assert warn is not None


def test_unset_env_gives_default(monkeypatch) -> None:
    monkeypatch.delenv("AGENT_MAX_TOOL_LOOPS", raising=False)
    val, warn = config.get_agent_max_loops()
    assert val == 5
    assert warn is None


def test_partial_empty_tools_returns_nothing_computed() -> None:
    ag = agent_mod.InventoryAgent(client=SimpleNamespace(models=None), model="gemini-2.5-flash", max_loops=1)
    msg = ag._summarize_partial([], [])
    assert "nothing was computed" in msg.lower()
    assert not any(ch.isdigit() for ch in msg)


def test_failures_and_secret_sanitization(monkeypatch) -> None:
    fake_key = "AIzaSyFakeSecretKey1234567890"
    fake_db = "postgresql://user:supersecret@db.example.com:5432/postgres"
    monkeypatch.setenv("GEMINI_API_KEY", fake_key)
    monkeypatch.setenv("DATABASE_URL", fake_db)
    monkeypatch.setattr(agent_mod.time, "sleep", lambda _: None)

    # Unknown tool rejected, tool error passed on
    assert "error" in agent_mod.execute_tool("nonexistent_tool", {})

    class _LeakErrorModels:
        def generate_content(self, **kwargs):
            raise RuntimeError(f"Failed with key={fake_key} and db={fake_db}")

    monkeypatch.setattr(agent_mod, "route_fallback", lambda q: (None, {}, "AI explanation unavailable, showing calculated results."))
    ag = agent_mod.InventoryAgent(client=SimpleNamespace(models=_LeakErrorModels()), model="gemini-2.5-flash")
    res = ag.chat("Which products might run out of stock?")
    assert res.termination_reason == "llm_failure_fallback"
    assert res.used_fallback is True
    assert fake_key not in (res.error or "")
    assert fake_db not in (res.error or "")
    assert fake_key not in res.answer_text
    assert fake_db not in res.answer_text

    # Tool error dict passed on and counts as a loop
    calls = {"n": 0}

    class _ToolErrorModels:
        def generate_content(self, **kwargs):
            calls["n"] += 1
            return _fc_resp("bad_tool", {}) if calls["n"] == 1 else _text_resp("Tool rejected.")

    ag2 = agent_mod.InventoryAgent(client=SimpleNamespace(models=_ToolErrorModels()), model="gemini-2.5-flash", max_loops=3)
    res2 = ag2.chat("test")
    assert res2.loops_used == 1
    assert "error" in res2.tools_called[0]["result"]


def test_integration_real_tools_and_calculations_with_mocked_db(monkeypatch) -> None:
    inv_df = pd.DataFrame(
        [
            {
                "item_id": "FOODS_1_018",
                "store_id": "CA_1",
                "supplier_id": 1,
                "snapshot_date": pd.Timestamp("2016-04-24"),
                "current_stock": 16,
                "reserved_stock": 0,
                "incoming_stock": 0,
                "supplier_lead_time_days": 2,
                "safety_stock": 17,
                "unit_cost": 0.65,
                "supplier_min_order_qty": 6,
                "is_synthetic": True,
            }
        ]
    )
    fc_df = pd.DataFrame(
        {
            "item_id": ["FOODS_1_018"] * 28,
            "store_id": ["CA_1"] * 28,
            "forecast_date": pd.date_range("2016-04-25", periods=28, freq="D"),
            "model_name": ["lightgbm"] * 28,
            "predicted_demand": [9.0] * 28,
        }
    )

    monkeypatch.setattr(tools.queries, "get_inventory", lambda item_id=None, store_id="CA_1": inv_df)
    monkeypatch.setattr(tools.queries, "get_latest_forecasts", lambda item_id=None, store_id="CA_1", model_name=None: fc_df)
    monkeypatch.setattr(tools.queries, "save_recommendation", lambda *a, **kw: None)
    monkeypatch.setattr(tools.forecast_service, "get_model_metrics", lambda: {"best_model": "lightgbm"})

    direct = tools.calculate_reorder_quantity("FOODS_1_018")

    # 1. Normal chat matches direct tool calculation
    calls = {"n": 0}

    class _OnceModels:
        def generate_content(self, **kwargs):
            calls["n"] += 1
            return _fc_resp("calculate_reorder_quantity", {"item_id": "FOODS_1_018"}) if calls["n"] == 1 else _text_resp("Order 24 units.")

    ag = agent_mod.InventoryAgent(client=SimpleNamespace(models=_OnceModels()), model="gemini-2.5-flash", max_loops=5)
    res = ag.chat("How much should I reorder for FOODS_1_018?")
    assert res.termination_reason == "completed"
    assert res.tools_called[0]["result"]["recommended_order_qty"] == direct["recommended_order_qty"]

    # 2. max_loops=1 where mock keeps requesting tools preserves real tool result
    class _LoopModels:
        def generate_content(self, **kwargs):
            cfg = kwargs.get("config")
            if getattr(cfg, "tools", None):
                return _fc_resp("calculate_reorder_quantity", {"item_id": "FOODS_1_018"})
            return _text_resp(f"Partial: order {direct['recommended_order_qty']} units.")

    ag_lim = agent_mod.InventoryAgent(client=SimpleNamespace(models=_LoopModels()), model="gemini-2.5-flash", max_loops=1)
    res_lim = ag_lim.chat("How much should I reorder for FOODS_1_018?")
    assert res_lim.termination_reason == "max_loops_reached"
    assert res_lim.loops_used == 1
    assert res_lim.tools_called[0]["result"]["recommended_order_qty"] == direct["recommended_order_qty"]
