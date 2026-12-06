"""Tests for src.config module."""

from pathlib import Path

import pytest

from src import config


def test_project_paths() -> None:
    expected_root = Path(__file__).resolve().parent.parent
    assert config.ROOT == expected_root
    assert config.RAW_DATA_DIR == expected_root / "raw_data"
    assert config.EXPORTS_DIR == expected_root / "artifacts" / "data_exports"
    assert config.MODELS_DIR == expected_root / "artifacts" / "models"


def test_constants() -> None:
    assert config.RANDOM_SEED == 42
    assert config.STORE_ID == "CA_1"
    assert config.CATEGORY == "FOODS"
    assert config.TOP_N_ITEMS == 50


def test_env_helpers_raise_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        config.get_database_url()

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        config.get_gemini_api_key()


def test_env_helpers_return_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/db")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")

    assert config.get_database_url() == "postgresql://user:pass@localhost:5432/db"
    assert config.get_gemini_api_key() == "test-key-123"
