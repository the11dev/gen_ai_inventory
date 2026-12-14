"""Project configuration, paths, constants, and environment helpers."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project directories
ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DATA_DIR: Path = ROOT / "raw_data"
EXPORTS_DIR: Path = ROOT / "artifacts" / "data_exports"
MODELS_DIR: Path = ROOT / "artifacts" / "models"

# Load environment variables from .env if present (does not fail if missing)
load_dotenv(ROOT / ".env")

# Reproducibility & dataset subset settings
RANDOM_SEED: int = 42
STORE_ID: str = "CA_1"
CATEGORY: str = "FOODS"
TOP_N_ITEMS: int = 50

# Inventory risk thresholds
OVERSTOCK_COVER_DAYS: float = 45.0
HIGH_STOCKOUT_RATIO: float = 0.5
DEFAULT_GEMINI_MODEL: str = "gemini-2.5-flash"

# Agent tool-calling loop limits
DEFAULT_AGENT_MAX_LOOPS: int = 5
AGENT_MIN_LOOPS: int = 1
AGENT_HARD_CAP_LOOPS: int = 10


def _get_required_env(var_name: str, description: str) -> str:
    """Return a non-empty environment variable or raise a clear error."""
    value = os.getenv(var_name, "").strip()
    if not value:
        raise RuntimeError(
            f"Missing required environment variable '{var_name}' ({description}). "
            f"Copy .env.example to .env and set {var_name}."
        )
    return value


def get_database_url() -> str:
    """Return the Supabase PostgreSQL Session Pooler connection string."""
    return _get_required_env(
        "DATABASE_URL",
        "Supabase PostgreSQL Session Pooler connection string",
    )


def get_gemini_api_key() -> str:
    """Return the Google Gemini API key."""
    return _get_required_env(
        "GEMINI_API_KEY",
        "Google Gemini API key",
    )


def get_gemini_model() -> str:
    """Return configured Gemini model name, defaulting to gemini-2.5-flash."""
    return os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL


def get_agent_max_loops() -> tuple[int, str | None]:
    """Read AGENT_MAX_TOOL_LOOPS from env, falling back to DEFAULT_AGENT_MAX_LOOPS on invalid values."""
    raw = os.getenv("AGENT_MAX_TOOL_LOOPS")
    if raw is None or not raw.strip():
        return DEFAULT_AGENT_MAX_LOOPS, None
    cleaned = raw.strip()
    try:
        val = int(cleaned)
    except ValueError:
        return (
            DEFAULT_AGENT_MAX_LOOPS,
            f"Invalid AGENT_MAX_TOOL_LOOPS='{cleaned}' (must be an integer); using default {DEFAULT_AGENT_MAX_LOOPS}.",
        )
    if val < AGENT_MIN_LOOPS or val > AGENT_HARD_CAP_LOOPS:
        return (
            DEFAULT_AGENT_MAX_LOOPS,
            f"AGENT_MAX_TOOL_LOOPS={val} out of range [{AGENT_MIN_LOOPS}, {AGENT_HARD_CAP_LOOPS}]; using default {DEFAULT_AGENT_MAX_LOOPS}.",
        )
    return val, None
