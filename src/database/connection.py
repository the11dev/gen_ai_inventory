"""Database connection management for Supabase PostgreSQL via SQLAlchemy."""

import re
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from src.config import get_database_url


def _normalize_database_url(url: str) -> str:
    """Convert postgresql:// URLs to postgresql+psycopg2:// for SQLAlchemy."""
    if url.startswith("postgresql://"):
        return "postgresql+psycopg2://" + url[len("postgresql://") :]
    return url


def _redact_url_passwords(message: str) -> str:
    """Redact credentials in any connection URL that might appear in an error."""
    return re.sub(r"(postgresql(?:\+\w+)?://[^:]+:)[^@]+(@)", r"\1***\2", message)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return a cached SQLAlchemy Engine configured for Supabase PostgreSQL."""
    db_url = _normalize_database_url(get_database_url())
    return create_engine(db_url, pool_pre_ping=True)


def test_connection() -> bool:
    """Run SELECT 1 against the database and return True on success, False on failure."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1")).scalar()
        return result == 1
    except RuntimeError as exc:
        print(f"Database configuration error: {exc}")
        return False
    except SQLAlchemyError as exc:
        safe_msg = _redact_url_passwords(str(exc))
        print(f"Database connection failed: {safe_msg}")
        return False
    except Exception as exc:
        safe_msg = _redact_url_passwords(str(exc))
        print(f"Unexpected database connection error: {safe_msg}")
        return False
