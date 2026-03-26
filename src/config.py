"""Central configuration for the agentic-RAG pipeline.

All environment-sensitive values (API keys, paths) are loaded from
environment variables with sane defaults for local development.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Target companies
# ---------------------------------------------------------------------------
TICKERS: list[str] = ["AAPL", "AMZN", "GOOG", "NFLX", "META"]

# ---------------------------------------------------------------------------
# DuckDB
# ---------------------------------------------------------------------------
DUCKDB_DIR: Path = PROJECT_ROOT / "data" / "duckdb"
DUCKDB_PATH: Path = DUCKDB_DIR / "financials.duckdb"

# ---------------------------------------------------------------------------
# EDGAR ingestion (used in Step 2)
# ---------------------------------------------------------------------------
EDGAR_IDENTITY: str = os.getenv(
    "EDGAR_IDENTITY",
    "agentic-rag dev@example.com",  # SEC requires a valid identity string
)
EDGAR_YEARS_ANNUAL: int = int(os.getenv("EDGAR_YEARS_ANNUAL", "5"))
EDGAR_QUARTERS_RECENT: int = int(os.getenv("EDGAR_QUARTERS_RECENT", "8"))

# ---------------------------------------------------------------------------
# Anthropic / Claude (used in Steps 4-6)
# ---------------------------------------------------------------------------
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
