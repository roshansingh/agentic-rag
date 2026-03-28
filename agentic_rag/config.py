"""Central configuration for the agentic-RAG pipeline.

All environment-sensitive values (API keys, paths) are loaded from
environment variables with sane defaults for local development.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from project root before reading any env vars
load_dotenv(PROJECT_ROOT / ".env")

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

# ---------------------------------------------------------------------------
# ChromaDB
# ---------------------------------------------------------------------------
CHROMA_DIR: Path = PROJECT_ROOT / "data" / "chroma"

# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
VOYAGE_API_KEY: str = os.getenv("VOYAGE_API_KEY", "")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

# Preferred model: "voyage" or "openai". Auto-detected from available keys.
# voyageai is broken on Python 3.14+ (Pydantic v1 incompatibility), so default to openai.
def _default_embedding_provider() -> str:
    explicit = os.getenv("EMBEDDING_PROVIDER")
    if explicit:
        return explicit
    if sys.version_info >= (3, 14):
        return "openai"
    return "voyage" if os.getenv("VOYAGE_API_KEY") else "openai"


EMBEDDING_PROVIDER: str = _default_embedding_provider()
VOYAGE_MODEL: str = "voyage-finance-2"
OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-large"
EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_TARGET_TOKENS: int = int(os.getenv("CHUNK_TARGET_TOKENS", "750"))
CHUNK_OVERLAP_TOKENS: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "150"))
TIKTOKEN_ENCODING: str = "cl100k_base"

# ---------------------------------------------------------------------------
# Agent models (Step 5)
# ---------------------------------------------------------------------------
ORCHESTRATOR_MODEL: str = os.getenv("ORCHESTRATOR_MODEL", "opus")
SYNTHESIS_MODEL: str = os.getenv("SYNTHESIS_MODEL", "opus")
VERIFICATION_MODEL: str = os.getenv("VERIFICATION_MODEL", "sonnet")
SQL_AGENT_MODEL: str = os.getenv("SQL_AGENT_MODEL", "sonnet")
RETRIEVAL_AGENT_MODEL: str = os.getenv("RETRIEVAL_AGENT_MODEL", "sonnet")
DECOMPOSER_MODEL: str = os.getenv("DECOMPOSER_MODEL", "sonnet")
ROUTER_MODEL: str = os.getenv("ROUTER_MODEL", "haiku")

MCP_SERVER_NAME: str = "rag_tools"
MCP_SERVER_COMMAND: list[str] = ["uv", "run", "agentic-rag-mcp"]
