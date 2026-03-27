from __future__ import annotations

import datetime
import logging
import re
from typing import Any

from mcp.server.fastmcp import FastMCP

from agentic_rag.config import DUCKDB_PATH
from agentic_rag.ingestion.embedder import Embedder
from agentic_rag.storage.duckdb_store import DuckDBStore
from agentic_rag.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)
mcp = FastMCP("agentic-rag-tools")

# Lazy singletons
_db_store: DuckDBStore | None = None
_vector_store: VectorStore | None = None
_embedder: Embedder | None = None


def _get_db() -> DuckDBStore:
    global _db_store
    if _db_store is None:
        _db_store = DuckDBStore(DUCKDB_PATH)
    return _db_store


def _get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store


def _get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


def _serialize(obj: Any) -> Any:
    """Recursively convert non-JSON-serializable values to safe types.

    Converts datetime.date and datetime.datetime to ISO 8601 strings.
    Operates on dicts and lists recursively.
    """
    if isinstance(obj, (datetime.date, datetime.datetime)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize(item) for item in obj]
    return obj


# Patterns that are dangerous even inside a SELECT.
# Block comment (/* */) obfuscation is NOT blocked — accepted risk because:
# (1) LLM-generated SQL is not adversarial, (2) block comments appear in
# legitimate CTEs and are not a meaningful attack vector here.
_BLOCKED_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bcopy\b", re.IGNORECASE),
    re.compile(r"\bpragma\b", re.IGNORECASE),
    re.compile(r"\binformation_schema\b", re.IGNORECASE),
    re.compile(r"\bpg_\w+", re.IGNORECASE),           # Postgres-style system tables
    re.compile(r"\bduckdb_\w+\s*\(", re.IGNORECASE),  # DuckDB introspection functions
    re.compile(r"\bread_\w+\s*\(", re.IGNORECASE),    # DuckDB file-reading TVFs
    re.compile(r"\bglob\s*\(", re.IGNORECASE),        # DuckDB GLOB() function
    re.compile(r"--"),                                  # SQL line comments
    re.compile(r";"),                                   # multi-statement separator
    re.compile(r"\bexec\b", re.IGNORECASE),
    re.compile(r"\bexecute\b", re.IGNORECASE),
]

_MAX_SQL_LENGTH = 4000
_MAX_ROWS_RETURNED = 500


def _validate_sql(sql: str) -> str:
    """Validate a SQL string for safe execution.

    Returns the stripped SQL or raises ValueError.
    """
    sql = sql.strip()
    if not sql:
        raise ValueError("SQL query is empty.")
    if len(sql) > _MAX_SQL_LENGTH:
        raise ValueError(f"SQL query exceeds maximum length of {_MAX_SQL_LENGTH} characters.")
    first_token = sql.upper().split()[0]
    if first_token not in ("SELECT", "WITH"):
        raise ValueError(
            f"Only SELECT or WITH queries are allowed. Got: {first_token!r}."
        )
    for pattern in _BLOCKED_PATTERNS:
        if pattern.search(sql):
            raise ValueError(
                f"Query contains a disallowed keyword or pattern: {pattern.pattern!r}"
            )
    return sql


@mcp.tool()
def query_financials(sql: str) -> dict:
    """Execute a read-only SQL SELECT query against the DuckDB financial database.

    Use this tool to answer quantitative questions about financial metrics.
    The database has three tables:
    - companies(cik, ticker, company_name)
    - filings(filing_id, cik, filing_type, period_end_date, fiscal_year,
              fiscal_quarter, filed_date)
    - financial_metrics(metric_id, filing_id, cik, statement_type, metric_name,
                        xbrl_tag, value, unit, period_start_date, period_end_date,
                        is_quarterly, segment_name)

    Canonical metric names: revenue, cost_of_revenue, gross_profit,
    operating_income, net_income, basic_eps, diluted_eps, total_assets,
    total_liabilities, total_equity, cash, total_debt, operating_cash_flow,
    capex, free_cash_flow.

    Use segment_name = '' to get consolidated totals. Call list_available_metrics
    first to verify what data exists before writing complex queries.

    Only SELECT and WITH (CTE) statements are accepted. Results are capped at 500 rows.

    Args:
        sql: A valid DuckDB SQL SELECT or WITH query.

    Returns:
        A dict with 'rows' (list of dicts), 'row_count' (int),
        and optionally 'error' (str).
    """
    try:
        validated_sql = _validate_sql(sql)
        capped_sql = f"SELECT * FROM ({validated_sql}) _q LIMIT {_MAX_ROWS_RETURNED}"
        rows = _get_db().query_financials(capped_sql)
        return _serialize({"rows": rows, "row_count": len(rows)})
    except ValueError as exc:
        return {"rows": [], "row_count": 0, "error": str(exc)}
    except Exception as exc:
        logger.error("query_financials failed: %s", exc)
        return {"rows": [], "row_count": 0, "error": f"Query execution error: {exc}"}


@mcp.tool()
def search_filings(
    query: str,
    ticker: str | None = None,
    filing_type: str | None = None,
    fiscal_year: int | None = None,
    section_type: str | None = None,
    n_results: int = 5,
) -> dict:
    """Search SEC filing narrative text using semantic similarity.

    Use this tool to find qualitative information from 10-K and 10-Q filings:
    risk factors, management discussion, business descriptions, and
    forward-looking statements.

    Args:
        query: Natural language search query.
        ticker: Optional company ticker filter (e.g., 'AAPL'). Case-insensitive.
        filing_type: Optional filing type filter: '10-K' or '10-Q'.
        fiscal_year: Optional fiscal year filter (e.g., 2024).
        section_type: Optional section filter (e.g., 'risk_factors', 'mda', 'business').
        n_results: Number of results to return (clamped to 1-20, default 5).

    Returns:
        A dict with 'results' (list of chunk dicts) and 'count'.
        Each result has: text, distance, company_ticker, filing_type,
        fiscal_year, fiscal_quarter, section_type, filing_date, chunk_id.
    """
    n_results = max(1, min(n_results, 20))

    conditions: list[dict] = []
    if ticker:
        conditions.append({"company_ticker": {"$eq": ticker.upper()}})
    if filing_type:
        if filing_type not in ("10-K", "10-Q"):
            return {
                "results": [], "count": 0,
                "error": f"Invalid filing_type: {filing_type!r}. Must be '10-K' or '10-Q'.",
            }
        conditions.append({"filing_type": {"$eq": filing_type}})
    if fiscal_year is not None:
        conditions.append({"fiscal_year": {"$eq": fiscal_year}})
    if section_type:
        conditions.append({"section_type": {"$eq": section_type}})

    filters: dict | None = None
    if len(conditions) == 1:
        filters = conditions[0]
    elif len(conditions) > 1:
        filters = {"$and": conditions}

    try:
        embeddings = _get_embedder().embed_texts([query])
        query_embedding = embeddings[0]
        results = _get_vector_store().search(
            query_embedding=query_embedding,
            n_results=n_results,
            filters=filters,
        )
        clean_results = [
            {k: v for k, v in r.items() if k not in ("chunk_index", "total_chunks")}
            for r in results
        ]
        return _serialize({"results": clean_results, "count": len(clean_results)})
    except Exception as exc:
        logger.error("search_filings failed: %s", exc)
        return {"results": [], "count": 0, "error": f"Search error: {exc}"}


@mcp.tool()
def get_company_info(identifier: str) -> dict:
    """Look up company metadata by ticker symbol or CIK.

    Args:
        identifier: Ticker symbol (e.g., 'AAPL', case-insensitive) or
                    CIK as a numeric string — any length, zero-padded to 10
                    digits (e.g., '320193' -> '0000320193').

    Returns:
        A dict with cik, ticker, company_name. Or {'error': ...} if not found.
    """
    db = _get_db()
    stripped = identifier.strip()
    if stripped.isdigit():
        company = db.get_company(stripped.zfill(10))
    else:
        company = db.get_company_by_ticker(stripped.upper())

    if company is None:
        return {"error": f"Company not found for identifier: {stripped!r}"}
    return _serialize(company)


@mcp.tool()
def list_available_metrics(ticker: str) -> dict:
    """List all financial metrics available for a company in the database.

    Call this before query_financials to understand what data exists — which
    metrics, their date ranges, and data point counts.

    Args:
        ticker: Company ticker symbol (e.g., 'AAPL'). Case-insensitive.

    Returns:
        A dict with 'company' info, 'metrics' list, and 'metric_count'.
        Each metric has: metric_name, unit, statement_type, data_points,
        earliest (ISO date string), latest (ISO date string).
        Returns {'error': ...} if the company is not found.
    """
    db = _get_db()
    company = db.get_company_by_ticker(ticker.strip().upper())
    if company is None:
        return {"error": f"Company not found for ticker: {ticker!r}"}

    metrics = db.get_available_metrics(company["cik"])
    return _serialize({
        "company": company,
        "metrics": metrics,
        "metric_count": len(metrics),
    })
