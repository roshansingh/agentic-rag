# Step 4: MCP Tools Layer

**Status:** Approved (2 planning iterations)
**Planned:** 2026-03-26

Bridge between agent reasoning and the two data stores (DuckDB + ChromaDB).
Exposes four tools as a FastMCP stdio server.

---

## Files Changed

| File | Action |
|---|---|
| `pyproject.toml` | Add `mcp>=1.26` dependency + `[project.scripts]` entry |
| `agentic_rag/agents/__init__.py` | Create (empty package marker) |
| `agentic_rag/agents/tools.py` | Create — FastMCP instance + 4 tool implementations |
| `agentic_rag/agents/server.py` | Create — stdio MCP server entry point |
| `tests/test_tools.py` | Create — 22 unit + integration tests |

---

## Phase 1 — Package Scaffolding

### `pyproject.toml` changes

```toml
dependencies = [
    "chromadb>=1.0",
    "duckdb>=1.1,<2.0",
    "mcp>=1.26",
    "python-dotenv>=1.0",
    "edgartools>=3.0",
    "openai>=1.0",
    "tiktoken>=0.7",
    "voyageai>=0.3",
]

[project.scripts]
agentic-rag-mcp = "agentic_rag.agents.server:main"
```

After editing: `uv sync`

---

## Phase 2 — Tool Implementations (`agentic_rag/agents/tools.py`)

### Module structure

```python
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

# Lazy singletons (see Store Lifecycle section)
_db_store: DuckDBStore | None = None
_vector_store: VectorStore | None = None
_embedder: Embedder | None = None
```

### Store lifecycle — lazy singletons

All three stores are initialized on first use via module-level singletons. This keeps
the module importable without side effects (critical for testing) and avoids
re-initializing ChromaDB's HNSW index on every tool call.

```python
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
```

### Serialization helper

`DuckDBStore._fetch_dicts()` returns `datetime.date` objects for DATE columns
(e.g. `earliest`, `latest` from `get_available_metrics`). FastMCP serializes
return values to JSON and will raise `TypeError` on bare `datetime.date`.
Apply `_serialize()` at every tool return boundary.

```python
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
```

### SQL validation

```python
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
```

### Tool 1: `query_financials`

Row cap: wraps the agent's query in a subquery with `LIMIT 500`. If the agent's
own query has a smaller LIMIT (e.g., `LIMIT 10`), the inner limit wins — the
cap is a ceiling against unbounded result sets, not a forced truncation.

```python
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
```

### Tool 2: `search_filings`

ChromaDB filter construction: single condition uses a flat dict; two or more
conditions use `{"$and": [...]}`. This matches ChromaDB's required format.
ChromaDB metadata values are strings/ints/floats (never datetime.date),
so `_serialize()` is applied for safety but will not change these values.

```python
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
```

### Tool 3: `get_company_info`

CIK detection: if `identifier.strip()` passes `str.isdigit()`, treat as CIK
and zero-pad to 10 digits. Otherwise treat as ticker (uppercased). A purely
numeric string that maps to a non-existent CIK returns `{"error": ...}`.

```python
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
```

### Tool 4: `list_available_metrics`

```python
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
```

---

## Phase 3 — MCP Server Entry Point (`agentic_rag/agents/server.py`)

```python
"""MCP server entry point for the agentic-RAG tools.

Run via installed script (preferred):
    uv run agentic-rag-mcp

Or directly:
    uv run python -m agentic_rag.agents.server

The server speaks stdio MCP protocol. In Step 5, the anthropic SDK agent
spawns this process as a subprocess and communicates over its stdin/stdout.

Four tools exposed:
    - query_financials
    - search_filings
    - get_company_info
    - list_available_metrics
"""

from agentic_rag.agents.tools import mcp


def main() -> None:
    """Start the MCP server over stdio transport."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
```

---

## Phase 4 — Tests (`tests/test_tools.py`)

22 test cases. Strategy:
- `_serialize` and `_validate_sql`: pure unit tests, no dependencies
- `get_company_info`, `list_available_metrics`, `query_financials`: real temp DuckDB
  via `tmp_path` fixture (no mocks needed for storage)
- `search_filings`: mock `Embedder` and `VectorStore` (avoids API calls)

Note: create `tests/` directory if it does not exist. No `__init__.py` needed —
pytest discovers test files by rootdir convention.

Key cases:
- `_serialize`: date, nested dict, list
- `_validate_sql`: SELECT ok, WITH ok, INSERT rejected, semicolon rejected,
  COPY rejected, information_schema rejected, duckdb_tables() rejected,
  read_csv() rejected, line comment rejected, empty rejected, too-long rejected
- `get_company_info`: by ticker, by lowercase ticker, by unpadded CIK, not found
- `list_available_metrics`: populated company (date fields are strings), missing company
- `query_financials`: valid query, semicolon injection, information_schema injection, row structure
- `search_filings`: no filters (filters=None), single filter (flat dict), multi-filter ($and),
  invalid filing_type (error returned, search not called), n_results clamped to 20

See full test code in the Implementation Results section after Step 4 is built.

---

## Phase 5 — Risks and Trade-offs

| Risk | Severity | Mitigation |
|---|---|---|
| SQL injection through creative SELECT | Medium | 11-pattern blocklist; DuckDB is file-backed (future: open with `read_only=True`) |
| `/* */` block comment obfuscation | Low | Accepted: LLM-generated SQL is not adversarial; legitimate CTEs use block comments |
| Embedder cold-start latency (~200ms first call) | Low | Lazy singleton — paid once per server process lifetime |
| ChromaDB single vs. multi-condition filter | Medium | Explicit branching: 1 condition = flat dict, 2+ = `$and` |
| DuckDB connection thread-safety | Low-Medium | FastMCP stdio is single-threaded; documented assumption |
| `datetime.date` JSON serialization | High (if missed) | `_serialize()` applied at all tool return boundaries; tested |
| CIK detection ambiguity | Low | `str.isdigit()` only — unambiguous, handles any-length numeric strings |
| Row cap with nested LIMIT | Low | Outer 500-row cap is a ceiling; agent's own LIMIT applies first |

---

## Step 5 Integration Note

In Step 5, the `anthropic` Python SDK (v0.86+) will connect to this MCP server
by spawning it as a subprocess over stdio. The server command will be:

```python
# Step 5 pseudo-code (for reference)
import anthropic
client = anthropic.Anthropic()
# MCP server spawned as: uv run agentic-rag-mcp
```

The stdio transport choice is specifically made for this subprocess pattern.
No networking configuration is required.
