# Step 1: DuckDB Schema + Storage Layer

**Status: APPROVED after 1 review iteration**

---

## Situation Assessment

The project has a meaningful head start. The following already exist and are correct:

- **`src/storage/schema.sql`** — complete 3-table DDL (`companies`, `filings`, `financial_metrics`) with all indexes and `NULLS NOT DISTINCT` deduplication on the metrics natural key. Consistent with the converged architecture debate at `debates/1-agentic-rag-architecture.md`.
- **`src/storage/duckdb_store.py`** — `DuckDBStore` class with `upsert_company`, `upsert_filing`, `upsert_metric`, `insert_metrics_batch`, `get_metrics`, `get_available_metrics`.
- **Directory structure** — `src/`, `src/storage/`, `tests/`, `data/duckdb/` all exist with `__init__.py` files.

**What remains to be done (6 deliverables):**

| # | Item | File | Status |
|---|------|------|--------|
| 1 | Add `duckdb` + dev dependencies | `pyproject.toml` | Missing |
| 2 | Create settings/config module | `src/config.py` | Missing |
| 3 | Add SQL Agent documentation header | `src/storage/schema.sql` | Partial (no comment block) |
| 4 | Add two missing methods | `src/storage/duckdb_store.py` | Partial |
| 5 | Write test suite | `tests/test_duckdb_store.py` | Missing |
| 6 | Add public exports | `src/storage/__init__.py` | Missing |

---

## Deliverable 1: `pyproject.toml`

```toml
[project]
name = "agentic-rag"
version = "0.1.0"
description = "Agentic RAG system for SEC EDGAR financial filings"
readme = "README.md"
requires-python = ">=3.14"
dependencies = [
    "duckdb>=1.1,<2.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "ruff>=0.9",
]

[tool.ruff]
target-version = "py314"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "W", "I", "UP", "B", "SIM"]

[tool.ruff.format]
quote-style = "double"
```

**Why `>=1.1,<2.0`:** DuckDB does not follow SemVer strictly — major version bumps can introduce breaking behavioral changes. The upper bound prevents unvetted upgrades in CI. `1.1` is the minimum because it ships `RETURNING` on `INSERT...ON CONFLICT` and `NULLS NOT DISTINCT` index syntax, both of which are used in `schema.sql` and `duckdb_store.py`.

**Why `[project.optional-dependencies] dev`:** `pytest` and `ruff` are required for testing and linting. Without this, `uv run pytest` / `uv run ruff` will fail in a fresh clone. Install with `uv sync --extra dev` or `pip install -e ".[dev]"`.

**Ruff rule sets:** `E`/`F`/`W` (pyflakes + pycodestyle basics), `I` (isort-compatible import sorting), `UP` (pyupgrade — modernize syntax), `B` (bugbear — common pitfalls), `SIM` (simplify — unnecessary complexity).

---

## Deliverable 2: `src/config.py`

```python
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
```

`DUCKDB_PATH` is the single source of truth for the database file location. All downstream consumers — `DuckDBStore`, MCP tools (Step 4), and the SQL Agent (Step 5) — import this constant.

---

## Deliverable 3: `src/storage/schema.sql` — Documentation Header

Prepend this block to the existing DDL. It makes no semantic change to the schema — it exists so the SQL Agent's system prompt can include the full schema context inline without re-querying the database.

```sql
-- =============================================================================
-- DuckDB schema for SEC EDGAR financial data
-- 3-table design per converged architecture debate (debates/1-agentic-rag-architecture.md)
-- per_share_data and segments tables deferred to post-v1 (nullable segment_name handles v1)
--
-- TABLE SUMMARY (for SQL Agent context injection in Step 5):
--
--   companies         - one row per company
--                       cik VARCHAR PK (10-digit zero-padded, e.g. '0000320193')
--                       ticker VARCHAR (e.g. 'AAPL')
--                       company_name VARCHAR
--
--   filings           - one row per SEC filing
--                       filing_id VARCHAR PK (UUID)
--                       cik VARCHAR FK -> companies
--                       filing_type VARCHAR ('10-K' or '10-Q')
--                       period_end_date DATE
--                       fiscal_year INTEGER
--                       fiscal_quarter INTEGER (NULL for annual 10-K)
--                       filed_date DATE
--
--   financial_metrics - one row per metric per filing (largest table)
--                       metric_id VARCHAR PK (UUID)
--                       filing_id VARCHAR FK -> filings
--                       cik VARCHAR FK -> companies
--                       statement_type VARCHAR ('income_statement' | 'balance_sheet' | 'cash_flow')
--                       metric_name VARCHAR (canonical name, see below)
--                       xbrl_tag VARCHAR (e.g. 'us-gaap:Revenues'; NULL if unmapped)
--                       value DOUBLE (USD absolute values, e.g. 394300000000 for $394.3B)
--                       unit VARCHAR ('USD' | 'USD/share' | 'shares')
--                       period_start_date DATE (NULL for balance sheet point-in-time)
--                       period_end_date DATE
--                       is_quarterly BOOLEAN (TRUE = single quarter; FALSE = TTM/annual)
--                       segment_name VARCHAR (NULL = consolidated total)
--
-- CANONICAL METRIC NAMES:
--   income_statement:  revenue, cost_of_revenue, gross_profit, operating_income,
--                      net_income, basic_eps, diluted_eps
--   balance_sheet:     total_assets, total_liabilities, total_equity, cash, total_debt
--   cash_flow:         operating_cash_flow, capex, free_cash_flow
--
-- COMMON QUERY PATTERNS:
--   Latest annual value:
--     SELECT fm.value FROM financial_metrics fm
--     JOIN filings f ON fm.filing_id = f.filing_id
--     JOIN companies c ON c.cik = fm.cik
--     WHERE c.ticker = 'AAPL' AND f.filing_type = '10-K'
--       AND fm.metric_name = 'revenue' AND fm.segment_name IS NULL
--     ORDER BY f.period_end_date DESC LIMIT 1
--
--   YoY growth (window function):
--     SELECT fiscal_year, value,
--            LAG(value) OVER (PARTITION BY cik, metric_name ORDER BY period_end_date) AS prev_value
--     FROM financial_metrics JOIN filings USING (filing_id)
--     WHERE metric_name = 'revenue' AND filing_type = '10-K'
--
--   Cross-company margin comparison:
--     SELECT c.ticker, f.fiscal_year,
--            gross_profit.value / revenue.value AS gross_margin
--     FROM filings f
--     JOIN companies c ON c.cik = f.cik
--     JOIN financial_metrics gross_profit ON gross_profit.filing_id = f.filing_id
--       AND gross_profit.metric_name = 'gross_profit'
--     JOIN financial_metrics revenue ON revenue.filing_id = f.filing_id
--       AND revenue.metric_name = 'revenue'
--     WHERE f.filing_type = '10-K'
-- =============================================================================
```

---

## Deliverable 4: `src/storage/duckdb_store.py` — Two New Methods

### Method 1: `query_financials`

Raw SQL execution for the MCP tool in Step 4.

```python
def query_financials(self, sql: str) -> list[dict[str, Any]]:
    """Execute a read-only SQL query against the financial database.

    This is the primary interface for the query_financials MCP tool (Step 4)
    and the SQL Agent (Step 5). Only SELECT statements and CTEs starting with
    WITH are permitted.

    Args:
        sql: A DuckDB-compatible read query. Must start with SELECT or WITH.
             DDL (CREATE/DROP/ALTER) and DML (INSERT/UPDATE/DELETE) are rejected.

    Returns:
        List of row dicts. Column names match exactly what is in the query.

    Raises:
        ValueError: If the SQL does not start with SELECT or WITH.
        duckdb.Error: If the query fails at the database level.

    Note:
        The SELECT/WITH check is a lightweight safety guard. The MCP tool layer
        (Step 4) is responsible for deeper validation (e.g., disallowing COPY,
        preventing access to system tables). Do not rely on this check alone
        in adversarial settings.
    """
    first_token = sql.strip().upper().split()[0] if sql.strip() else ""
    if first_token not in ("SELECT", "WITH"):
        raise ValueError(
            f"Only SELECT/WITH queries are allowed. Got first token: {first_token!r}"
        )
    return self._fetch_dicts(sql)
```

### Method 2: `get_filing`

Lookup by filing_id for Step 2 idempotency and Step 6 verification.

```python
def get_filing(self, filing_id: str) -> dict[str, Any] | None:
    """Return a single filing by filing_id, or None if not found.

    Args:
        filing_id: UUID assigned at ingestion time.

    Returns:
        Dict with keys: filing_id, cik, filing_type, period_end_date,
        fiscal_year, fiscal_quarter, filed_date. Or None if not found.
    """
    rows = self._fetch_dicts(
        """
        SELECT filing_id, cik, filing_type, period_end_date,
               fiscal_year, fiscal_quarter, filed_date
        FROM filings
        WHERE filing_id = ?
        """,
        [filing_id],
    )
    return rows[0] if rows else None
```

**Key fix vs. original plan:** The `query_financials` check now accepts `WITH` (CTE prefix) in addition to `SELECT` — the original `startswith("SELECT")` would have incorrectly rejected valid CTE queries. The check uses `split()[0]` to get the first whitespace-delimited token rather than `startswith`, which is more robust against leading whitespace after `.strip()`.

---

## Deliverable 5: `tests/test_duckdb_store.py`

**24 tests across 5 categories.** All use an in-memory `DuckDBStore(":memory:")` fixture — no files are created.

**Note on `":memory:"` compatibility:** `Path(":memory:").parent` evaluates to `Path(".")` (the current directory), so `mkdir(parents=True, exist_ok=True)` is effectively a no-op. No code change is required to support in-memory databases in tests.

**Note on import path:** Tests import `from src.storage.duckdb_store import DuckDBStore`. This works when `pytest` is run from the project root and the `src/` package has `__init__.py`.

**Ticker->CIK note for `get_available_metrics`:** The existing `get_available_metrics(cik)` method takes a CIK, not a ticker. The MCP `list_available_metrics` tool in Step 4 will need to call `get_company_by_ticker(ticker)` first to resolve the CIK, then call `get_available_metrics(cik)`. This is the correct separation — the store layer works in CIK-space; the MCP tool layer does the ticker->CIK translation. Tests should test the CIK-based interface directly.

```python
"""Tests for DuckDBStore - runs against an in-memory database.

Run with: pytest tests/test_duckdb_store.py -v
"""
from __future__ import annotations

import pytest
from src.storage.duckdb_store import DuckDBStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store() -> DuckDBStore:
    s = DuckDBStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def store_with_aapl(store: DuckDBStore) -> DuckDBStore:
    store.upsert_company(
        cik="0000320193", ticker="AAPL", company_name="Apple Inc."
    )
    return store


@pytest.fixture
def store_with_filing(store_with_aapl: DuckDBStore) -> tuple[DuckDBStore, str]:
    fid = store_with_aapl.upsert_filing(
        cik="0000320193",
        filing_type="10-K",
        period_end_date="2024-09-28",
        fiscal_year=2024,
        fiscal_quarter=None,
        filed_date="2024-11-01",
    )
    return store_with_aapl, fid


# ---------------------------------------------------------------------------
# Category 1: Schema initialization (2 tests)
# ---------------------------------------------------------------------------

def test_schema_creates_all_tables(store: DuckDBStore) -> None:
    result = store._fetch_dicts("SHOW TABLES")
    table_names = {row["name"] for row in result}
    assert {"companies", "filings", "financial_metrics"} <= table_names


def test_schema_idempotent(store: DuckDBStore) -> None:
    store._init_schema()


# ---------------------------------------------------------------------------
# Category 2: Company CRUD (7 tests)
# ---------------------------------------------------------------------------

def test_upsert_company_insert(store: DuckDBStore) -> None:
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    result = store.get_company("0000320193")
    assert result is not None
    assert result["ticker"] == "AAPL"
    assert result["company_name"] == "Apple Inc."


def test_upsert_company_update_keeps_one_row(store: DuckDBStore) -> None:
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc. (Updated)")
    rows = store._fetch_dicts(
        "SELECT COUNT(*) AS n FROM companies WHERE cik = '0000320193'"
    )
    assert rows[0]["n"] == 1
    assert store.get_company("0000320193")["company_name"] == "Apple Inc. (Updated)"


def test_upsert_company_update_ticker(store: DuckDBStore) -> None:
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    store.upsert_company(cik="0000320193", ticker="AAPL2", company_name="Apple Inc.")
    assert store.get_company("0000320193")["ticker"] == "AAPL2"


def test_get_company_by_ticker(store_with_aapl: DuckDBStore) -> None:
    result = store_with_aapl.get_company_by_ticker("aapl")  # tests case-insensitivity
    assert result is not None
    assert result["cik"] == "0000320193"


def test_get_company_missing_returns_none(store: DuckDBStore) -> None:
    assert store.get_company("0000000000") is None


def test_list_companies_sorted_by_ticker(store: DuckDBStore) -> None:
    store.upsert_company(cik="0001018724", ticker="AMZN", company_name="Amazon.com Inc.")
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    companies = store.list_companies()
    assert companies[0]["ticker"] == "AAPL"
    assert companies[1]["ticker"] == "AMZN"


def test_upsert_company_ticker_unique_index(store: DuckDBStore) -> None:
    store.upsert_company(cik="0000320193", ticker="AAPL", company_name="Apple Inc.")
    import duckdb
    with pytest.raises(duckdb.Error):
        store.upsert_company(cik="9999999999", ticker="AAPL", company_name="Fake Apple")


# ---------------------------------------------------------------------------
# Category 3: Filing CRUD (5 tests)
# ---------------------------------------------------------------------------

def test_upsert_filing_returns_id(store_with_aapl: DuckDBStore) -> None:
    fid = store_with_aapl.upsert_filing(
        cik="0000320193",
        filing_type="10-K",
        period_end_date="2024-09-28",
        fiscal_year=2024,
        fiscal_quarter=None,
        filed_date="2024-11-01",
    )
    assert isinstance(fid, str)
    assert len(fid) == 36  # UUID format


def test_upsert_filing_idempotent_returns_same_id(store_with_aapl: DuckDBStore) -> None:
    kwargs = dict(
        cik="0000320193",
        filing_type="10-K",
        period_end_date="2024-09-28",
        fiscal_year=2024,
        fiscal_quarter=None,
        filed_date="2024-11-01",
    )
    fid1 = store_with_aapl.upsert_filing(**kwargs)
    fid2 = store_with_aapl.upsert_filing(**kwargs)
    assert fid1 == fid2


def test_upsert_filing_updates_fiscal_year(store_with_aapl: DuckDBStore) -> None:
    kwargs = dict(
        cik="0000320193",
        filing_type="10-K",
        period_end_date="2024-09-28",
        fiscal_year=2024,
        fiscal_quarter=None,
        filed_date="2024-11-01",
    )
    store_with_aapl.upsert_filing(**kwargs)
    store_with_aapl.upsert_filing(**{**kwargs, "fiscal_year": 2025})
    rows = store_with_aapl._fetch_dicts(
        "SELECT fiscal_year FROM filings WHERE cik = '0000320193'"
    )
    assert rows[0]["fiscal_year"] == 2025


def test_get_filing_history_filters_by_type(store_with_aapl: DuckDBStore) -> None:
    store_with_aapl.upsert_filing(
        cik="0000320193", filing_type="10-K",
        period_end_date="2024-09-28", fiscal_year=2024, fiscal_quarter=None,
        filed_date="2024-11-01",
    )
    store_with_aapl.upsert_filing(
        cik="0000320193", filing_type="10-Q",
        period_end_date="2024-06-29", fiscal_year=2024, fiscal_quarter=3,
        filed_date="2024-08-02",
    )
    annual = store_with_aapl.get_filing_history("0000320193", filing_type="10-K")
    assert len(annual) == 1
    assert annual[0]["filing_type"] == "10-K"


def test_get_filing_by_id_and_missing(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    result = store.get_filing(fid)
    assert result is not None
    assert result["filing_id"] == fid
    assert store.get_filing("00000000-0000-0000-0000-000000000000") is None


# ---------------------------------------------------------------------------
# Category 4: Financial metrics (8 tests)
# ---------------------------------------------------------------------------

def test_upsert_metric_returns_id(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    mid = store.upsert_metric(
        filing_id=fid, cik="0000320193", statement_type="income_statement",
        metric_name="revenue", xbrl_tag="us-gaap:Revenues",
        value=391035000000.0, unit="USD",
        period_start_date="2023-10-01", period_end_date="2024-09-28",
        is_quarterly=False,
    )
    assert isinstance(mid, str) and len(mid) == 36


def test_upsert_metric_deduplicates_consolidated(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    kwargs = dict(
        filing_id=fid, cik="0000320193", statement_type="income_statement",
        metric_name="revenue", xbrl_tag=None,
        value=391035000000.0, unit="USD",
        period_start_date=None, period_end_date="2024-09-28",
        segment_name=None,
    )
    mid1 = store.upsert_metric(**kwargs)
    mid2 = store.upsert_metric(**{**kwargs, "value": 999.0})
    rows = store._fetch_dicts(
        "SELECT COUNT(*) AS n, MAX(value) AS v FROM financial_metrics WHERE filing_id = ?",
        [fid],
    )
    assert rows[0]["n"] == 1
    assert rows[0]["v"] == 999.0


def test_upsert_metric_deduplicates_named_segment(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    kwargs = dict(
        filing_id=fid, cik="0000320193", statement_type="income_statement",
        metric_name="revenue", xbrl_tag=None,
        value=100.0, unit="USD",
        period_start_date=None, period_end_date="2024-09-28",
        segment_name="Services",
    )
    store.upsert_metric(**kwargs)
    store.upsert_metric(**{**kwargs, "value": 200.0})
    rows = store._fetch_dicts(
        "SELECT COUNT(*) AS n FROM financial_metrics WHERE segment_name = 'Services'",
    )
    assert rows[0]["n"] == 1


def test_upsert_metric_consolidated_and_segment_coexist(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    base = dict(
        filing_id=fid, cik="0000320193", statement_type="income_statement",
        metric_name="revenue", xbrl_tag=None,
        unit="USD", period_start_date=None, period_end_date="2024-09-28",
    )
    store.upsert_metric(**base, value=391035000000.0, segment_name=None)
    store.upsert_metric(**base, value=96169000000.0, segment_name="Services")
    rows = store._fetch_dicts(
        "SELECT COUNT(*) AS n FROM financial_metrics WHERE filing_id = ?", [fid]
    )
    assert rows[0]["n"] == 2


def test_insert_metrics_batch_no_duplicates_on_rerun(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    batch = [
        dict(filing_id=fid, cik="0000320193", statement_type="income_statement",
             metric_name="revenue", value=391035000000.0, unit="USD",
             period_end_date="2024-09-28"),
        dict(filing_id=fid, cik="0000320193", statement_type="income_statement",
             metric_name="gross_profit", value=170782000000.0, unit="USD",
             period_end_date="2024-09-28"),
        dict(filing_id=fid, cik="0000320193", statement_type="income_statement",
             metric_name="net_income", value=93736000000.0, unit="USD",
             period_end_date="2024-09-28"),
    ]
    store.insert_metrics_batch(batch)
    store.insert_metrics_batch(batch)  # second run - should not duplicate
    rows = store._fetch_dicts(
        "SELECT COUNT(*) AS n FROM financial_metrics WHERE filing_id = ?", [fid]
    )
    assert rows[0]["n"] == 3


def test_get_metrics_filter_by_name(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    for name, val in [("revenue", 391035000000.0), ("net_income", 93736000000.0)]:
        store.upsert_metric(
            filing_id=fid, cik="0000320193", statement_type="income_statement",
            metric_name=name, xbrl_tag=None, value=val, unit="USD",
            period_start_date=None, period_end_date="2024-09-28",
        )
    results = store.get_metrics("0000320193", metric_names=["revenue"])
    assert len(results) == 1
    assert results[0]["metric_name"] == "revenue"


def test_get_metrics_date_range(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    store.upsert_metric(
        filing_id=fid, cik="0000320193", statement_type="income_statement",
        metric_name="revenue", xbrl_tag=None, value=391035000000.0, unit="USD",
        period_start_date=None, period_end_date="2024-09-28",
    )
    results = store.get_metrics("0000320193", start_date="2024-01-01", end_date="2024-12-31")
    assert len(results) == 1
    results = store.get_metrics("0000320193", start_date="2025-01-01")
    assert len(results) == 0


def test_get_available_metrics_summary(store_with_filing: tuple) -> None:
    store, fid = store_with_filing
    store.upsert_metric(
        filing_id=fid, cik="0000320193", statement_type="income_statement",
        metric_name="revenue", xbrl_tag=None, value=391035000000.0, unit="USD",
        period_start_date=None, period_end_date="2024-09-28",
    )
    summary = store.get_available_metrics("0000320193")
    assert len(summary) == 1
    assert summary[0]["metric_name"] == "revenue"
    assert summary[0]["data_points"] == 1
    assert str(summary[0]["earliest"]) == "2024-09-28"
    assert str(summary[0]["latest"]) == "2024-09-28"


# ---------------------------------------------------------------------------
# Category 5: query_financials safety (4 tests)
# ---------------------------------------------------------------------------

def test_query_financials_select_works(store_with_aapl: DuckDBStore) -> None:
    results = store_with_aapl.query_financials("SELECT ticker FROM companies")
    assert len(results) == 1
    assert results[0]["ticker"] == "AAPL"


def test_query_financials_with_cte_works(store_with_aapl: DuckDBStore) -> None:
    results = store_with_aapl.query_financials(
        "WITH c AS (SELECT ticker FROM companies) SELECT * FROM c"
    )
    assert results[0]["ticker"] == "AAPL"


def test_query_financials_rejects_insert(store: DuckDBStore) -> None:
    with pytest.raises(ValueError, match="SELECT/WITH"):
        store.query_financials("INSERT INTO companies VALUES ('x', 'X', 'X Corp')")


def test_query_financials_rejects_drop(store: DuckDBStore) -> None:
    with pytest.raises(ValueError, match="SELECT/WITH"):
        store.query_financials("DROP TABLE companies")
```

---

## Deliverable 6: `src/storage/__init__.py` — Public Exports

```python
from src.storage.duckdb_store import DuckDBStore

__all__ = ["DuckDBStore"]
```

This allows Step 4 (MCP tools) to import as `from src.storage import DuckDBStore`.

---

## Implementation Steps (Ordered)

| Step | Action | Command / File | Notes |
|------|--------|----------------|-------|
| 1 | Add dependencies to `pyproject.toml` | Edit file or `uv add "duckdb>=1.1,<2.0"` | Must be done first so `import duckdb` works |
| 2 | Create `src/config.py` | New file | No other files depend on it yet |
| 3 | Add comment block to `schema.sql` | Prepend to existing file | Purely additive; no semantic change |
| 4 | Add `query_financials` method to `duckdb_store.py` | After `insert_metrics_batch` | Accepts `SELECT` and `WITH` |
| 5 | Add `get_filing` method to `duckdb_store.py` | After `get_filing_history` | Simple lookup |
| 6 | Add export to `src/storage/__init__.py` | One line | Enables clean imports |
| 7 | Create `tests/test_duckdb_store.py` | New file with 24 tests | All use `:memory:` store |
| 8 | Lint and format | `uv run ruff check --fix . && uv run ruff format .` | Fix any lint/format issues before testing |
| 9 | Run tests | `uv run pytest tests/ -v` | Confirm all 24 pass before declaring done |

---

## Risks and Trade-offs

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| `RETURNING` + `NULLS NOT DISTINCT` requires DuckDB 1.1+ | Low (already pinned) | High | `pyproject.toml` upper bound `<2.0` prevents silent breakage |
| `query_financials` CTE bypass with `WITH` | Already handled | Medium | `split()[0]` check accepts `WITH`; deeper validation in Step 4 MCP layer |
| `sector` column absent from `companies` | Intentional | Low for v1 | `ALTER TABLE` when needed later |
| `per_share_data` / `segments` tables absent | Intentional (debate-converged) | Low for v1 | `unit` column + nullable `segment_name` handle v1 cases |
| `get_available_metrics` takes CIK, not ticker | By design | Low | MCP tool does ticker->CIK translation via `get_company_by_ticker` |
| DuckDB single-writer limitation | Real for production | Low for v1 | Not a concern for single-machine batch ingestion |

---

## Review Summary

**APPROVED after 1 iteration.**

**What the reviewer validated:**
- Core 3-table schema is architecturally correct and consistent with the converged architecture debate
- `DuckDBStore` method surface is complete for all downstream consumers (Steps 2, 4, 5, 6)
- Test coverage is thorough, especially the `NULLS NOT DISTINCT` deduplication edge cases
- The `:memory:` fixture approach is sound

**Key improvements made during review:**
- `query_financials` now accepts `WITH` (CTE prefix) in addition to `SELECT`
- `pytest` added to `[project.optional-dependencies]`
- DuckDB version pinned as `>=1.1,<2.0`
- `src/storage/__init__.py` export added
- Test count corrected to 24 (additional CTE test)
- Ticker->CIK resolution responsibility clarified
