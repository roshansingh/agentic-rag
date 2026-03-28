# Step 1: DuckDB Schema & Storage Layer

**Goal:** Design a database schema for SEC financial data and build a Python wrapper around DuckDB.

This is the foundation of the system. Everything else -- ingestion, querying, agents -- depends on data being stored correctly.

## Why DuckDB?

You might wonder why not just use SQLite or Postgres. DuckDB is purpose-built for analytical queries:

- **Column-oriented storage** -- aggregations like "sum revenue by year" scan only the revenue column, not every row
- **Window functions** -- year-over-year growth, running totals, and ranking are first-class operations
- **Embedded** -- no server to manage, just a file on disk (like SQLite)
- **Zero-copy Pandas integration** -- query results can become DataFrames without copying data

For a project that's mostly about querying financial metrics across companies and time periods, DuckDB is a natural fit.

## The schema

We need three tables to model SEC financial data:

### companies

One row per company. The CIK (Central Index Key) is the SEC's unique identifier.

```sql
CREATE TABLE IF NOT EXISTS companies (
    cik         VARCHAR PRIMARY KEY,   -- 10-digit zero-padded (e.g., '0000320193')
    ticker      VARCHAR NOT NULL,      -- Stock symbol (e.g., 'AAPL')
    company_name VARCHAR NOT NULL
);
```

Why zero-pad CIK to 10 digits? The SEC uses varying lengths internally, but zero-padding gives us a consistent format. Apple's CIK is `320193`, which we store as `0000320193`.

### filings

One row per SEC filing (10-K annual report or 10-Q quarterly report).

```sql
CREATE TABLE IF NOT EXISTS filings (
    filing_id       VARCHAR PRIMARY KEY,   -- UUID
    cik             VARCHAR NOT NULL REFERENCES companies(cik),
    filing_type     VARCHAR NOT NULL,      -- '10-K' or '10-Q'
    period_end_date DATE    NOT NULL,      -- End of the fiscal period
    fiscal_year     INTEGER NOT NULL,
    fiscal_quarter  INTEGER,               -- 1-4 for quarterly, NULL for annual
    filed_date      DATE
);
```

### financial_metrics

The core table. Each row is one metric from one filing. This is a long/narrow design -- instead of columns like `revenue`, `net_income`, etc., we have a `metric_name` column. This makes it easy to add new metrics without schema changes.

```sql
CREATE TABLE IF NOT EXISTS financial_metrics (
    metric_id        VARCHAR PRIMARY KEY,
    filing_id        VARCHAR NOT NULL REFERENCES filings(filing_id),
    cik              VARCHAR NOT NULL REFERENCES companies(cik),
    statement_type   VARCHAR NOT NULL,     -- 'income_statement', 'balance_sheet', 'cash_flow'
    metric_name      VARCHAR NOT NULL,     -- Canonical name (see below)
    xbrl_tag         VARCHAR,              -- Original XBRL concept tag
    value            DOUBLE  NOT NULL,     -- In base units (dollars, not millions)
    unit             VARCHAR NOT NULL,     -- 'USD', 'USD/share', 'shares'
    period_start_date DATE,
    period_end_date  DATE    NOT NULL,
    is_quarterly     BOOLEAN NOT NULL DEFAULT FALSE,
    segment_name     VARCHAR NOT NULL DEFAULT ''  -- '' = consolidated total
);
```

### Canonical metric names

We normalize XBRL tags (which vary across companies) into 15 standard names:

| Statement | Metrics |
|-----------|---------|
| Income Statement | revenue, cost_of_revenue, gross_profit, operating_income, net_income, basic_eps, diluted_eps |
| Balance Sheet | total_assets, total_liabilities, total_equity, cash, total_debt |
| Cash Flow | operating_cash_flow, capex, free_cash_flow |

## The storage wrapper

The `DuckDBStore` class wraps DuckDB with methods for the operations we need.

**File:** `agentic_rag/storage/duckdb_store.py`

### Key design decisions

**Upsert pattern:** We use `INSERT ... ON CONFLICT DO UPDATE` so ingestion is idempotent. You can re-run the ingestion script without creating duplicates.

**UUID primary keys:** Filing and metric IDs are UUIDs generated in Python. This avoids auto-increment issues and makes batch operations simpler.

**Context manager:** `DuckDBStore` implements `__enter__`/`__exit__` so you can use it with `with`:

```python
with DuckDBStore("data/duckdb/financials.duckdb") as store:
    store.upsert_company("0000320193", "AAPL", "Apple Inc.")
```

### Core methods

```python
# Company operations
store.upsert_company(cik, ticker, company_name)
store.get_company(cik)              # Returns dict or None
store.get_company_by_ticker("AAPL") # Case-insensitive lookup

# Filing operations
store.upsert_filing(cik=..., filing_type="10-K", ...)  # Returns filing_id
store.get_filing_history(cik)       # All filings, newest first

# Metric operations
store.insert_metrics_batch(metrics) # Bulk insert with dedup
store.get_metrics(cik, metric_names=["revenue", "net_income"])
store.get_available_metrics(cik)    # What data exists for a company

# Free-form SQL (for the SQL agent)
store.query_financials("SELECT ...")  # Read-only, validated
```

### Schema initialization

The store reads `schema.sql` at startup and executes each statement. DuckDB's Python API doesn't support multi-statement execution, so the code splits on `;` and runs each statement individually.

```python
def _init_schema(self) -> None:
    schema_path = Path(__file__).parent / "schema.sql"
    schema_sql = schema_path.read_text()
    for statement in schema_sql.split(";"):
        statement = statement.strip()
        if statement:
            self.conn.execute(statement)
```

## What you should understand after this step

- Why a long/narrow table design (metric_name column) is better than wide tables for financial data
- How DuckDB differs from SQLite for analytical workloads
- The upsert pattern for idempotent data loading
- Why CIKs need zero-padding for consistency
