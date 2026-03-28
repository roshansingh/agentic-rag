# Step 4: MCP Tools

**Goal:** Expose the DuckDB and ChromaDB data stores as MCP tools that AI agents can call.

## What is MCP?

MCP (Model Context Protocol) is an open protocol that lets AI models call external tools. Think of it like a USB port for AI -- it's a standard way to plug in capabilities (databases, APIs, file systems) that the model can use during its reasoning.

An MCP server exposes tools. An AI agent connects to the server and can call those tools. The communication happens over stdio (standard input/output) -- the agent spawns the server as a subprocess and talks to it through pipes.

```
AI Agent (Claude) <--stdio--> MCP Server <---> DuckDB / ChromaDB
```

## Why not just call Python functions directly?

You could! But MCP gives you:

- **Standardized tool descriptions** -- the agent sees a schema with parameter types and descriptions
- **Process isolation** -- the tool server runs in its own process, so a crash doesn't kill the agent
- **Reusability** -- the same MCP server works with any MCP-compatible agent framework

## The four tools

**File:** `agentic_rag/agents/tools.py`

We expose four tools via a FastMCP server:

### 1. query_financials

Executes read-only SQL against DuckDB. This is what the SQL Agent uses to answer numeric questions.

```python
@mcp.tool()
def query_financials(sql: str) -> dict:
    """Execute a read-only SQL SELECT query against the DuckDB financial database."""
```

**Input:** A SQL query string (SELECT or WITH only)
**Output:** `{"rows": [...], "row_count": 42}` or `{"rows": [], "row_count": 0, "error": "..."}`

Example:
```sql
SELECT c.ticker, f.fiscal_year, fm.value
FROM financial_metrics fm
JOIN filings f ON fm.filing_id = f.filing_id
JOIN companies c ON fm.cik = c.cik
WHERE fm.metric_name = 'revenue' AND c.ticker = 'AAPL'
ORDER BY f.fiscal_year DESC
```

### 2. search_filings

Semantic search over narrative text in ChromaDB. This is what the Retrieval Agent uses for qualitative questions.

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
    """Search SEC filing narrative text using semantic similarity."""
```

**Input:** A natural language query + optional metadata filters
**Output:** `{"results": [{text, distance, metadata...}], "count": 5}`

### 3. get_company_info

Lookup company metadata by ticker or CIK.

```python
@mcp.tool()
def get_company_info(identifier: str) -> dict:
    """Look up company metadata by ticker symbol or CIK."""
```

**Input:** `"AAPL"` or `"320193"` (CIK, auto zero-padded)
**Output:** `{"cik": "0000320193", "ticker": "AAPL", "company_name": "Apple Inc."}`

### 4. list_available_metrics

Shows what data exists for a company -- which metrics, their date ranges, and how many data points.

```python
@mcp.tool()
def list_available_metrics(ticker: str) -> dict:
    """List all financial metrics available for a company in the database."""
```

**Input:** `"AAPL"`
**Output:** `{"company": {...}, "metrics": [{metric_name, data_points, earliest, latest}], "metric_count": 15}`

The SQL Agent is prompted to call this tool before writing complex queries, so it knows what data actually exists.

## SQL safety

Since `query_financials` executes SQL from an AI agent, we need guardrails. The `_validate_sql` function enforces:

**Whitelist:** Only `SELECT` and `WITH` (CTE) queries are allowed. No INSERT, UPDATE, DELETE, DROP.

**Blocklist:** 11 regex patterns block dangerous operations:

| Pattern | Why blocked |
|---------|------------|
| `COPY` | Can write files to disk |
| `PRAGMA` | Can change database settings |
| `information_schema` | Exposes database internals |
| `pg_*` | Postgres system tables (DuckDB supports some) |
| `duckdb_*()` | DuckDB introspection functions |
| `read_*()` | File-reading functions (read_csv, read_parquet) |
| `glob()` | Filesystem enumeration |
| `--` | SQL line comments (can hide injections) |
| `;` | Multi-statement separator |
| `EXEC/EXECUTE` | Stored procedure execution |

**Row cap:** Results are limited to 500 rows. The query is wrapped in `SELECT * FROM (...) LIMIT 500`.

**Length cap:** Queries over 4,000 characters are rejected.

```python
# This is allowed:
_validate_sql("SELECT ticker, fiscal_year, value FROM ...")  # OK

# These are blocked:
_validate_sql("DROP TABLE companies")       # Not SELECT/WITH
_validate_sql("SELECT * FROM read_csv('/')")  # File reader
_validate_sql("SELECT 1; DROP TABLE x")      # Semicolon
```

## Serialization

DuckDB returns `datetime.date` objects for date columns. FastMCP serializes return values to JSON, and `datetime.date` isn't JSON-serializable. The `_serialize()` helper recursively converts dates to ISO 8601 strings:

```python
_serialize({"earliest": date(2020, 1, 15)})
# {"earliest": "2020-01-15"}
```

This is applied at every tool return boundary.

## The MCP server

**File:** `agentic_rag/agents/server.py`

The server entry point is minimal:

```python
from agentic_rag.agents.tools import mcp

def main() -> None:
    mcp.run(transport="stdio")
```

It's registered as a CLI entry point in `pyproject.toml`:

```toml
[project.scripts]
agentic-rag-mcp = "agentic_rag.agents.server:main"
```

So you can run it with:

```bash
uv run agentic-rag-mcp
```

In practice, you don't run this manually -- the agent orchestrator spawns it as a subprocess.

## Testing the tools

You can test the tools directly in Python without starting the MCP server:

```python
from agentic_rag.agents.tools import (
    query_financials,
    get_company_info,
    list_available_metrics,
)

# Look up a company
print(get_company_info("AAPL"))

# See what data is available
print(list_available_metrics("AAPL"))

# Run a query
print(query_financials("SELECT ticker, company_name FROM companies"))
```

Or use the MCP inspector for an interactive web UI:

```bash
uv run mcp dev agentic_rag/agents/server.py
```

## What you should understand after this step

- What MCP is and why it's useful for giving AI agents access to tools
- How to define tools with FastMCP (decorator-based, typed parameters, docstrings)
- Why SQL safety matters when an AI agent generates queries
- The blocklist approach to SQL validation (whitelist + blocklist + caps)
- How serialization handles type mismatches between Python and JSON
