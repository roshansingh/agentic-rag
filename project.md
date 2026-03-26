## Agentic RAG for SEC EDGAR Filings — Implementation Plan

### Current State
- Blank Python 3.14 project with empty `pyproject.toml` and hello-world `main.py`

---

### Architecture Overview

```
User Query (natural language)
       │
       ▼
┌─────────────────┐
│  Orchestrator    │  (Claude Agent SDK — Opus orchestrator)
│  Agent           │
└────┬───────┬─────┘
     │       │
     ▼       ▼
┌────────┐ ┌────────────┐
│ Router │ │ Query      │
│ Agent  │ │ Decomposer │  (breaks complex questions into sub-queries)
└───┬────┘ └────────────┘
    │
    ├──────────────┬──────────────┐
    ▼              ▼              ▼
┌────────┐  ┌───────────┐  ┌────────────┐
│ SQL    │  │ Retrieval │  │ Synthesis  │
│ Agent  │  │ Agent     │  │ + Verify   │
└───┬────┘  └─────┬─────┘  └─────┬──────┘
    │             │              │
    ▼             ▼              │
┌────────┐  ┌──────────┐        │
│ DuckDB │  │ ChromaDB │        │
│(metrics│  │(narrative│        │
│ tables)│  │ text)    │        │
└────────┘  └──────────┘        │
    │             │              │
    └──────┬──────┘              │
           ▼                     ▼
     Merged Results ──────▶ Final Answer
                          (with citations)
```

---

### Tech Stack

| Component | Choice | Rationale |
|---|---|---|
| **EDGAR ingestion** | `edgartools` | Free, no API key, parses XBRL natively, extracts financial statements as DataFrames |
| **Agent orchestration** | `claude-agent-sdk` | Native subagent support, custom MCP tools, Opus orchestrator + Sonnet subagents |
| **Structured data** | **DuckDB** | Column-oriented OLAP — 20-50x faster than SQLite for aggregations, window functions for YoY/trends, zero-copy Pandas integration |
| **Vector store** | **ChromaDB** | Embedded, Python-native, metadata filtering, good for prototyping scale |
| **Embeddings** | `voyage-finance-2` (preferred) or `text-embedding-3-large` (fallback) | Finance-specific embeddings outperform general models by ~20% on financial retrieval |
| **Python** | 3.14 (already set) | — |

---

### Phase 1: Data Ingestion Pipeline

**Goal:** Download, parse, and store 10-K/10-Q filings for AAPL, AMZN, GOOG, NFLX, META.

**1a. EDGAR Ingestion Module** (`src/ingestion/edgar_client.py`)
- Use `edgartools` to fetch filings:
  ```python
  set_identity("name email@example.com")
  company = Company("AAPL")
  tenk_filings = company.get_filings(form="10-K")
  tenq_filings = company.get_filings(form="10-Q")
  ```
- Extract structured financials via `company.get_financials()` — income statement, balance sheet, cash flow
- Extract narrative sections via `filing.obj()` — risk factors, MD&A
- Respect SEC rate limit (9 req/s), use edgartools caching + local storage

**1b. DuckDB Schema** (`src/storage/schema.sql`)

Core tables:
- `companies` — cik, ticker, company_name, sector
- `filings` — filing_id, cik, filing_type, period_end_date, fiscal_year, fiscal_quarter
- `financial_metrics` — filing_id, cik, statement_type, metric_name, xbrl_tag, value, unit, period_start/end
- `per_share_data` — filing_id, cik, metric_name, value
- `segments` — filing_id, cik, segment_name, segment_type, metric_name, value

Key metrics to store: revenue, cost_of_revenue, gross_profit, operating_income, net_income, total_assets, total_liabilities, total_equity, cash, total_debt, operating_cash_flow, capex, free_cash_flow, basic_eps, diluted_eps

**1c. Chunking & Embedding** (`src/ingestion/chunker.py`)
- Section-based chunking (MD&A, Risk Factors, Business Overview, Notes)
- 500-1000 token chunks with 20% overlap
- Tables extracted separately and stored as structured data in DuckDB (not chunked into vector store)
- Each chunk tagged with metadata: `company_ticker`, `filing_type`, `fiscal_year`, `fiscal_quarter`, `section_type`, `filing_date`
- Embed with voyage-finance-2 and store in ChromaDB

---

### Phase 2: Agent System (Claude Agent SDK)

**2a. Custom MCP Tools** — expose data stores to agents:

| Tool | Purpose |
|---|---|
| `query_financials` | Execute SQL against DuckDB (Text-to-SQL) |
| `search_filings` | Vector search over ChromaDB with metadata filters |
| `get_company_info` | Lookup company metadata |
| `list_available_metrics` | Show what metrics/periods are available for a company |

**2b. Agent Definitions:**

1. **Orchestrator** (Opus) — top-level agent with system prompt defining the routing logic. Has access to all subagents via `Agent` tool.

2. **Router Agent** (Haiku — fast) — classifies query intent:
   - `numeric` → SQL Agent
   - `qualitative` → Retrieval Agent
   - `hybrid` → both, then Synthesis
   - `comparison` → SQL Agent (multi-company)
   - `complex` → Query Decomposer first

3. **Query Decomposer** (Sonnet) — breaks complex questions into 2-4 self-contained sub-queries with explicit metric, entity, and time scope for each. Research shows this is the single most impactful component (+8% retrieval accuracy).

4. **SQL Agent** (Sonnet) — receives a natural language question about numeric data, generates DuckDB SQL, executes it, returns structured results. Has access to `query_financials` and `list_available_metrics` tools. Few-shot prompted with common financial query patterns.

5. **Retrieval Agent** (Sonnet) — performs vector search over narrative text. Has access to `search_filings` tool. Applies metadata pre-filtering (company, period, section) before vector similarity search.

6. **Synthesis & Verification Agent** (Opus) — merges SQL results + retrieved narrative into a final answer. **Critical for correctness**: cross-checks every number in the generated answer against the SQL query results. Forces inline citations (`[AAPL 10-K FY2024, Income Statement]`). If a number can't be verified, flags it explicitly.

---

### Phase 3: Query Pipeline

```
1. User asks: "How does Apple's gross margin compare to Google's over the last 3 years?"
2. Orchestrator → Router: classifies as "comparison" (numeric + multi-company)
3. Router → SQL Agent: "Get gross margin for AAPL and GOOG for FY2022, FY2023, FY2024"
4. SQL Agent generates: SELECT ticker, fiscal_year,
   (gross_profit/revenue)*100 as gross_margin FROM ...
5. Router → Retrieval Agent: "Find MD&A discussion about margins for AAPL and GOOG"
6. Synthesis Agent: merges table of margins + qualitative context, cites sources
7. Verification: confirms each margin number matches DuckDB values
8. Returns answer with table + narrative + citations
```

---

### Phase 4: Correctness Safeguards

This is the most important aspect given the requirements:

1. **Numeric cross-checking** — Synthesis agent extracts all numbers from its draft answer and verifies each against DuckDB. Any mismatch triggers correction.
2. **Source attribution** — every claim includes `[Company, Filing Type, Period, Section]`
3. **Confidence scoring** — if retriever similarity scores are low or SQL returns no results, the agent says "I don't have sufficient data" rather than guessing
4. **No derived metrics without showing work** — for computed values (margins, growth rates), show the formula and source values
5. **Metadata pre-filtering** — always filter by company + period before vector search to prevent cross-company contamination

---

### Project Structure

```
agentic-rag/
├── pyproject.toml
├── main.py                      # CLI entry point
├── src/
│   ├── ingestion/
│   │   ├── edgar_client.py      # edgartools wrapper
│   │   ├── chunker.py           # section-aware chunking
│   │   └── embedder.py          # embedding pipeline
│   ├── storage/
│   │   ├── duckdb_store.py      # DuckDB init, schema, queries
│   │   ├── vector_store.py      # ChromaDB wrapper
│   │   └── schema.sql           # DDL for financial tables
│   ├── agents/
│   │   ├── orchestrator.py      # main agent + subagent definitions
│   │   ├── tools.py             # MCP tool definitions (query_financials, search_filings)
│   │   └── prompts.py           # system prompts for each agent role
│   └── config.py                # settings, API keys, ticker list
├── data/
│   ├── duckdb/                  # DuckDB database file
│   └── chroma/                  # ChromaDB persistence
└── scripts/
    └── ingest.py                # one-shot ingestion script
```

---

### Dependencies (for `pyproject.toml`)

```
edgartools          # SEC EDGAR ingestion
claude-agent-sdk    # agent orchestration
duckdb              # structured financial data
chromadb            # vector store
voyageai            # finance-specific embeddings (or openai for fallback)
pandas              # data manipulation
```

---

### Implementation Order

| Step | What | Why first |
|---|---|---|
| 1 | DuckDB schema + storage layer | Foundation — everything depends on data being stored correctly |
| 2 | EDGAR ingestion → DuckDB | Get structured financial data flowing for the 5 tickers |
| 3 | Chunking + ChromaDB ingestion | Get narrative text searchable |
| 4 | MCP tools (query_financials, search_filings) | Bridge between agents and data stores |
| 5 | Agent definitions + orchestrator | Wire up the multi-agent pipeline |
| 6 | Verification agent + correctness checks | Ensure numeric accuracy |
| 7 | CLI interface in main.py | User-facing query interface |

---

### Key Risks & Mitigations

| Risk | Mitigation |
|---|---|
| XBRL tag inconsistency across companies | edgartools normalizes ~95 concepts; map outliers manually |
| Text-to-SQL generating wrong queries | Few-shot prompt SQL agent with 15-20 example queries; validate SQL output before execution |
| Embedding model misses financial nuance | Use voyage-finance-2 (24% better than OpenAI on financial retrieval) |
| Cross-company data contamination | Strict metadata pre-filtering by ticker before any vector search |
| Rate limiting by SEC | edgartools handles this (9 req/s default); use local storage/caching for repeat access |
