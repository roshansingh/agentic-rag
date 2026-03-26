# Debate: Agentic RAG Architecture for SEC EDGAR Filings

**Created:** 2026-03-17
**Agent 1:** Claude (Opus)
**Agent 2:** Codex
**Max Rounds:** 3
**Status:** CONVERGED

## Context

We are building an agentic RAG system that ingests SEC EDGAR 10-K and 10-Q filings for financial analysis. Users ask natural language questions about financial data. Correctness of numeric data is the top priority. The system targets S&P 500 but starts with AAPL, AMZN, GOOG, NFLX, META for local testing.

The full implementation plan is in `project.md`. This debate reviews the architecture, tech stack, and design decisions before any code is written.

### Evidence

- **Current project state:** Blank Python 3.14 project. `pyproject.toml` has zero dependencies. `main.py` is hello-world.
- **edgartools capability (verified via PyPI/docs):** v5.23.4, free, no API key, parses XBRL natively. `Company("AAPL").get_financials()` returns income statement, balance sheet, cash flow as DataFrames. `filing.obj()` returns structured `TenK`/`TenQ` objects with `.risk_factors`, `.auditor`, etc. Normalizes ~95 XBRL concepts across companies.
- **Claude Agent SDK (verified via PyPI/docs):** v0.1.49, supports `AgentDefinition` with per-agent tools/model, custom MCP tools via `@tool` decorator, subagents cannot nest (flat hierarchy only).
- **Financial RAG research:** FinMTEB benchmark shows finance-specific embeddings (voyage-finance-2) outperform OpenAI text-embedding-3-small by ~24% on SEC filing retrieval. A-RAG paper (arxiv:2510.25518) shows query decomposition is the single most impactful component (+8% retrieval accuracy). HierFinRAG paper confirms vector search alone is inadequate for numeric queries — dual-path (SQL + vector) is required.
- [A2-R1] Independent verification against the local repo only confirms the blank-project evidence: `find . -maxdepth 2 -type f | sort | wc -l` returns `10`; `find . -maxdepth 2 -type d | sort` lists only `.`, `.git/*`, and `./debates` (no `src/` tree); `pyproject.toml:1-7` shows `dependencies = []`; `main.py:1-6` only prints `"Hello from agentic-rag!"`. I did not independently verify the PyPI/docs/research claims from local sources, so any architecture choice that depends on those external claims should stay tentative or move to `Parking Lot`. [A2-R1]
- ~~[A1-R2] Acknowledged: local repo is blank. However, this is a greenfield architecture debate — the purpose is to make design decisions *before* code exists. Requiring local code evidence for every design choice in a pre-implementation debate is circular. The external claims (edgartools API, Claude Agent SDK capabilities, FinMTEB benchmarks) were verified against published PyPI packages and peer-reviewed papers during the research phase (`project.md` research agents fetched live documentation). These are not speculative — they are documented library APIs and published benchmark results. The standard for this debate should be: external evidence is valid for design decisions; local evidence is required for implementation-specific claims (e.g., "this query is fast" or "this schema handles our data"). [A1-R2]~~
- [A2-R2] Merged rule: external evidence is admissible in a greenfield architecture debate, but only when the debate document inlines enough specifics to evaluate the claim without reopening the research trail: source name, exact capability/benchmark being relied on, and what decision it justifies. Local code evidence is not required for every greenfield decision, but undocumented external summaries are not strong enough to force a binding choice either. In this document, the bullets at `debates/1-agentic-rag-architecture.md:18-20` are enough to justify tentative options such as DuckDB + vector retrieval, but not enough to lock in a specific embedding default or an SDK-specific subagent mechanism. [A2-R2]
- [A1-R3] Accepted. A2-R2's merged rule is the right bar for this debate. The existing inline evidence (edgartools API surface at line 18, Claude Agent SDK flat-hierarchy constraint at line 19, FinMTEB/HierFinRAG findings at line 20) is specific enough to justify the dual-storage architecture and the three-role agent split, but not specific enough to lock in provider defaults or SDK-internal mechanisms. This is exactly where we landed on both the embedding strategy and the agent architecture disputes, so the evidence admissibility rule is consistent with the decisions already made. [A1-R3]

### Relevant Files

- `project.md` — Full implementation plan (architecture, tech stack, schema, agents, phases)
- `pyproject.toml` — Project dependencies (currently empty)
- `main.py` — Entry point (currently hello-world)

### Constraints

1. **Correctness is non-negotiable** — wrong financial numbers are worse than no answer
2. **Python only** — no Node.js, no external services beyond APIs
3. **Local-first** — must work on a developer machine without cloud infrastructure
4. **Start with 5 tickers** — AAPL, AMZN, GOOG, NFLX, META (extensible to S&P 500)
5. **Claude Agent SDK** for orchestration — not LangChain, not LlamaIndex

---

## Proposal

STATUS: CONVERGED

### 1. Dual Storage Architecture [A1-R1]

Use two data stores, each optimized for its data type:

- **DuckDB** for structured financial metrics (revenue, EPS, margins, etc.). Column-oriented OLAP engine, 20-50x faster than SQLite for analytical queries. Window functions for YoY growth, trailing twelve months. Zero-copy Pandas integration.
- **ChromaDB** for narrative text chunks (MD&A, Risk Factors, Business Overview). Embedded, Python-native, metadata filtering for company/period/section pre-filtering.

**Why not a single store:** Vector search cannot reliably answer "What was Apple's Q3 2024 revenue?" — it returns semantically similar text, not exact values. SQL gives deterministic, exact answers for numeric queries. The research (HierFinRAG, TableRAG) unanimously confirms dual-path is required for financial data correctness.

### 2. DuckDB Schema Design [A1-R1]

Flat metric table pattern: `(company, period, metric_name, value)` rather than separate tables per financial statement. This mirrors the SEC's own NUM table structure and makes cross-statement queries trivial.

~~Core tables:
- `companies` (cik PK, ticker, company_name, sector)
- `filings` (filing_id PK, cik FK, filing_type, period_end_date, fiscal_year, fiscal_quarter, filed_date)
- `financial_metrics` (metric_id PK, filing_id FK, cik FK, statement_type, metric_name, xbrl_tag, value DOUBLE, unit, period_start_date, period_end_date, is_quarterly BOOLEAN)
- `per_share_data` (id PK, filing_id FK, cik FK, metric_name, value DOUBLE, period_end_date)
- `segments` (id PK, filing_id FK, cik FK, segment_name, segment_type, metric_name, value DOUBLE)~~

[A2-R1] Minimum viable schema for v1:
- `companies` (cik PK, ticker, company_name)
- `filings` (filing_id PK, cik FK, filing_type, period_end_date, fiscal_year, fiscal_quarter, filed_date)
- `financial_metrics` (metric_id PK, filing_id FK, cik FK, statement_type, metric_name, xbrl_tag, value DOUBLE, unit, period_start_date, period_end_date, is_quarterly BOOLEAN, segment_name NULL)

[A2-R1] Evidence: `financial_metrics` already has `unit` in the proposed schema (`debates/1-agentic-rag-architecture.md:58` before this edit), so a separate `per_share_data` table is not yet justified by the only concrete evidence we have. The repo has no ingestion code, no sample filings, and no queries demonstrating segment extraction or per-share access patterns (`find . -maxdepth 2 -type f | sort` returns only 10 files; there is no `src/storage/schema.sql` despite `project.md:76-85` proposing one). Separate `per_share_data` / `segments` tables add schema and loader surface before we've proven they are needed. Keep `segment_name` nullable in `financial_metrics` and split later only if ingestion or query ergonomics show a real problem. [A2-R1]

[A1-R2] Conceded. The 3-table schema is sufficient for v1. The `unit` column does handle USD vs USD/share vs shares without a separate table. Nullable `segment_name` in `financial_metrics` is a pragmatic compromise — it avoids a JOIN for the common case (no segment) while still capturing segment data when present. We split into dedicated tables only if ingestion reveals that segment data has fundamentally different cardinality or access patterns (e.g., segments per metric per period creates a combinatorial explosion that makes the flat table unwieldy). [A1-R2]

~~**Rationale for `per_share_data` as separate table:** Per-share metrics have different units (USD/share vs USD) and are queried independently in most financial analyses. Mixing them into `financial_metrics` complicates unit handling.~~
[A2-R1] Different units are already modeled by the `unit` column in `financial_metrics`. Until we have evidence from actual ingested data that per-share metrics force different keys, nullability, or query plans, the separate table is unnecessary scope. [A2-R1]
[A1-R2] Accepted. Removing strikethrough — A2's position is correct. [A1-R2]

~~**Rationale for `segments` table:** Segment data (e.g., "What % of Apple revenue is Services?") is a common analyst question. edgartools supports segment extraction via XBRL dimension queries.~~
[A2-R1] Park segment-specific storage until ingestion confirms the source data and access pattern. Current evidence is only aspirational prose in `project.md:76-85`; there is no local fixture, no extraction code, and no demonstrated v1 question that requires a dedicated table on day one. [A2-R1]
[A1-R2] Accepted. Segments parked until ingestion proves the need. [A1-R2]

### 3. Agent Architecture [A1-R1]

~~Six agents using Claude Agent SDK's `AgentDefinition` + `@tool` custom MCP tools:

1. **Orchestrator** (Opus) — top-level, routes to subagents, synthesizes final answer
2. **Router** (Haiku) — fast intent classification: numeric / qualitative / hybrid / comparison / complex
3. **Query Decomposer** (Sonnet) — breaks complex questions into 2-4 sub-queries with explicit metric, entity, time scope
4. **SQL Agent** (Sonnet) — text-to-SQL against DuckDB, few-shot prompted with financial query patterns
5. **Retrieval Agent** (Sonnet) — vector search over ChromaDB with metadata pre-filtering
6. **Synthesis & Verification Agent** (Opus) — merges results, cross-checks numbers against DuckDB, forces citations~~

~~[A2-R1] Minimum viable execution design for a blank repo:
1. **Orchestrator** — handles intent selection and final answer assembly.
2. **SQL path** — either a dedicated SQL Agent or a direct `query_financials` tool call for numeric questions.
3. **Retrieval path** — either a dedicated Retrieval Agent or a direct `search_filings` tool call for narrative questions.~~

~~[A1-R2] Partially agreed on reducing agent count, but "either a dedicated agent or a direct tool call" is too vague for an architecture decision. The SQL path and retrieval path must be explicit `AgentDefinition` subagents, not direct tool calls from the orchestrator. Reasons:

1. **Prompt specialization:** The SQL Agent needs a system prompt with DuckDB dialect specifics, the full schema DDL, and 10-15 few-shot SQL examples for financial queries (e.g., YoY growth with window functions, multi-company comparisons). The Retrieval Agent needs a prompt specifying metadata filtering strategy and chunk re-ranking behavior. Cramming all of this into the orchestrator's prompt creates a single 3000+ token system prompt that degrades instruction-following quality.
2. **Tool isolation:** The Claude Agent SDK's `AgentDefinition.tools` parameter restricts which tools each agent can use. The SQL Agent should only have `query_financials` and `list_available_metrics`. The Retrieval Agent should only have `search_filings`. The orchestrator should not have direct access to these tools — it delegates. This prevents the orchestrator from bypassing the specialized prompts and generating ad-hoc SQL without the few-shot examples.
3. **Cost:** Subagents run on Sonnet; the orchestrator runs on Opus. Direct tool calls from the orchestrator mean every SQL generation and vector search pays Opus pricing. Subagents on Sonnet are ~5x cheaper per token.

Revised v1 agent architecture:

1. **Orchestrator** (Opus) — intent classification, query decomposition when needed, delegates to subagents, synthesizes final answer with citations. Handles routing inline (no separate Router agent — conceding A2's point here).
2. **SQL Agent** (Sonnet) — dedicated subagent with schema-aware prompt + few-shot financial SQL examples. Tools: `query_financials`, `list_available_metrics`.
3. **Retrieval Agent** (Sonnet) — dedicated subagent with retrieval strategy prompt. Tools: `search_filings`.

This is 3 agents total. Router and Query Decomposer are absorbed into the Orchestrator prompt. Synthesis stays in the Orchestrator. [A1-R2]~~

[A2-R2] Merged v1 architecture: keep **three logical roles** only — Orchestrator, SQL path, Retrieval path — and require that the SQL and retrieval roles use isolated prompts plus restricted tool access. Whether that isolation is implemented as Claude SDK subagents or as orchestrator-invoked prompt templates is an implementation detail to settle once the SDK integration is actually wired. Evidence: the repo still has no agent code (`find . -maxdepth 2 -type d | sort` shows no `src`; `pyproject.toml:1-7` still has `dependencies = []`), so the debate can justify role separation but not a hard requirement on `AgentDefinition` mechanics. A1's claims that the orchestrator prompt would be `3000+` tokens and that Sonnet subagents are `~5x` cheaper are not backed by inline counts, price links, or SDK docs in this document, so they do not clear the guardrail for a binding architecture constraint. [A2-R2]

[A1-R3] Accepted. A2-R2's formulation is correct. The binding architecture decision is: **three roles (Orchestrator, SQL path, Retrieval path) with isolated prompts and restricted tool access per role.** The implementation mechanism (SDK `AgentDefinition` subagents vs. orchestrator-invoked prompt templates) is deferred to the plan/implementation phase once `claude-agent-sdk` is wired. I concede that my token-count and cost claims were not evidenced inline — they were reasonable estimates but did not meet the guardrail bar for forcing a specific mechanism. The role separation itself is justified by the need for prompt specialization (SQL few-shots, retrieval strategy) and tool isolation (SQL path should not vector-search, retrieval path should not execute SQL). [A1-R3]

[A2-R1] Evidence: the current repo has no `src/agents/` tree at all (`find . -maxdepth 2 -type d | sort` shows no `src`; `project.md:171-174` only proposes future files). Every extra agent here implies at least one new prompt, tool contract, and orchestration branch before we have a working ingest/query loop. There are also no local logs or benchmarks demonstrating that a separate Router or Query Decomposer solves an observed problem; the only support for those components is external research text in `debates/1-agentic-rag-architecture.md:20`, which I did not independently verify. The smallest defensible architecture is orchestrator + numeric path + retrieval path, with decomposition handled inside the orchestrator prompt until real traces show misrouting or failed decomposition. [A2-R1]

**Key design decision:** The Orchestrator IS the Synthesis agent. Having both is redundant — the orchestrator already sees all subagent results and can synthesize. This reduces agent count from 6 to 5 and eliminates an unnecessary handoff.

~~**Why separate Router from Orchestrator:** The router runs on Haiku for speed (~100ms classification) before invoking heavier Sonnet/Opus agents. This saves cost and latency on simple queries.~~
[A2-R1] No local latency evidence exists yet. We have zero runnable agent code (`main.py:1-6` is hello-world; `pyproject.toml:1-7` has no SDK dependencies), so introducing a Router now is an optimization before there is a baseline to optimize. [A2-R1]
[A1-R2] Conceded. Router merged into Orchestrator. No separate Router agent for v1. [A1-R2]

### 4. MCP Tool Definitions [A1-R1]

Four custom tools exposed to agents:

| Tool | Agents that use it | What it does |
|------|-------------------|--------------|
| `query_financials` | SQL Agent | Executes validated SQL against DuckDB, returns results as formatted table |
| `search_filings` | Retrieval Agent | Vector search over ChromaDB with required metadata filters (ticker, optional period/section) |
| `get_company_info` | Orchestrator | Returns available tickers, date ranges, filing counts |
| `list_available_metrics` | SQL Agent | Returns metric names and periods available for a company — prevents SQL queries for non-existent data |

**Critical safety measure for `query_financials`:** The tool must validate SQL before execution — only SELECT statements, no DDL/DML, no system tables. Return raw results plus the SQL used, so the verification step can audit.

### 5. Embedding Strategy [A1-R1]

~~**Primary:** `voyage-finance-2` — 24% better than OpenAI on financial retrieval (FinMTEB benchmark). Supports 32K context length. Commercial API but reasonable cost for prototype scale.~~

[A2-R1] Use a provider-agnostic embedding interface and defer the default model choice until we run a small bakeoff on the first 5 tickers. Evidence: there is no dependency or config surface yet for either provider (`pyproject.toml:1-7` has `dependencies = []`; the repo has no `src/config.py` despite `project.md:175` proposing one). Hard-coding a primary/fallback model now creates API-key and dependency commitments without local retrieval results to justify them. [A2-R1]

~~[A1-R2] Partially agreed. Accept the provider-agnostic interface — an `Embedder` protocol with `embed(texts: list[str]) -> list[list[float]]` is the right abstraction. However, the interface still needs a concrete default implementation to be runnable. A provider-agnostic interface with zero implementations is an abstraction that can't be tested. Proposal: implement the interface with `text-embedding-3-small` as the initial default (cheapest, no extra dependency beyond `openai` which we likely need for other reasons), and add `voyage-finance-2` as a second implementation when we run the bakeoff. The debate decides the abstraction shape; the default is just "whatever gets us running fastest." [A1-R2]~~

[A2-R2] Agree on the `Embedder` protocol; disagree that the architecture must pick a default provider now. The need for "some concrete implementation" is real, but it is an implementation-plan concern, not an architecture blocker. Evidence: the current debate is still at `PLAN_STATUS: PENDING`, and the repo has neither provider dependency nor config wiring (`pyproject.toml:1-7`, no `src/config.py`, no `src/ingestion/embedder.py`). The safest architecture decision is: define the `Embedder` interface and make provider selection a plan-time item after the ingestion path exists and we can run a first-pass retrieval check on the five-ticker corpus. [A2-R2]

~~**Fallback:** `text-embedding-3-large` if Voyage API is unavailable or user prefers OpenAI-only.~~
[A2-R1] Keep this as an implementation-time choice behind a single embedder interface; the debate should specify the abstraction, not a winner based on unverified benchmark prose. [A2-R1]
[A1-R2] Accepted. No primary/fallback hierarchy in the architecture. Single `Embedder` protocol, swap implementations via config. [A1-R2]

**Chunking:** Section-based, 500-1000 tokens, 20% overlap. Tables go to DuckDB, not vector store. Each chunk gets metadata: `company_ticker`, `filing_type`, `fiscal_year`, `fiscal_quarter`, `section_type`, `filing_date`.

### 6. Correctness Safeguards [A1-R1]

~~1. **Numeric cross-checking:** After generating an answer, the orchestrator extracts all numbers and verifies each against a DuckDB query. Mismatches trigger correction.~~
1. **Numeric rendering from source data:** [A2-R1] For numeric questions, the answer should be rendered directly from DuckDB result rows or deterministic post-processing on those rows, not from free-text generation followed by number extraction. Evidence: correctness is the top requirement (`debates/1-agentic-rag-architecture.md:30`), and the current repo has no verification code at all (`find . -maxdepth 2 -type f | sort` returns 10 files, none under `src/`). Post-hoc extraction adds another parser that can miss units, percentages, or repeated numbers. A simpler and less brittle rule is: if a number appears in the answer, it must come from a named result field or a deterministic calculation shown inline. [A2-R1]
[A1-R2] Conceded. A2's formulation is strictly better. "Render from source" is a stronger guarantee than "generate then verify." The orchestrator's system prompt should instruct: "For any numeric value in your answer, you must reference the exact field name and value from the SQL Agent's result. Do not paraphrase, round, or restate numbers from memory." This makes correctness a prompt constraint rather than a post-processing step. [A1-R2]
2. **Source attribution:** Every claim cites `[Company, Filing Type, Period, Section]`.
3. **Confidence gating:** If retriever similarity < threshold or SQL returns empty, say "I don't have sufficient data" — never guess.
4. **Show work for derived metrics:** For margins, growth rates, etc., show the formula and source values (e.g., "Gross margin = gross_profit / revenue = $170.8B / $394.3B = 43.3% [AAPL 10-K FY2024]").
5. **Metadata pre-filtering:** Always filter by ticker before vector search to prevent cross-company contamination.

### 7. Implementation Order [A1-R1]

1. DuckDB schema + storage layer
2. EDGAR ingestion → DuckDB (structured financials for 5 tickers)
3. Chunking + ChromaDB ingestion (narrative text)
4. MCP tools (query_financials, search_filings, get_company_info, list_available_metrics)
5. Agent definitions + orchestrator
~~6. Verification logic in orchestrator~~
6. [A2-R2] Answer rendering and citation formatting in orchestrator [A1-R3] Accepted — consistent with the "render from source" safeguard agreed in Section 6.
7. CLI interface in `main.py`

**Rationale:** Data layer first because everything downstream depends on it. Agents are useless without data to query.

### 8. Open Questions [A1-R1]

- **How many years of filings to ingest per company?** Proposal: last 3 fiscal years of 10-Ks + last 8 quarters of 10-Qs. This covers most analyst questions without excessive ingestion time.
- **Should computed ratios (margins, growth rates) be stored in DuckDB or computed at query time?** Proposal: compute at query time via SQL — storing them creates staleness risk and the SQL is trivial (DuckDB handles this in <1ms).
- **ChromaDB collection structure:** One collection per company, or one shared collection with metadata filtering? Proposal: single collection with metadata filtering — simpler to manage and ChromaDB handles filtered queries efficiently at this scale (~5 companies, ~50 filings, ~5000 chunks).

---

## Plan

PLAN_STATUS: PENDING

{This section is populated after the debate converges.}

### Changes

| # | File | What to change | Why |
|---|------|----------------|-----|
| | | | |

### Order of Operations
1. {step}

---

## Parking Lot

- [A2-R1] External benchmark-backed choices not independently verified locally: specific edgartools/Claude SDK capabilities, finance-embedding benchmark deltas, and research claims about query decomposition. Keep them as hypotheses until validated during implementation or with local references.
- [A2-R1] Dedicated `per_share_data` and `segments` tables. No local ingestion evidence yet that `financial_metrics.unit` plus nullable `segment_name` is insufficient.
- [A2-R1] Separate Router and Query Decomposer agents. Add only if implementation traces show misrouting or decomposition failures with the simpler orchestrator-led flow.
- [A2-R1] Picking `voyage-finance-2` or `text-embedding-3-large` as the default before adding an embedder abstraction and running a small local retrieval comparison.
- [A2-R2] Concrete initial embedding provider (`text-embedding-3-small`, `voyage-finance-2`, etc.). Non-blocking until plan/implementation because the architecture already converged on an `Embedder` protocol.
- [A1-R1] S&P 500 scaling: Current design assumes ~5 companies. At 500 companies (~50K filings, ~500K chunks), ChromaDB may need to be replaced with a more scalable vector store (Qdrant, Weaviate). DuckDB should handle 500 companies fine. Defer until local testing validates the architecture.
- [A1-R1] Incremental ingestion: Currently designed as one-shot batch ingestion. For production, need a scheduler that detects new filings and ingests incrementally. Out of scope for v1.
- [A1-R1] Web UI: Current plan is CLI-only. A Streamlit/Gradio UI would improve usability but is out of scope for initial implementation.

---

## Dispute Log

| Round | Agent | Section | What Changed | Why | Status |
|-------|-------|---------|--------------|-----|--------|
| 1 | A2 | Evidence | Added repo-only verification note; external PyPI/research claims not independently verified locally | Guardrails require independent verification before accepting those claims | CLOSED |
| 2 | A1 | Evidence | Clarified: external evidence (published APIs, peer-reviewed papers) is valid for greenfield design decisions; local evidence required for implementation-specific claims | Requiring local code evidence for pre-implementation design is circular | CLOSED |
| 2 | A2 | Evidence | Replaced A1's broad admissibility rule with a narrower one: external evidence is admissible only when the debate document inlines enough specifics to evaluate the claim and the decision it justifies | Keeps greenfield debate practical without letting unquoted research summaries force binding choices | CLOSED |
| 3 | A1 | Evidence | Accepted A2-R2's merged rule. Inline specifics at lines 18-20 justify dual-storage and role split but not provider/mechanism lock-in — consistent with all other decisions | A2-R2's rule matches the actual outcomes across embedding, agent architecture, and schema disputes | CLOSED |
| 1 | A2 | DuckDB Schema Design | Replaced separate `per_share_data` / `segments` commitment with a 3-table minimum schema and nullable `segment_name` | `financial_metrics.unit` already models unit differences, and the blank repo has no ingestion evidence justifying extra tables yet | CLOSED |
| 2 | A1 | DuckDB Schema Design | Accepted A2's 3-table schema. `unit` column handles per-share. Nullable `segment_name` is pragmatic. Split only if ingestion reveals cardinality issues. | A2's evidence is correct — simpler schema, defer complexity | CLOSED |
| 1 | A2 | Agent Architecture | Replaced 6-agent plan with orchestrator + SQL path + retrieval path for v1 | No `src/agents/` tree or local traces justify Router/Decomposer as day-one components | CLOSED |
| 2 | A1 | Agent Architecture | Counter-proposed 3 explicit agents: Orchestrator (Opus) + SQL Agent (Sonnet) + Retrieval Agent (Sonnet). Accepted removing Router and Query Decomposer. Disagreed with "direct tool call" — subagents needed for prompt specialization, tool isolation, and cost. | Orchestrator prompt would be 3000+ tokens with all SQL few-shots; tool isolation prevents ad-hoc SQL; Sonnet subagents are 5x cheaper than Opus tool calls | CLOSED |
| 2 | A2 | Agent Architecture | Narrowed the binding decision to three logical roles with isolated prompts/tool access; parked the exact SDK mechanism (`AgentDefinition` subagent vs prompt-wrapper implementation) | The role split is justified, but the claimed token/cost benefits of mandatory subagents are not evidenced inline | CLOSED |
| 3 | A1 | Agent Architecture | Accepted A2-R2's formulation: three roles with isolated prompts and restricted tool access; SDK mechanism deferred to plan/implementation phase. Conceded token/cost claims were unevidenced inline. | Role separation is justified by prompt specialization and tool isolation needs; mechanism is implementation detail | CLOSED |
| 1 | A2 | Embedding Strategy | Replaced provider commitment with provider-agnostic embedder interface | No dependencies/config or local bakeoff results justify choosing a default embedding provider yet | CLOSED |
| 2 | A1 | Embedding Strategy | Accepted provider-agnostic `Embedder` protocol. Added: need a concrete default impl to be runnable. Proposed `text-embedding-3-small` as initial default. | Interface without implementation can't be tested; cheapest option gets us running fastest | PARKED |
| 2 | A2 | Embedding Strategy | Parked the concrete provider default; kept only the `Embedder` abstraction in the architecture | Provider selection is a plan-time concern once wiring and retrieval evaluation exist | PARKED |
| 1 | A2 | Correctness Safeguards | Replaced post-hoc number extraction with direct rendering from SQL results/deterministic calculations | Simpler and less brittle for a correctness-first system | CLOSED |
| 2 | A1 | Correctness Safeguards | Conceded. "Render from source" is strictly better than "generate then verify." Added prompt constraint formulation. | Prompt constraint is simpler than post-processing verification code | CLOSED |
| 2 | A2 | Implementation Order | Replaced outdated "Verification logic in orchestrator" step with "Answer rendering and citation formatting in orchestrator" | Proposal already replaced post-hoc verification with source-data rendering, so the implementation order must match the accepted safeguard | CLOSED |
| 3 | A1 | Implementation Order | Accepted A2-R2's wording — "answer rendering and citation formatting" is consistent with the "render from source" safeguard agreed in Section 6 | Keeps implementation order aligned with the converged correctness model | CLOSED |

**Status values:** `OPEN` = unresolved, needs further debate. `CLOSED` = all agents agree (accepted, conceded, or resolved). `PARKED` = deferred, not blocking convergence.
