# Step 5: Agent Orchestrator

**Goal:** Wire up a multi-agent pipeline where specialized AI agents collaborate to answer financial questions.

## Why multiple agents?

A single LLM can answer simple questions, but financial analysis often requires:

- **Different skills** -- writing SQL is different from interpreting risk factors
- **Different models** -- use a fast, cheap model for routing, a capable model for synthesis
- **Separation of concerns** -- the SQL agent doesn't need to know about vector search
- **Verification** -- a separate synthesis agent can cross-check numbers from SQL against the narrative

This is the "agentic" part of agentic RAG.

## The six agents

**Files:** `agentic_rag/agents/orchestrator.py`, `agentic_rag/agents/prompts.py`

### 1. Orchestrator (Opus)

The top-level agent. It receives the user's question and coordinates the other agents. It doesn't call any MCP tools directly -- it only spawns subagents.

**Flow:**
1. Send question to Router
2. Based on Router's classification, call the appropriate agents
3. Collect results and send to Synthesis Agent
4. Return the final answer

### 2. Router Agent (Haiku)

Fast and cheap. Its only job is to classify the question into one of five intents:

| Intent | Meaning | Next step |
|--------|---------|-----------|
| `numeric` | Needs numbers from DuckDB | SQL Agent |
| `qualitative` | Needs text from filings | Retrieval Agent |
| `hybrid` | Needs both numbers and text | SQL Agent + Retrieval Agent |
| `comparison` | Compares metrics across companies | SQL Agent (multi-company) |
| `complex` | Multi-part question | Query Decomposer first |

Returns structured JSON:
```json
{"intent": "hybrid", "reasoning": "Question asks about revenue (numeric) and management's outlook (qualitative)"}
```

### 3. Query Decomposer (Sonnet)

Only called for `complex` questions. Breaks a multi-part question into 2-5 atomic sub-queries, each tagged as `sql` or `retrieval`:

```json
{
  "sub_queries": [
    {"query": "Get AAPL revenue for FY2022-2024", "type": "sql", "reasoning": "..."},
    {"query": "Find AAPL MD&A discussion about growth drivers", "type": "retrieval", "reasoning": "..."}
  ]
}
```

### 4. SQL Agent (Sonnet)

Translates natural language to DuckDB SQL. Has access to two MCP tools:
- `query_financials` -- execute SQL
- `list_available_metrics` -- check what data exists before querying

Its system prompt includes:
- The full DuckDB schema (all 3 tables, all columns)
- The 15 canonical metric names
- 5 few-shot SQL examples (single metric, YoY growth, cross-company comparison, etc.)
- DuckDB dialect notes (QUALIFY for window functions, DATE arithmetic)

The agent is prompted to call `list_available_metrics` first, so it knows what data actually exists before writing a query.

### 5. Retrieval Agent (Sonnet)

Searches narrative text in ChromaDB. Has access to:
- `search_filings` -- semantic search with metadata filters

Its system prompt instructs it to:
- Always apply metadata filters (ticker, filing type, year) to prevent cross-company contamination
- Retrieve 5-10 results
- Synthesize themes from the results
- Cite sources (company, filing year, section)

### 6. Synthesis & Verification Agent (Opus)

The most important agent for correctness. It receives:
- SQL results (as structured data)
- Retrieved text chunks (as narrative context)

And produces the final answer with:
- **Cross-checked numbers** -- every number is verified against the SQL results
- **Citations** -- every claim cites `[Company, FilingType, FiscalYear]`
- **Flagged discrepancies** -- if numbers don't match between sources, it says so
- **Data limitations** -- notes what data is missing or unavailable

## How the agents connect to tools

The MCP server (`agentic-rag-mcp`) runs as a subprocess. The orchestrator spawns it once, and all agents share the connection:

```python
_MCP_SERVERS = {
    MCP_SERVER_NAME: {
        "command": MCP_SERVER_COMMAND[0],
        "args": MCP_SERVER_COMMAND[1:],
    }
}
```

Tool scoping controls which agents can call which tools:

```python
SQL_AGENT = AgentDefinition(
    tools=[
        "mcp__rag_tools__query_financials",
        "mcp__rag_tools__list_available_metrics",
        "mcp__rag_tools__get_company_info",
    ],
    # ...
)

RETRIEVAL_AGENT = AgentDefinition(
    tools=[
        "mcp__rag_tools__search_filings",
        "mcp__rag_tools__get_company_info",
    ],
    # ...
)
```

The naming convention is `mcp__{server_name}__{tool_name}`. This is why the server name uses underscores (`rag_tools`), not hyphens -- hyphens would create invalid identifiers.

## Using the system

### Async (in async code)

```python
from agentic_rag.agents.orchestrator import run_query

answer = await run_query("What was Apple's revenue in 2024?")
print(answer)
```

### Sync (in scripts or CLI)

```python
from agentic_rag.agents.orchestrator import run_query_sync

answer = run_query_sync("How does Apple's gross margin compare to Google's?")
print(answer)
```

## Example flow

Question: "How does Apple's gross margin compare to Google's over the last 3 years?"

1. **Orchestrator** sends to **Router**
2. **Router** classifies as `comparison` (numeric + multi-company)
3. **Orchestrator** sends to **SQL Agent**: "Get gross margin for AAPL and GOOG for FY2022-2024"
4. **SQL Agent** calls `list_available_metrics("AAPL")`, then `list_available_metrics("GOOG")`
5. **SQL Agent** generates and executes SQL:
   ```sql
   SELECT c.ticker, f.fiscal_year,
          fm_gp.value / fm_rev.value * 100 as gross_margin_pct
   FROM ...
   ```
6. **Orchestrator** also sends to **Retrieval Agent**: "Find MD&A discussion about margins for AAPL and GOOG"
7. **Retrieval Agent** calls `search_filings(query="margin trends", ticker="AAPL", section_type="mda")`
8. **Orchestrator** collects both results and sends to **Synthesis Agent**
9. **Synthesis Agent** produces a verified answer with a comparison table, narrative context, and citations

## Model selection

Each agent uses a different model based on its needs:

| Agent | Default Model | Why |
|-------|---------------|-----|
| Router | Haiku | Fast, cheap -- just classifying intent |
| Decomposer | Sonnet | Needs reasoning but not deep analysis |
| SQL Agent | Sonnet | Good at structured output (SQL) |
| Retrieval Agent | Sonnet | Good at search query formulation |
| Orchestrator | Opus | Needs to coordinate complex workflows |
| Synthesis | Opus | Needs deep reasoning for verification |

Models are configurable via environment variables:

```bash
ORCHESTRATOR_MODEL=opus
SQL_AGENT_MODEL=sonnet
ROUTER_MODEL=haiku
```

## What you should understand after this step

- Why multi-agent systems outperform single-agent approaches for complex tasks
- How to design agent roles with clear responsibilities and tool access
- The routing pattern -- a cheap/fast model classifying intent before expensive processing
- Why verification matters and how the synthesis agent cross-checks numbers
- How MCP tool scoping restricts which agents can access which capabilities
- The tradeoff between model capability and cost when assigning models to agent roles
