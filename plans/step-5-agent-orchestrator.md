# Step 5: Agent Definitions + Orchestrator

**Status:** Approved after 2 planning iterations (2026-03-26)
**Review outcome:** Approved — all critical and moderate issues resolved in iteration 2

---

## Architecture Overview

```
User Query
    │
    ▼
run_query(question) — async, in orchestrator.py
    │
    ▼ (claude-agent-sdk query() call with ORCHESTRATOR_PROMPT prepended)
Orchestrator Agent (Opus)
    │
    ├──▶ router (Haiku) — classifies: numeric | qualitative | hybrid | comparison | complex
    │
    ├──▶ query_decomposer (Sonnet) — only for "complex"; returns JSON sub-queries
    │
    ├──▶ sql_agent (Sonnet) — text-to-SQL; tools: query_financials, list_available_metrics
    │
    ├──▶ retrieval_agent (Sonnet) — vector search; tools: search_filings
    │
    └──▶ synthesis_agent (Opus) — merges results, cross-checks numbers, adds citations
```

### Key architecture decisions

1. **Orchestrator system prompt injection**: ORCHESTRATOR_PROMPT is prepended to the user question
   in the `query()` call. `ClaudeAgentOptions` does NOT have a `system_prompt` field.

2. **MCP tool scoping**: MCP server is registered at `ClaudeAgentOptions.mcp_servers` (shared
   subprocess). Per-agent tool access is controlled via `AgentDefinition.tools`:
   - SQL Agent: `mcp__rag_tools__query_financials`, `mcp__rag_tools__list_available_metrics`
   - Retrieval Agent: `mcp__rag_tools__search_filings`
   - Router, Decomposer, Synthesis, Orchestrator: no MCP tools

3. **MCP server name**: `"rag_tools"` (underscore, not hyphen) so tool names form valid identifiers

4. **Context passing**: Orchestrator collects subagent outputs as text and formats them into
   structured XML blocks (`<sql_results>`, `<retrieval_results>`) before calling synthesis_agent

5. **Error handling**: Each subagent failure becomes an `<error>` block; other agents proceed

6. **Async structure**: `run_query` is async; `run_query_sync` wraps with `asyncio.run()` for CLI use

---

## Files to Create

### `agentic_rag/agents/prompts.py`
System prompts for all 6 agent roles. SQL_AGENT_PROMPT contains:
- Full DuckDB schema (all 3 tables, all columns, canonical metric names)
- 5 few-shot SQL examples (single company, YoY growth, cross-company margin, FCF trend, balance sheet ratio)
- Tool usage instructions (call list_available_metrics first)
- DuckDB dialect notes (no semicolons, QUALIFY for window filtering)

### `agentic_rag/agents/orchestrator.py`
- `AgentDefinition` instances for all 5 subagents (exported as module-level constants)
- `AgentError` exception class
- `_run_agent(prompt, options) -> str` — internal async helper that consumes SDK generator
- `_make_options() -> ClaudeAgentOptions` — builds top-level options
- `run_query(question: str) -> str` — async public entry point
- `run_query_sync(question: str) -> str` — sync wrapper for CLI

### `tests/__init__.py`
Empty file.

### `tests/test_agents.py`
- `TestPrompts` — 11 tests verifying prompt content (schema tables, metric names, labels, JSON format)
- `TestAgentDefinitions` — 8 tests verifying tool scoping wiring
- `TestRunQuery` — 3 async unit tests (mocked `_run_agent`)
- `test_full_pipeline_smoke` — integration test, skipped unless `ANTHROPIC_API_KEY` set

---

## Files to Modify

### `pyproject.toml`
Add to `[project].dependencies`:
```
"claude-agent-sdk>=0.1,<1.0",
```

Add to `[project.optional-dependencies].dev`:
```
"pytest-asyncio>=0.23",
```

Add new section:
```toml
[tool.pytest.ini_options]
asyncio_mode = "auto"
markers = [
    "integration: marks tests as requiring a live API key and populated database",
]
```

### `agentic_rag/config.py`
Append:
```python
# Agent models (Step 5)
ORCHESTRATOR_MODEL: str = os.getenv("ORCHESTRATOR_MODEL", "opus")
SYNTHESIS_MODEL: str = os.getenv("SYNTHESIS_MODEL", "opus")
SQL_AGENT_MODEL: str = os.getenv("SQL_AGENT_MODEL", "sonnet")
RETRIEVAL_AGENT_MODEL: str = os.getenv("RETRIEVAL_AGENT_MODEL", "sonnet")
DECOMPOSER_MODEL: str = os.getenv("DECOMPOSER_MODEL", "sonnet")
ROUTER_MODEL: str = os.getenv("ROUTER_MODEL", "haiku")

MCP_SERVER_NAME: str = "rag_tools"
MCP_SERVER_COMMAND: list[str] = ["uv", "run", "agentic-rag-mcp"]
```

---

## Implementation Sequence

1. `uv add claude-agent-sdk` — adds to pyproject.toml and uv.lock
2. `uv add --dev pytest-asyncio` — adds to dev dependencies
3. Modify `agentic_rag/config.py` — append model constants
4. Modify `pyproject.toml` — add pytest config section
5. Create `agentic_rag/agents/prompts.py`
6. Create `agentic_rag/agents/orchestrator.py`
7. `touch tests/__init__.py`
8. Create `tests/test_agents.py`
9. `uv run pytest tests/test_agents.py -v -m "not integration"` — all unit tests pass
10. Manual smoke test with live API key

---

## Pre-implementation Verification Note

After `uv add claude-agent-sdk`, confirm the exact field name on `AgentDefinition` for
per-agent tool access before writing the code:

```python
import inspect
from claude_agent_sdk import AgentDefinition
print(inspect.signature(AgentDefinition))
```

The plan uses `tools=` based on SDK documentation. If the actual field is `allowed_tools=`,
apply a find-replace in orchestrator.py before running.

---

## Risks and Trade-offs

| Risk | Mitigation |
|---|---|
| SDK pre-1.0: field names may differ from docs | Verify AgentDefinition signature after install |
| `"Agent"` tool name for subagent spawning | Confirm against installed SDK; it's the documented built-in |
| MCP server cold start adds latency | Acceptable; can pre-warm in production |
| Orchestrator context grows for complex queries | Synthesis gets XML-structured blocks, not raw history |
| SQL Agent generates invalid SQL | tools.py _validate_sql catches it; SQL Agent prompted to call list_available_metrics first |
| asyncio.run() in run_query_sync fails in async contexts | Documented in docstring; callers in async context use await run_query() directly |

---

## Full Code

See plan content above. Key excerpts:

### orchestrator.py — MCP scoping
```python
SQL_AGENT = AgentDefinition(
    description="...",
    prompt=SQL_AGENT_PROMPT,
    model=SQL_AGENT_MODEL,
    tools=[
        "mcp__rag_tools__query_financials",
        "mcp__rag_tools__list_available_metrics",
        "mcp__rag_tools__get_company_info",
    ],
)

RETRIEVAL_AGENT = AgentDefinition(
    description="...",
    prompt=RETRIEVAL_AGENT_PROMPT,
    model=RETRIEVAL_AGENT_MODEL,
    tools=[
        "mcp__rag_tools__search_filings",
        "mcp__rag_tools__get_company_info",
    ],
)
```

### orchestrator.py — run_query prompt injection
```python
async def run_query(user_question: str) -> str:
    full_prompt = f"{ORCHESTRATOR_PROMPT}\n\n---\n\nUser question: {user_question}"
    options = _make_options()
    answer = await _run_agent(full_prompt, options)
    return answer
```

### orchestrator.py — top-level options (no system_prompt field)
```python
def _make_options() -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        model=ORCHESTRATOR_MODEL,
        agents={...},
        mcp_servers=_MCP_SERVERS,
        allowed_tools=["Agent"],
    )
```
