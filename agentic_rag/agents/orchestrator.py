"""Async orchestrator for the agentic-RAG multi-agent pipeline.

Entry points:
    run_query(question)       — async, for use in async contexts
    run_query_sync(question)  — sync wrapper, for CLI / scripts
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator

from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions, query
from claude_agent_sdk.types import McpStdioServerConfig, ResultMessage

from agentic_rag.agents.prompts import (
    DECOMPOSER_PROMPT,
    ORCHESTRATOR_PROMPT,
    RETRIEVAL_AGENT_PROMPT,
    ROUTER_PROMPT,
    SQL_AGENT_PROMPT,
    SYNTHESIS_AGENT_PROMPT,
)
from agentic_rag.config import (
    DECOMPOSER_MODEL,
    MCP_SERVER_COMMAND,
    MCP_SERVER_NAME,
    ORCHESTRATOR_MODEL,
    RETRIEVAL_AGENT_MODEL,
    ROUTER_MODEL,
    SQL_AGENT_MODEL,
    SYNTHESIS_MODEL,
)

logger = logging.getLogger(__name__)


class AgentError(Exception):
    """Raised when the orchestrator pipeline fails unrecoverably."""


# ---------------------------------------------------------------------------
# Agent definitions
# ---------------------------------------------------------------------------

ROUTER_AGENT = AgentDefinition(
    description=(
        "Classifies query intent into: numeric, qualitative, hybrid, comparison, or complex"
    ),
    prompt=ROUTER_PROMPT,
    model=ROUTER_MODEL,
)

DECOMPOSER_AGENT = AgentDefinition(
    description="Decomposes complex multi-part questions into atomic sub-queries",
    prompt=DECOMPOSER_PROMPT,
    model=DECOMPOSER_MODEL,
)

SQL_AGENT = AgentDefinition(
    description="Translates natural language to SQL and queries the DuckDB financial database",
    prompt=SQL_AGENT_PROMPT,
    model=SQL_AGENT_MODEL,
    tools=[
        "mcp__rag_tools__query_financials",
        "mcp__rag_tools__list_available_metrics",
        "mcp__rag_tools__get_company_info",
    ],
)

RETRIEVAL_AGENT = AgentDefinition(
    description="Searches SEC filing narratives for qualitative financial information",
    prompt=RETRIEVAL_AGENT_PROMPT,
    model=RETRIEVAL_AGENT_MODEL,
    tools=[
        "mcp__rag_tools__search_filings",
        "mcp__rag_tools__get_company_info",
    ],
)

SYNTHESIS_AGENT = AgentDefinition(
    description="Merges SQL and retrieval results into a cited, cross-checked final answer",
    prompt=SYNTHESIS_AGENT_PROMPT,
    model=SYNTHESIS_MODEL,
)

# ---------------------------------------------------------------------------
# MCP server configuration
# ---------------------------------------------------------------------------

_MCP_SERVERS: dict[str, McpStdioServerConfig] = {
    MCP_SERVER_NAME: McpStdioServerConfig(
        command=MCP_SERVER_COMMAND[0],
        args=MCP_SERVER_COMMAND[1:],
    )
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _make_options() -> ClaudeAgentOptions:
    """Build the top-level ClaudeAgentOptions for the orchestrator."""
    return ClaudeAgentOptions(
        model=ORCHESTRATOR_MODEL,
        agents={
            "router": ROUTER_AGENT,
            "query_decomposer": DECOMPOSER_AGENT,
            "sql_agent": SQL_AGENT,
            "retrieval_agent": RETRIEVAL_AGENT,
            "synthesis_agent": SYNTHESIS_AGENT,
        },
        mcp_servers=_MCP_SERVERS,
        allowed_tools=["Agent"],
        permission_mode="bypassPermissions",
    )


async def _run_agent(prompt: str, options: ClaudeAgentOptions) -> str:
    """Run a single agent call and return the final result text.

    Iterates the SDK's async generator to completion and extracts the
    ``result`` field from the final ResultMessage.

    Raises:
        AgentError: if the run is marked as an error or returns no result.
    """
    result_text: str | None = None
    is_error = False

    stream: AsyncIterator = query(prompt=prompt, options=options)
    async for event in stream:
        if isinstance(event, ResultMessage):
            is_error = event.is_error
            result_text = event.result
            break

    if is_error:
        raise AgentError(f"Agent run failed. Result: {result_text!r}")
    if result_text is None:
        raise AgentError("Agent run returned no result.")

    return result_text


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def run_query(question: str) -> str:
    """Run the full multi-agent pipeline for a financial question.

    The orchestrator agent receives the full ORCHESTRATOR_PROMPT plus the
    user question and uses its subagents (router, sql_agent, retrieval_agent,
    query_decomposer, synthesis_agent) to produce a cited answer.

    Args:
        question: Natural language financial question.

    Returns:
        A synthesized, cited answer string.

    Raises:
        AgentError: If the pipeline fails unrecoverably.
    """
    full_prompt = f"{ORCHESTRATOR_PROMPT}\n\n---\n\nUser question: {question}"
    options = _make_options()
    try:
        return await _run_agent(full_prompt, options)
    except AgentError:
        raise
    except Exception as exc:
        logger.exception("Unexpected error in run_query")
        raise AgentError(f"Pipeline error: {exc}") from exc


def run_query_sync(question: str) -> str:
    """Synchronous wrapper around run_query for CLI and script use.

    Note: Do not call this from within an already-running event loop.
    In async contexts, use ``await run_query(question)`` directly.

    Args:
        question: Natural language financial question.

    Returns:
        A synthesized, cited answer string.
    """
    return asyncio.run(run_query(question))
