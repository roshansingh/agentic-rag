"""Tests for the agent orchestrator pipeline (Step 5).

Unit tests use mocked _run_agent calls and do not require an API key.
Integration tests are skipped unless ANTHROPIC_API_KEY is set.

Run unit tests only:
    uv run pytest tests/test_agents.py -v -m "not integration"
"""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, patch

import pytest

from agentic_rag.agents.orchestrator import (
    DECOMPOSER_AGENT,
    RETRIEVAL_AGENT,
    ROUTER_AGENT,
    SQL_AGENT,
    SYNTHESIS_AGENT,
    AgentError,
    run_query,
)
from agentic_rag.agents.prompts import (
    DECOMPOSER_PROMPT,
    ORCHESTRATOR_PROMPT,
    ROUTER_PROMPT,
    SQL_AGENT_PROMPT,
)


class TestPrompts:
    """Verify prompt content covers required schema and instruction elements."""

    # --- SQL_AGENT_PROMPT ---
    def test_sql_prompt_has_companies_table(self):
        assert "companies" in SQL_AGENT_PROMPT

    def test_sql_prompt_has_filings_table(self):
        assert "filings" in SQL_AGENT_PROMPT

    def test_sql_prompt_has_financial_metrics_table(self):
        assert "financial_metrics" in SQL_AGENT_PROMPT

    def test_sql_prompt_has_canonical_metrics(self):
        for metric in ["revenue", "gross_profit", "net_income", "free_cash_flow", "total_equity"]:
            assert metric in SQL_AGENT_PROMPT, (
                f"Canonical metric '{metric}' missing from SQL_AGENT_PROMPT"
            )

    def test_sql_prompt_has_few_shot_examples(self):
        # 5 examples means at least 5 SELECT statements
        assert SQL_AGENT_PROMPT.count("SELECT") >= 5

    def test_sql_prompt_has_duckdb_notes(self):
        assert "DuckDB" in SQL_AGENT_PROMPT or "QUALIFY" in SQL_AGENT_PROMPT

    def test_sql_prompt_instructs_list_metrics_first(self):
        assert "list_available_metrics" in SQL_AGENT_PROMPT

    # --- Other prompts ---
    def test_router_prompt_has_all_intents(self):
        for intent in ["numeric", "qualitative", "hybrid", "comparison", "complex"]:
            assert intent in ROUTER_PROMPT, f"Intent '{intent}' missing from ROUTER_PROMPT"

    def test_router_prompt_requests_json(self):
        assert "JSON" in ROUTER_PROMPT or "json" in ROUTER_PROMPT

    def test_decomposer_prompt_requests_json(self):
        assert "JSON" in DECOMPOSER_PROMPT or "json" in DECOMPOSER_PROMPT

    def test_orchestrator_prompt_lists_all_agents(self):
        for agent_name in [
            "router",
            "query_decomposer",
            "sql_agent",
            "retrieval_agent",
            "synthesis_agent",
        ]:
            assert agent_name in ORCHESTRATOR_PROMPT, (
                f"Agent '{agent_name}' missing from ORCHESTRATOR_PROMPT"
            )


class TestAgentDefinitions:
    """Verify tool scoping is correct for each agent."""

    def test_sql_agent_has_query_financials_tool(self):
        assert "mcp__rag_tools__query_financials" in (SQL_AGENT.tools or [])

    def test_sql_agent_has_list_metrics_tool(self):
        assert "mcp__rag_tools__list_available_metrics" in (SQL_AGENT.tools or [])

    def test_sql_agent_has_company_info_tool(self):
        assert "mcp__rag_tools__get_company_info" in (SQL_AGENT.tools or [])

    def test_retrieval_agent_has_search_filings_tool(self):
        assert "mcp__rag_tools__search_filings" in (RETRIEVAL_AGENT.tools or [])

    def test_retrieval_agent_has_company_info_tool(self):
        assert "mcp__rag_tools__get_company_info" in (RETRIEVAL_AGENT.tools or [])

    def test_router_agent_has_no_tools(self):
        assert ROUTER_AGENT.tools is None or len(ROUTER_AGENT.tools) == 0

    def test_decomposer_agent_has_no_tools(self):
        assert DECOMPOSER_AGENT.tools is None or len(DECOMPOSER_AGENT.tools) == 0

    def test_synthesis_agent_has_no_tools(self):
        assert SYNTHESIS_AGENT.tools is None or len(SYNTHESIS_AGENT.tools) == 0


class TestRunQuery:
    """Unit tests for run_query with mocked _run_agent."""

    async def test_run_query_returns_string(self):
        mock_answer = "Apple's revenue for FY2023 was $383.3 billion."
        with patch(
            "agentic_rag.agents.orchestrator._run_agent", new_callable=AsyncMock
        ) as mock:
            mock.return_value = mock_answer
            result = await run_query("What was Apple's revenue in 2023?")
        assert result == mock_answer

    async def test_run_query_includes_question_in_prompt(self):
        captured_prompts: list[str] = []

        async def capture(prompt: str, options):  # noqa: ANN001
            captured_prompts.append(prompt)
            return "mock answer"

        with patch("agentic_rag.agents.orchestrator._run_agent", side_effect=capture):
            await run_query("What is AAPL gross margin?")

        assert len(captured_prompts) == 1
        assert "What is AAPL gross margin?" in captured_prompts[0]
        assert ORCHESTRATOR_PROMPT in captured_prompts[0]

    async def test_run_query_raises_agent_error_on_failure(self):
        with patch(
            "agentic_rag.agents.orchestrator._run_agent", new_callable=AsyncMock
        ) as mock:
            mock.side_effect = AgentError("mock pipeline failure")
            with pytest.raises(AgentError, match="mock pipeline failure"):
                await run_query("Will this fail?")


@pytest.mark.integration
async def test_full_pipeline_smoke():
    """Integration smoke test: requires ANTHROPIC_API_KEY and populated database.

    Run with:
        ANTHROPIC_API_KEY=sk-... uv run pytest tests/test_agents.py -v -m integration
    """
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set — skipping integration test")

    result = await run_query("What was Apple's revenue in fiscal year 2023?")
    assert isinstance(result, str)
    assert len(result) > 50, "Expected a substantive answer, got too short a response"
