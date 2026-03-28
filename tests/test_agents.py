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
    VERIFICATION_AGENT,
    AgentError,
    run_query,
)
from agentic_rag.agents.prompts import (
    DECOMPOSER_PROMPT,
    ORCHESTRATOR_PROMPT,
    RETRIEVAL_AGENT_PROMPT,
    ROUTER_PROMPT,
    SQL_AGENT_PROMPT,
    SYNTHESIS_AGENT_PROMPT,
    VERIFICATION_AGENT_PROMPT,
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

        # First call: main pipeline (orchestrator + question)
        # Second call: verification agent
        assert len(captured_prompts) == 2
        assert "What is AAPL gross margin?" in captured_prompts[0]
        assert ORCHESTRATOR_PROMPT in captured_prompts[0]

    async def test_run_query_raises_agent_error_on_failure(self):
        with patch(
            "agentic_rag.agents.orchestrator._run_agent", new_callable=AsyncMock
        ) as mock:
            mock.side_effect = AgentError("mock pipeline failure")
            with pytest.raises(AgentError, match="mock pipeline failure"):
                await run_query("Will this fail?")


class TestVerificationAgent:
    """Tests for the VERIFICATION_AGENT definition."""

    def test_verification_agent_has_query_financials_tool(self):
        assert "mcp__rag_tools__query_financials" in (VERIFICATION_AGENT.tools or [])

    def test_verification_agent_has_list_metrics_tool(self):
        assert "mcp__rag_tools__list_available_metrics" in (VERIFICATION_AGENT.tools or [])

    def test_verification_agent_has_company_info_tool(self):
        assert "mcp__rag_tools__get_company_info" in (VERIFICATION_AGENT.tools or [])


class TestRunQueryVerification:
    """Unit tests for the verification step in run_query."""

    async def test_run_query_calls_verification(self):
        """_run_agent must be called twice: once for main pipeline, once for verification."""
        call_count = 0

        async def counting_run_agent(prompt, options):
            nonlocal call_count
            call_count += 1
            return "synthesis output" if call_count == 1 else "verified output"

        with patch("agentic_rag.agents.orchestrator._run_agent", side_effect=counting_run_agent):
            result = await run_query("What was Apple's revenue in 2023?")

        assert call_count == 2
        assert result == "verified output"

    async def test_run_query_verification_failure_returns_synthesis(self):
        """If verification raises AgentError, run_query returns the synthesis output."""
        synthesis_output = "Apple's revenue was $383.3 billion."
        call_count = 0

        async def failing_verification(prompt, options):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return synthesis_output
            raise AgentError("verification failed")

        with patch("agentic_rag.agents.orchestrator._run_agent", side_effect=failing_verification):
            with patch("agentic_rag.agents.orchestrator.logger") as mock_logger:
                result = await run_query("What was Apple's revenue in 2023?")

        assert result == synthesis_output
        mock_logger.warning.assert_called()

    async def test_run_query_logs_low_confidence(self):
        """Low-confidence answers trigger a logger.warning call."""
        low_conf_answer = "LOW CONFIDENCE (retrieval quality poor)\nSome answer."

        async def mock_run_agent(prompt, options):
            return low_conf_answer

        with patch("agentic_rag.agents.orchestrator._run_agent", side_effect=mock_run_agent):
            with patch("agentic_rag.agents.orchestrator.logger") as mock_logger:
                await run_query("Some question?")

        warning_calls = [str(c) for c in mock_logger.warning.call_args_list]
        assert any("Low-confidence" in c for c in warning_calls)

    async def test_run_query_logs_unverified_numbers(self):
        """Answers with (unverified) annotations trigger a logger.warning call."""
        unverified_answer = "Revenue was $100B (unverified). [AAPL, 10-K, FY2023, income_statement]"

        async def mock_run_agent(prompt, options):
            return unverified_answer

        with patch("agentic_rag.agents.orchestrator._run_agent", side_effect=mock_run_agent):
            with patch("agentic_rag.agents.orchestrator.logger") as mock_logger:
                await run_query("Some question?")

        warning_calls = [str(c) for c in mock_logger.warning.call_args_list]
        assert any("unverified" in c.lower() for c in warning_calls)


class TestPromptContent:
    """Smoke tests for prompt content."""

    def test_synthesis_prompt_citation_format(self):
        assert "[TICKER, FILING_TYPE, FISCAL_YEAR, SECTION]" in SYNTHESIS_AGENT_PROMPT

    def test_retrieval_prompt_distance_thresholds(self):
        assert "0.30" in RETRIEVAL_AGENT_PROMPT
        assert "0.50" in RETRIEVAL_AGENT_PROMPT

    def test_verification_prompt_checklist_sections(self):
        assert "Numeric Accuracy" in VERIFICATION_AGENT_PROMPT
        assert "Citation Completeness" in VERIFICATION_AGENT_PROMPT
        assert "Confidence Assessment" in VERIFICATION_AGENT_PROMPT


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
