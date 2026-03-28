"""Tests for the verification post-processing utilities (Step 6)."""

from __future__ import annotations

import pytest

from agentic_rag.agents.verification import (
    _CITATION_RE,
    CitationQuality,
    parse_citation_quality,
)


class TestParseCitationQuality:
    def test_parse_citation_quality_clean_answer(self):
        answer = (
            "Apple's revenue was $383.3 billion. "
            "[AAPL, 10-K, FY2023, income_statement]"
        )
        quality = parse_citation_quality(answer)
        assert quality.citations_found == 1
        assert quality.low_confidence is False

    def test_parse_citation_quality_low_confidence(self):
        answer = (
            "LOW CONFIDENCE (retrieval quality poor)\n"
            "Apple's revenue was $383.3 billion."
        )
        quality = parse_citation_quality(answer)
        assert quality.low_confidence is True

    def test_parse_citation_quality_unverified(self):
        answer = "The gross margin was 45% (unverified) based on the filing."
        quality = parse_citation_quality(answer)
        assert quality.unverified_count == 1

    def test_parse_citation_quality_passed(self):
        answer = (
            "Revenue was $383.3 billion. [AAPL, 10-K, FY2023, income_statement]\n"
            "Verification status: PASSED — all numbers match database records."
        )
        quality = parse_citation_quality(answer)
        assert quality.verification_passed is True

    def test_citation_regex_annual_format(self):
        text = "[AAPL, 10-K, FY2023, income_statement]"
        matches = _CITATION_RE.findall(text)
        assert len(matches) == 1
        ticker, filing_type, fiscal_year, section = matches[0]
        assert ticker == "AAPL"
        assert filing_type == "10-K"
        assert fiscal_year == "FY2023"
        assert section == "income_statement"

    def test_citation_regex_quarterly_format(self):
        text = "[AMZN, 10-Q, 2024-Q2, mda]"
        matches = _CITATION_RE.findall(text)
        assert len(matches) == 1
        ticker, filing_type, fiscal_year, section = matches[0]
        assert ticker == "AMZN"
        assert filing_type == "10-Q"
        assert fiscal_year == "2024-Q2"
        assert section == "mda"
