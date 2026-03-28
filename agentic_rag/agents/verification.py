"""Post-processing utilities for verifying answer quality.

These functions parse annotations left by the verification agent to produce
structured quality signals. They are non-blocking: they log quality metrics
but do not modify the answer returned to the caller.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Matches: [AAPL, 10-K, FY2023, income_statement] or [AMZN, 10-Q, 2024-Q2, mda]
_CITATION_RE = re.compile(
    r"\[([A-Z]{1,5}),\s*(10-[KQ]),\s*(FY\d{4}|\d{4}-Q[1-4]),\s*([\w_]+)\]"
)

# Matches numeric financial values (with optional $, B, M, K, %)
_NUMBER_RE = re.compile(
    r"\$?[\d,]+\.?\d*\s*(?:billion|million|[BMK%])?",
    re.IGNORECASE,
)

_UNVERIFIED_RE = re.compile(r"\(unverified\)", re.IGNORECASE)
_LOW_CONFIDENCE_RE = re.compile(r"LOW CONFIDENCE", re.IGNORECASE)
_PASSED_RE = re.compile(r"Verification status:\s*PASSED", re.IGNORECASE)


@dataclass
class CitationQuality:
    """Quality signals parsed from a verification-agent answer.

    Attributes:
        citations_found: Number of valid [TICKER, FILING_TYPE, FISCAL_YEAR, SECTION]
            citations found in the answer.
        numeric_values_found: Count of numeric values identified in the answer.
        unverified_count: Number of "(unverified)" annotations left by the
            verification agent (numbers it could not trace to any data source).
        low_confidence: True if the verification agent prepended a LOW CONFIDENCE
            warning (poor retrieval scores or no SQL data).
        verification_passed: True if the verification agent found no corrections
            needed and appended "Verification status: PASSED".
    """

    citations_found: int = 0
    numeric_values_found: int = 0
    unverified_count: int = 0
    low_confidence: bool = False
    verification_passed: bool = False


def parse_citation_quality(answer: str) -> CitationQuality:
    """Parse a verified answer string and return quality metrics.

    Reads annotations left by the verification agent. Does not re-query
    any data source. Intended for logging and observability only.

    Args:
        answer: The final answer string returned by the verification agent.

    Returns:
        CitationQuality with quality signal fields populated.
    """
    return CitationQuality(
        citations_found=len(_CITATION_RE.findall(answer)),
        numeric_values_found=len(_NUMBER_RE.findall(answer)),
        unverified_count=len(_UNVERIFIED_RE.findall(answer)),
        low_confidence=bool(_LOW_CONFIDENCE_RE.search(answer)),
        verification_passed=bool(_PASSED_RE.search(answer)),
    )
