"""Section-aware chunker for SEC EDGAR 10-K and 10-Q narrative text.

Extracts prose sections from edgartools TenK/TenQ objects, strips table
markup, and splits into overlapping token-aware chunks.

Step 3 of the agentic RAG pipeline.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

import tiktoken

from agentic_rag.config import (
    CHUNK_OVERLAP_TOKENS,
    CHUNK_TARGET_TOKENS,
    TIKTOKEN_ENCODING,
)

logger = logging.getLogger(__name__)

# Stable namespace for deterministic chunk IDs
_CHUNK_NS = uuid.UUID("12345678-1234-5678-1234-567812345678")

# Section attribute name -> canonical section_type label
# Ordered by priority within each form type (most important sections first)
_TENK_SECTIONS: list[tuple[str, str]] = [
    ("management_discussion_and_analysis", "mda"),
    ("risk_factors", "risk_factors"),
    ("business", "business"),
    ("quantitative_and_qualitative_disclosures_about_market_risk", "market_risk"),
]

_TENQ_SECTIONS: list[tuple[str, str]] = [
    ("management_discussion_and_analysis", "mda"),
    ("risk_factors", "risk_factors"),
    ("quantitative_and_qualitative_disclosures_about_market_risk", "market_risk"),
]

# Minimum characters for a section to be worth chunking
_MIN_SECTION_CHARS = 200


def _get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(TIKTOKEN_ENCODING)


def _strip_tables(text: str) -> str:
    """Remove inline HTML/markdown table markup from edgartools text output.

    Tables are already stored as structured data in DuckDB, so we strip them
    here to prevent low-quality numeric chunks from polluting the vector store.
    """
    # Remove HTML table blocks
    text = re.sub(r"<table[^>]*>.*?</table>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    # Remove remaining HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Collapse runs of whitespace/newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def _sliding_window_chunks(
    text: str,
    enc: tiktoken.Encoding,
    target_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split text into overlapping token-window chunks."""
    tokens = enc.encode(text)
    if not tokens:
        return []

    stride = target_tokens - overlap_tokens
    if stride <= 0:
        raise ValueError(
            f"overlap_tokens ({overlap_tokens}) must be < target_tokens ({target_tokens})"
        )

    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + target_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)
        if chunk_text.strip():
            chunks.append(chunk_text)
        if end == len(tokens):
            break
        start += stride

    return chunks


def extract_chunks(
    filing_obj: Any,
    ticker: str,
    filing_type: str,  # "10-K" or "10-Q"
    fiscal_year: int,
    fiscal_quarter: int | None,
    filing_date: str,  # ISO 8601 "YYYY-MM-DD"
) -> list[dict[str, Any]]:
    """Extract and chunk all narrative sections from a filing object.

    Returns:
        List of chunk dicts, each with keys:
            chunk_id, text, company_ticker, filing_type, fiscal_year,
            fiscal_quarter, section_type, filing_date, chunk_index,
            total_chunks.
    """
    enc = _get_encoding()
    section_map = _TENK_SECTIONS if filing_type == "10-K" else _TENQ_SECTIONS
    all_chunks: list[dict[str, Any]] = []

    for attr_name, section_type in section_map:
        raw_text = getattr(filing_obj, attr_name, None)
        if not raw_text or not isinstance(raw_text, str):
            logger.debug(
                "[%s] Section '%s' not available for %s %s",
                ticker,
                attr_name,
                filing_type,
                fiscal_year,
            )
            continue

        cleaned = _strip_tables(raw_text)
        if len(cleaned) < _MIN_SECTION_CHARS:
            logger.debug(
                "[%s] Section '%s' too short (%d chars), skipping",
                ticker,
                section_type,
                len(cleaned),
            )
            continue

        chunks = _sliding_window_chunks(
            text=cleaned,
            enc=enc,
            target_tokens=CHUNK_TARGET_TOKENS,
            overlap_tokens=CHUNK_OVERLAP_TOKENS,
        )

        logger.info(
            "[%s] %s %s section '%s': %d chunks from %d chars",
            ticker,
            filing_type,
            fiscal_year,
            section_type,
            len(chunks),
            len(cleaned),
        )

        for i, chunk_text in enumerate(chunks):
            # Deterministic chunk ID for idempotent re-runs
            chunk_id = str(
                uuid.uuid5(
                    _CHUNK_NS,
                    f"{ticker}|{filing_type}|{fiscal_year}|{fiscal_quarter}|{section_type}|{i}",
                )
            )
            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "company_ticker": ticker,
                    "filing_type": filing_type,
                    "fiscal_year": fiscal_year,
                    "fiscal_quarter": fiscal_quarter if fiscal_quarter is not None else 0,
                    "section_type": section_type,
                    "filing_date": filing_date,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                }
            )

    logger.info(
        "[%s] %s %s: extracted %d total chunks across %d sections",
        ticker,
        filing_type,
        fiscal_year,
        len(all_chunks),
        len(section_map),
    )
    return all_chunks
