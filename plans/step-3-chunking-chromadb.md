# Step 3: Chunking + ChromaDB Ingestion — Implementation Plan

**STATUS: APPROVED**

## Overview

Step 3 adds narrative text search to the agentic-RAG pipeline. It reads the `filing.obj()` objects already established in Step 2, extracts narrative sections (MD&A, Risk Factors, Business Overview, Item 1), splits them into overlapping token-aware chunks, embeds them via voyage-finance-2 (with OpenAI fallback), and stores them in ChromaDB with rich metadata for pre-filtered retrieval.

Three new files are created:
- `src/ingestion/chunker.py`
- `src/ingestion/embedder.py`
- `src/storage/vector_store.py`

Two existing files are updated:
- `src/config.py` — add ChromaDB path, embedding config, chunk config
- `scripts/ingest.py` — add `--narrative` flag and narrative pipeline invocation

One file updated:
- `pyproject.toml` — add `chromadb`, `voyageai`, `openai`, `tiktoken`

---

## Design Decisions

### 1. Embedding model configuration

Support voyage-finance-2 as primary with text-embedding-3-large as fallback. The config determines which is used at runtime based on which API key is present. This is set in `src/config.py` and read by `embedder.py`. No dynamic switching during a run — pick one at startup.

### 2. Section extraction from edgartools

`TenK` and `TenQ` objects from `filing.obj()` expose sections as string properties. The known attributes are:
- `obj.business` — Item 1 Business Overview (10-K only)
- `obj.risk_factors` — Item 1A Risk Factors
- `obj.management_discussion_and_analysis` — Item 7 / Item 2 MD&A
- `obj.quantitative_and_qualitative_disclosures_about_market_risk` — Item 7A (10-K) / Item 3 (10-Q)

Each returns a string (or None if the section is unavailable). Tables embedded in these strings should be stripped before chunking — they are already in DuckDB as structured metrics, and chunking raw table text would degrade retrieval quality.

### 3. Chunking strategy

Token-based chunking using `tiktoken` (cl100k_base tokenizer, compatible with both voyage and OpenAI models). Target 750 tokens per chunk, 150-token overlap (20%). Chunks are produced by a sliding window over tokenized text, decoded back to strings.

### 4. ChromaDB collection design

Single collection: `sec_filings_narrative`. Metadata schema per document:
```
chunk_id         str   (UUID5 deterministic, used as ChromaDB document ID)
company_ticker   str   (e.g. "AAPL")
filing_type      str   ("10-K" or "10-Q")
fiscal_year      int
fiscal_quarter   int   (stored as 0 for annual)
section_type     str   (e.g. "risk_factors", "mda", "business", "market_risk")
filing_date      str   (ISO 8601)
chunk_index      int   (0-based position within section)
total_chunks     int   (total chunks in this section)
```

ChromaDB metadata values must be str/int/float/bool. `fiscal_quarter` is stored as 0 for annual filings to avoid None.

### 5. Integration with ingest.py

Add `--narrative` flag (off by default). When passed, run the narrative pipeline after (or instead of, with `--skip-structured`) the structured DuckDB pipeline. The narrative pipeline takes the same ticker list from `--tickers`. This keeps the existing structured ingestion behavior unchanged.

---

## New Dependencies

Add to `pyproject.toml`:
```
chromadb>=0.6,<1.0
voyageai>=0.3
openai>=1.0          # fallback embedder
tiktoken>=0.7        # token-counting for chunking
```

---

## Deliverable 1: `src/config.py` — additions

```python
# ---------------------------------------------------------------------------
# ChromaDB
# ---------------------------------------------------------------------------
CHROMA_DIR: Path = PROJECT_ROOT / "data" / "chroma"

# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
VOYAGE_API_KEY: str = os.getenv("VOYAGE_API_KEY", "")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

# Preferred model: "voyage" or "openai". Auto-detected from available keys.
EMBEDDING_PROVIDER: str = os.getenv(
    "EMBEDDING_PROVIDER",
    "voyage" if os.getenv("VOYAGE_API_KEY") else "openai",
)
VOYAGE_MODEL: str = "voyage-finance-2"
OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-large"
EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_TARGET_TOKENS: int = int(os.getenv("CHUNK_TARGET_TOKENS", "750"))
CHUNK_OVERLAP_TOKENS: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "150"))
TIKTOKEN_ENCODING: str = "cl100k_base"
```

---

## Deliverable 2: `src/ingestion/chunker.py`

**Responsibilities:**
1. Accept a `filing.obj()` (TenK or TenQ), ticker, and filing metadata
2. Extract text from known section attributes with a priority list per form type
3. Strip HTML/XBRL artifacts from the raw text
4. Token-aware sliding-window chunking
5. Return a list of chunk dicts ready for embedding + ChromaDB insertion

```python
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

from src.config import (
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
    filing_type: str,   # "10-K" or "10-Q"
    fiscal_year: int,
    fiscal_quarter: int | None,
    filing_date: str,   # ISO 8601 "YYYY-MM-DD"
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
                ticker, attr_name, filing_type, fiscal_year,
            )
            continue

        cleaned = _strip_tables(raw_text)
        if len(cleaned) < _MIN_SECTION_CHARS:
            logger.debug(
                "[%s] Section '%s' too short (%d chars), skipping",
                ticker, section_type, len(cleaned),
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
            ticker, filing_type, fiscal_year, section_type,
            len(chunks), len(cleaned),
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
        ticker, filing_type, fiscal_year, len(all_chunks), len(section_map),
    )
    return all_chunks
```

---

## Deliverable 3: `src/ingestion/embedder.py`

**Responsibilities:**
1. Accept a list of chunk dicts (from `chunker.extract_chunks`)
2. Batch-embed the text fields using configured provider
3. Return (chunk_dicts, embeddings) ready for ChromaDB insertion

```python
"""Embedding pipeline for SEC EDGAR narrative chunks.

Supports voyage-finance-2 (primary) and text-embedding-3-large (fallback).
Provider is selected at startup from EMBEDDING_PROVIDER config.

Step 3 of the agentic RAG pipeline.
"""

from __future__ import annotations

import logging
from typing import Any

from src.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_EMBEDDING_MODEL,
    VOYAGE_API_KEY,
    VOYAGE_MODEL,
)

logger = logging.getLogger(__name__)


class Embedder:
    """Wraps voyage-finance-2 or OpenAI text-embedding-3-large."""

    def __init__(self) -> None:
        self._provider = EMBEDDING_PROVIDER
        self._batch_size = EMBEDDING_BATCH_SIZE
        self._client = self._init_client()
        logger.info("Embedder initialized with provider: %s", self._provider)

    def _init_client(self) -> Any:
        if self._provider == "voyage":
            if not VOYAGE_API_KEY:
                raise RuntimeError(
                    "VOYAGE_API_KEY is not set. Either set it or use "
                    "EMBEDDING_PROVIDER=openai with OPENAI_API_KEY."
                )
            import voyageai
            return voyageai.Client(api_key=VOYAGE_API_KEY)

        elif self._provider == "openai":
            if not OPENAI_API_KEY:
                raise RuntimeError(
                    "OPENAI_API_KEY is not set. Either set it or use "
                    "EMBEDDING_PROVIDER=voyage with VOYAGE_API_KEY."
                )
            from openai import OpenAI
            return OpenAI(api_key=OPENAI_API_KEY)

        else:
            raise ValueError(
                f"Unknown EMBEDDING_PROVIDER: {self._provider!r}. "
                "Must be 'voyage' or 'openai'."
            )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of strings. Returns one embedding vector per input text."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []

        for batch_start in range(0, len(texts), self._batch_size):
            batch = texts[batch_start : batch_start + self._batch_size]
            embeddings = self._embed_batch(batch)
            all_embeddings.extend(embeddings)
            logger.debug(
                "Embedded batch %d-%d / %d",
                batch_start, batch_start + len(batch), len(texts),
            )

        return all_embeddings

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._provider == "voyage":
            result = self._client.embed(
                texts,
                model=VOYAGE_MODEL,
                input_type="document",
            )
            return result.embeddings

        else:  # openai
            response = self._client.embeddings.create(
                input=texts,
                model=OPENAI_EMBEDDING_MODEL,
            )
            return [item.embedding for item in response.data]

    def embed_chunks(
        self, chunks: list[dict[str, Any]]
    ) -> list[tuple[dict[str, Any], list[float]]]:
        """Embed all chunks and return (chunk, embedding) pairs."""
        texts = [c["text"] for c in chunks]
        embeddings = self.embed_texts(texts)
        return list(zip(chunks, embeddings, strict=True))
```

---

## Deliverable 4: `src/storage/vector_store.py`

**Responsibilities:**
1. Wrap ChromaDB in embedded mode
2. Upsert chunks with embeddings (idempotent via chunk_id as document ID)
3. Provide `search()` method with metadata pre-filtering

```python
"""ChromaDB vector store wrapper for SEC EDGAR narrative chunks.

Single collection 'sec_filings_narrative' with metadata pre-filtering support.
Embedded (local) mode — no server required.

Step 3 of the agentic RAG pipeline.
"""

from __future__ import annotations

import logging
from typing import Any

import chromadb
from chromadb.config import Settings

from src.config import CHROMA_DIR

logger = logging.getLogger(__name__)

COLLECTION_NAME = "sec_filings_narrative"


class VectorStore:
    """ChromaDB wrapper for narrative chunk storage and retrieval."""

    def __init__(self) -> None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorStore initialized. Collection '%s' has %d documents.",
            COLLECTION_NAME,
            self._collection.count(),
        )

    def upsert_chunks(
        self,
        chunks_with_embeddings: list[tuple[dict[str, Any], list[float]]],
    ) -> None:
        """Upsert chunks into ChromaDB. Idempotent via chunk_id as document ID."""
        if not chunks_with_embeddings:
            return

        ids: list[str] = []
        embeddings: list[list[float]] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for chunk, embedding in chunks_with_embeddings:
            ids.append(chunk["chunk_id"])
            embeddings.append(embedding)
            documents.append(chunk["text"])
            metadatas.append(
                {
                    "company_ticker": chunk["company_ticker"],
                    "filing_type": chunk["filing_type"],
                    "fiscal_year": chunk["fiscal_year"],
                    "fiscal_quarter": chunk["fiscal_quarter"],  # 0 for annual
                    "section_type": chunk["section_type"],
                    "filing_date": chunk["filing_date"],
                    "chunk_index": chunk["chunk_index"],
                    "total_chunks": chunk["total_chunks"],
                }
            )

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info("Upserted %d chunks into ChromaDB.", len(ids))

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search for nearest chunks by embedding similarity.

        Args:
            query_embedding: Query vector (same dimension as stored embeddings).
            n_results: Maximum number of results to return.
            filters: Optional ChromaDB `where` clause dict for metadata filtering.
                     Example: {"company_ticker": "AAPL", "fiscal_year": 2024}
                     For multi-value filters: {"company_ticker": {"$in": ["AAPL", "GOOG"]}}

        Returns:
            List of result dicts with keys:
                chunk_id, text, distance, company_ticker, filing_type,
                fiscal_year, fiscal_quarter, section_type, filing_date,
                chunk_index, total_chunks.
        """
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if filters:
            kwargs["where"] = filters

        try:
            result = self._collection.query(**kwargs)
        except Exception as exc:
            logger.error("ChromaDB query failed: %s", exc)
            return []

        results: list[dict[str, Any]] = []
        if not result["ids"] or not result["ids"][0]:
            return results

        for i, chunk_id in enumerate(result["ids"][0]):
            meta = result["metadatas"][0][i] if result["metadatas"] else {}
            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": result["documents"][0][i] if result["documents"] else "",
                    "distance": result["distances"][0][i] if result["distances"] else None,
                    **meta,
                }
            )

        return results

    def count(self) -> int:
        """Return total number of documents in the collection."""
        return self._collection.count()

    def close(self) -> None:
        """Flush and close the ChromaDB client."""
        self._client = None  # type: ignore[assignment]
        self._collection = None  # type: ignore[assignment]
        logger.info("VectorStore closed.")

    def __enter__(self) -> VectorStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
```

---

## Deliverable 5: `scripts/ingest.py` — updated

The script gains two new flags: `--narrative` (embed and store narrative chunks) and `--skip-structured` (skip the DuckDB structured pipeline). Default behavior (no flags) runs structured only, preserving backward compatibility.

The narrative pipeline:
1. Looks up already-ingested filings from DuckDB (reuses the `filings` table)
2. Re-fetches `filing.obj()` for each filing (edgartools caches locally)
3. Extracts chunks via `chunker.extract_chunks()`
4. Embeds via `Embedder.embed_chunks()`
5. Upserts via `VectorStore.upsert_chunks()`

**Note:** Hoist `Company(ticker)` outside the per-filing inner loop to avoid redundant object creation.

```python
"""One-shot EDGAR ingestion script.

Run with:
    python scripts/ingest.py                    # structured only (DuckDB)
    python scripts/ingest.py --narrative        # structured + narrative (ChromaDB)
    python scripts/ingest.py --skip-structured --narrative  # narrative only

Or with specific tickers:
    python scripts/ingest.py --tickers AAPL MSFT --narrative
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DUCKDB_PATH, TICKERS
from src.ingestion.edgar_client import EdgarClient
from src.storage.duckdb_store import DuckDBStore


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )


def run_structured_ingestion(tickers: list[str], store: DuckDBStore) -> None:
    """Run Step 2: fetch EDGAR filings and store structured metrics in DuckDB."""
    logger = logging.getLogger(__name__)
    client = EdgarClient(store)
    for i, ticker in enumerate(tickers, 1):
        logger.info("--- [%d/%d] Structured: %s ---", i, len(tickers), ticker)
        t0 = time.time()
        try:
            client.ingest_ticker(ticker)
        except Exception as exc:
            logger.error("[%s] Structured ingestion failed: %s", ticker, exc)
        logger.info("[%s] Done in %.1fs", ticker, time.time() - t0)


def run_narrative_ingestion(tickers: list[str], store: DuckDBStore) -> None:
    """Run Step 3: chunk and embed narrative text into ChromaDB."""
    from edgar import Company, set_identity

    from src.config import EDGAR_IDENTITY
    from src.ingestion.chunker import extract_chunks
    from src.ingestion.embedder import Embedder
    from src.storage.vector_store import VectorStore

    logger = logging.getLogger(__name__)
    set_identity(EDGAR_IDENTITY)
    embedder = Embedder()

    with VectorStore() as vector_store:
        for ticker in tickers:
            company_row = store.get_company_by_ticker(ticker)
            if not company_row:
                logger.warning(
                    "[%s] Not found in DuckDB — run structured ingestion first.", ticker
                )
                continue

            cik = company_row["cik"]
            filings = store.get_filing_history(cik)
            logger.info(
                "[%s] Found %d filings in DuckDB to process for narrative ingestion",
                ticker, len(filings),
            )

            # Hoist Company object outside the per-filing loop
            try:
                company = Company(ticker)
            except Exception as exc:
                logger.error("[%s] Could not load company from EDGAR: %s", ticker, exc)
                continue

            for filing_row in filings:
                filing_type = filing_row["filing_type"]
                fiscal_year = filing_row["fiscal_year"]
                fiscal_quarter = filing_row["fiscal_quarter"]
                filing_date = str(filing_row["filed_date"])

                logger.info(
                    "[%s] Fetching filing obj: %s %s Q%s",
                    ticker, filing_type, fiscal_year,
                    fiscal_quarter or "annual",
                )
                try:
                    form_filings = company.get_filings(form=filing_type)
                    # Match by period_end_date to find the right filing
                    period_end = str(filing_row["period_end_date"])
                    filing_obj = None
                    for f in form_filings:
                        f_period = str(
                            getattr(f, "period_of_report", None)
                            or getattr(f, "period", None) or ""
                        )[:10]
                        if f_period == period_end:
                            filing_obj = f.obj()
                            break
                    if filing_obj is None:
                        logger.warning(
                            "[%s] Could not match filing for period %s, skipping",
                            ticker, period_end,
                        )
                        continue
                except Exception as exc:
                    logger.warning(
                        "[%s] Could not fetch filing obj for %s %s: %s",
                        ticker, filing_type, fiscal_year, exc,
                    )
                    continue

                try:
                    chunks = extract_chunks(
                        filing_obj=filing_obj,
                        ticker=ticker,
                        filing_type=filing_type,
                        fiscal_year=fiscal_year,
                        fiscal_quarter=fiscal_quarter,
                        filing_date=filing_date,
                    )
                except Exception as exc:
                    logger.warning(
                        "[%s] Chunking failed for %s %s: %s",
                        ticker, filing_type, fiscal_year, exc,
                    )
                    continue

                if not chunks:
                    logger.info(
                        "[%s] No chunks extracted for %s %s", ticker, filing_type, fiscal_year
                    )
                    continue

                try:
                    chunks_with_embeddings = embedder.embed_chunks(chunks)
                    vector_store.upsert_chunks(chunks_with_embeddings)
                    logger.info(
                        "[%s] %s %s: embedded and stored %d chunks",
                        ticker, filing_type, fiscal_year, len(chunks),
                    )
                except Exception as exc:
                    logger.error(
                        "[%s] Embedding/storage failed for %s %s: %s",
                        ticker, filing_type, fiscal_year, exc,
                    )


def main(
    tickers: list[str],
    run_structured: bool,
    run_narrative: bool,
    verbose: bool = False,
) -> None:
    configure_logging(verbose)
    logger = logging.getLogger(__name__)

    logger.info("Tickers: %s", ", ".join(tickers))
    logger.info("Structured (DuckDB): %s | Narrative (ChromaDB): %s",
                run_structured, run_narrative)

    with DuckDBStore(DUCKDB_PATH) as store:
        if run_structured:
            logger.info("=== Phase 1: Structured ingestion ===")
            run_structured_ingestion(tickers, store)

        if run_narrative:
            logger.info("=== Phase 2: Narrative ingestion ===")
            run_narrative_ingestion(tickers, store)

    logger.info("All ingestion complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest SEC EDGAR filings.")
    parser.add_argument(
        "--tickers", nargs="+", default=TICKERS,
        help="Tickers to ingest (default: all 5 from config)",
    )
    parser.add_argument(
        "--narrative", action="store_true",
        help="Also run narrative ingestion (chunking + ChromaDB)",
    )
    parser.add_argument(
        "--skip-structured", action="store_true",
        help="Skip DuckDB structured ingestion (narrative only)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable DEBUG logging",
    )
    args = parser.parse_args()
    main(
        tickers=[t.upper() for t in args.tickers],
        run_structured=not args.skip_structured,
        run_narrative=args.narrative,
        verbose=args.verbose,
    )
```

---

## Implementation Order

1. Update `pyproject.toml` — add 4 dependencies
2. Update `src/config.py` — add ChromaDB path, embedding config, chunk config
3. Create `src/ingestion/chunker.py`
4. Create `src/ingestion/embedder.py`
5. Create `src/storage/vector_store.py`
6. Update `scripts/ingest.py`
7. Run `uv sync`
8. Test: `python scripts/ingest.py --tickers AAPL --narrative --verbose`

---

## Risks and Mitigations

| Risk | Mitigation |
|---|---|
| edgartools section attributes vary by company/year | Wrap each `getattr` in try/except; log and skip missing sections |
| voyage-finance-2 API down or quota exceeded | `EMBEDDING_PROVIDER=openai` fallback, plus batch retry with backoff |
| ChromaDB dimension mismatch on second run (switching providers) | Provider is fixed per config; if switching, delete the chroma dir and re-ingest |
| `tiktoken` not finding cl100k_base offline | tiktoken downloads encodings on first use; ensure network access at first run |
| Re-running creates duplicate chunks | Deterministic UUID5 chunk IDs keyed on (ticker, filing_type, fiscal_year, fiscal_quarter, section_type, chunk_index) ensure idempotent re-runs |
