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

from agentic_rag.config import CHROMA_DIR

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
