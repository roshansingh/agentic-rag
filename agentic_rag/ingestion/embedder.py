"""Embedding pipeline for SEC EDGAR narrative chunks.

Supports voyage-finance-2 (primary) and text-embedding-3-large (fallback).
Provider is selected at startup from EMBEDDING_PROVIDER config.

Step 3 of the agentic RAG pipeline.
"""

from __future__ import annotations

import logging
from typing import Any

from agentic_rag.config import (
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
                f"Unknown EMBEDDING_PROVIDER: {self._provider!r}. Must be 'voyage' or 'openai'."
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
                batch_start,
                batch_start + len(batch),
                len(texts),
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
