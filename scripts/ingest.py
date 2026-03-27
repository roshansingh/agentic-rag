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
                logger.warning("[%s] Not found in DuckDB — run structured ingestion first.", ticker)
                continue

            cik = company_row["cik"]
            filings = store.get_filing_history(cik)
            logger.info(
                "[%s] Found %d filings in DuckDB to process for narrative ingestion",
                ticker,
                len(filings),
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
                    ticker,
                    filing_type,
                    fiscal_year,
                    fiscal_quarter or "annual",
                )
                try:
                    form_filings = company.get_filings(form=filing_type)
                    # Match by period_end_date to find the right filing
                    period_end = str(filing_row["period_end_date"])
                    filing_obj = None
                    for f in form_filings:
                        f_period = str(
                            getattr(f, "period_of_report", None) or getattr(f, "period", None) or ""
                        )[:10]
                        if f_period == period_end:
                            filing_obj = f.obj()
                            break
                    if filing_obj is None:
                        logger.warning(
                            "[%s] Could not match filing for period %s, skipping",
                            ticker,
                            period_end,
                        )
                        continue
                except Exception as exc:
                    logger.warning(
                        "[%s] Could not fetch filing obj for %s %s: %s",
                        ticker,
                        filing_type,
                        fiscal_year,
                        exc,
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
                        ticker,
                        filing_type,
                        fiscal_year,
                        exc,
                    )
                    continue

                if not chunks:
                    logger.info(
                        "[%s] No chunks extracted for %s %s",
                        ticker,
                        filing_type,
                        fiscal_year,
                    )
                    continue

                try:
                    chunks_with_embeddings = embedder.embed_chunks(chunks)
                    vector_store.upsert_chunks(chunks_with_embeddings)
                    logger.info(
                        "[%s] %s %s: embedded and stored %d chunks",
                        ticker,
                        filing_type,
                        fiscal_year,
                        len(chunks),
                    )
                except Exception as exc:
                    logger.error(
                        "[%s] Embedding/storage failed for %s %s: %s",
                        ticker,
                        filing_type,
                        fiscal_year,
                        exc,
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
    logger.info(
        "Structured (DuckDB): %s | Narrative (ChromaDB): %s",
        run_structured,
        run_narrative,
    )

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
        "--tickers",
        nargs="+",
        default=TICKERS,
        help="Tickers to ingest (default: all 5 from config)",
    )
    parser.add_argument(
        "--narrative",
        action="store_true",
        help="Also run narrative ingestion (chunking + ChromaDB)",
    )
    parser.add_argument(
        "--skip-structured",
        action="store_true",
        help="Skip DuckDB structured ingestion (narrative only)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable DEBUG logging",
    )
    args = parser.parse_args()
    main(
        tickers=[t.upper() for t in args.tickers],
        run_structured=not args.skip_structured,
        run_narrative=args.narrative,
        verbose=args.verbose,
    )
