"""One-shot EDGAR ingestion script.

Run with:
    python scripts/ingest.py

Or with specific tickers:
    python scripts/ingest.py --tickers AAPL MSFT

Re-running is safe -- DuckDB store uses ON CONFLICT DO UPDATE (idempotent).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure project root is on the path when run as a script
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


def main(tickers: list[str], verbose: bool = False) -> None:
    configure_logging(verbose)
    logger = logging.getLogger(__name__)

    logger.info("Starting EDGAR ingestion for: %s", ", ".join(tickers))
    logger.info("DuckDB path: %s", DUCKDB_PATH)

    with DuckDBStore(DUCKDB_PATH) as store:
        client = EdgarClient(store)

        for i, ticker in enumerate(tickers, 1):
            logger.info("--- [%d/%d] Processing %s ---", i, len(tickers), ticker)
            t0 = time.time()
            try:
                client.ingest_ticker(ticker)
            except Exception as exc:
                logger.error("[%s] Ingestion failed: %s", ticker, exc)
            elapsed = time.time() - t0
            logger.info("[%s] Done in %.1fs", ticker, elapsed)

    logger.info("Ingestion complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest SEC EDGAR filings into DuckDB.")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=TICKERS,
        help="Tickers to ingest (default: all 5 from config)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable DEBUG logging",
    )
    args = parser.parse_args()
    main(tickers=[t.upper() for t in args.tickers], verbose=args.verbose)
