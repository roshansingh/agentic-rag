"""CLI entry point for the Agentic RAG system.

Usage:
    uv run agentic-rag "What was Apple's revenue in FY2024?"   # single question
    uv run agentic-rag                                          # interactive REPL
    uv run agentic-rag --interactive                            # interactive REPL (explicit)
    uv run agentic-rag --verbose                                # enable debug logging
    uv run agentic-rag --version                                # show version
    python main.py "..."                                        # also works in dev

Note: main.py is at the project root rather than inside agentic_rag/ to keep
it accessible as both `python main.py` and via the `agentic-rag` script entry
point. It is included in the wheel build via pyproject.toml so installed usage
works too.
"""

from __future__ import annotations

import argparse
import logging
import sys
from importlib.metadata import PackageNotFoundError, version

# ---------------------------------------------------------------------------
# Configure logging before any agentic_rag imports so the SDK's INFO-level
# noise is suppressed by default. The --verbose flag overrides this in main().
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

# Import only lightweight config values at module level (load_dotenv + env reads only,
# no ChromaDB/DuckDB I/O). Heavy imports (orchestrator, duckdb) are deferred to
# the functions that need them so --version and --help are instant.
from agentic_rag.config import TICKERS as SUPPORTED_TICKERS  # noqa: E402

REPL_PROMPT = "> "
EXIT_COMMANDS = {"quit", "exit", "q"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_version() -> str:
    try:
        return version("agentic-rag")
    except PackageNotFoundError:
        return "unknown (package not installed)"


def _check_api_key() -> None:
    """Verify ANTHROPIC_API_KEY is set. Exits with an actionable message if not."""
    from agentic_rag.config import ANTHROPIC_API_KEY

    if not ANTHROPIC_API_KEY:
        print(
            "Error: ANTHROPIC_API_KEY is not set.\n"
            "Add it to your .env file:\n"
            "    ANTHROPIC_API_KEY=sk-ant-...\n"
            "Or export it in your shell:\n"
            "    export ANTHROPIC_API_KEY=sk-ant-...",
            file=sys.stderr,
        )
        sys.exit(1)


def _check_data_ready() -> None:
    """Check that data has been ingested. Exits with an actionable message if not."""
    import duckdb

    from agentic_rag.config import CHROMA_DIR, DUCKDB_PATH

    if not DUCKDB_PATH.exists():
        _no_data_exit()

    try:
        with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
            row_count = con.execute("SELECT COUNT(*) FROM companies").fetchone()[0]
        if row_count == 0:
            _no_data_exit()
    except Exception:
        # Catches missing table, corrupt DB, or any other DB error.
        _no_data_exit()

    if not CHROMA_DIR.exists() or not any(CHROMA_DIR.iterdir()):
        _no_data_exit()


def _no_data_exit() -> None:
    print(
        "Error: No data found in the database.\n"
        "Ingest SEC filings first by running:\n"
        "    uv run python scripts/ingest.py",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Query runners
# ---------------------------------------------------------------------------


def _run_single_query(question: str) -> int:
    """Run one question, print the answer, and return an exit code."""
    from agentic_rag.agents.orchestrator import AgentError, run_query_sync

    print("\nThinking...\n")
    try:
        answer = run_query_sync(question)
        print(answer)
        return 0
    except AgentError as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.debug("Unexpected error in single-query mode", exc_info=True)
        print(f"\nUnexpected error: {exc}", file=sys.stderr)
        return 1


def _run_interactive() -> None:
    """Run the interactive REPL loop until the user exits."""
    from agentic_rag.agents.orchestrator import AgentError, run_query_sync

    print(
        "Agentic RAG — SEC EDGAR Financial Assistant\n"
        f"Supported companies: {', '.join(SUPPORTED_TICKERS)}\n"
        "Type a question and press Enter. Type 'quit' or press Ctrl+D to exit.\n"
    )

    while True:
        try:
            question = input(REPL_PROMPT).strip()
        except KeyboardInterrupt:
            # Ctrl+C mid-prompt: stay in the loop, don't exit.
            print("\nInterrupted. (Type 'quit' or press Ctrl+D to exit.)")
            continue
        except EOFError:
            # Ctrl+D: clean exit.
            print("\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in EXIT_COMMANDS:
            print("Goodbye!")
            break

        print("\nThinking...\n")
        try:
            answer = run_query_sync(question)
            print(answer)
            print()  # blank line between Q&A pairs for readability
        except AgentError as exc:
            print(f"Error: {exc}\n", file=sys.stderr)
        except Exception as exc:
            logger.debug("Unexpected error in REPL", exc_info=True)
            print(f"Unexpected error: {exc}\n", file=sys.stderr)
            # Continue the REPL loop — one bad query shouldn't kill the session.


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-rag",
        description=(
            "Ask financial questions about SEC EDGAR filings for "
            f"{', '.join(SUPPORTED_TICKERS)}."
        ),
        epilog=(
            "Examples:\n"
            '  uv run agentic-rag "What was Apple\'s revenue in FY2024?"\n'
            "  uv run agentic-rag --interactive"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "question",
        nargs="?",
        metavar="QUESTION",
        help="Financial question to answer. If omitted, starts interactive mode.",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Start interactive REPL mode (default when no question is given).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging (shows agent internals and SDK output).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_get_version()}",
    )
    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    _check_api_key()
    _check_data_ready()

    if args.question:
        sys.exit(_run_single_query(args.question))
    else:
        # --interactive flag is accepted but has no effect beyond the default:
        # any invocation without a positional question starts the REPL.
        _run_interactive()


if __name__ == "__main__":
    main()
