# Step 7: CLI Interface in main.py

**Status: APPROVED** (2 planning iterations)

---

## Overview

Implement a user-facing CLI in `main.py` that wraps `run_query_sync()` from the orchestrator. Two modes: single-question (positional arg) and interactive REPL (default when no arg given). Uses only stdlib (`argparse`, `importlib.metadata`, `logging`, `sys`, `pathlib`). No new dependencies.

---

## Architecture Decisions

### 1. Entry point design

Add `agentic-rag = "main:main"` to `[project.scripts]` in `pyproject.toml`. `main.py` lives at the project root (not inside `agentic_rag/`), so it must be explicitly included in the hatchling wheel build via:

```toml
[tool.hatch.build.targets.wheel]
packages = ["agentic_rag"]
include = ["main.py"]
```

In development, `uv run agentic-rag` works via the source tree without the wheel. The `include` makes it work when installed too.

### 2. Argument parsing — no subcommands

Single `argparse.ArgumentParser` with:
- `question` — optional positional argument (`nargs="?"`)
- `--interactive` / `-i` — flag for discoverability (default behavior when no question given)
- `--verbose` / `-v` — sets root log level to DEBUG
- `--version` — shows version via `importlib.metadata.version("agentic-rag")`

Mode logic: if `question` is provided → single-question mode. If no `question` → interactive REPL (regardless of `--interactive` flag).

### 3. Data readiness check

Run before any query:
1. DuckDB file exists AND `companies` table has >= 1 row (any DB error → "no data" message)
2. ChromaDB dir exists and is non-empty (`any(CHROMA_DIR.iterdir())`)

On failure: print actionable message with `uv run python scripts/ingest.py` command, exit 1.

### 4. "Thinking..." indicator

Print `"\nThinking...\n"` before calling `run_query_sync()`. No spinner (threading/curses complexity not appropriate for a learning project).

### 5. REPL loop design

- Prompt: `"> "`
- Exit commands: `"quit"`, `"exit"`, `"q"` (case-insensitive, stripped)
- Empty input: skip silently, re-prompt
- Ctrl+C: print "Interrupted." and re-prompt (don't exit)
- Ctrl+D: print "Goodbye!" and exit cleanly

### 6. Logging

`logging.basicConfig(level=WARNING)` at module load time. `--verbose` calls `logging.getLogger().setLevel(DEBUG)` in `main()`. Suppresses SDK INFO noise by default.

### 7. Deferred imports

Heavy imports (`orchestrator`, `duckdb`) are inside the functions that use them. Only `agentic_rag.config` (env reads + `load_dotenv`) is imported at module level. Makes `--version` and `--help` instant.

### 8. TICKERS source of truth

`SUPPORTED_TICKERS` in `main.py` is imported from `agentic_rag.config.TICKERS` — not redeclared — to avoid silent divergence.

### 9. No --ticker filter flag

The orchestrator already handles company scoping via the SQL agent's metadata filtering. Adding a `--ticker` flag would require threading it through `run_query_sync()`. Out of scope.

---

## Error Handling

| Error | Action |
|---|---|
| `ANTHROPIC_API_KEY` missing | Print actionable message, exit 1 |
| No data ingested | Print actionable message with ingest command, exit 1 |
| `AgentError` | Print error, exit 1 (single mode) or continue REPL |
| Generic `Exception` | Print "Unexpected error: ...", exit 1 or continue REPL |
| `KeyboardInterrupt` in REPL | Re-prompt (don't exit) |
| `EOFError` in REPL | Exit cleanly |

---

## File Changes

### `pyproject.toml`

```toml
[tool.hatch.build.targets.wheel]
packages = ["agentic_rag"]
# main.py lives at the project root (not inside the package) but is included
# here so the `agentic-rag` script entry point works when installed via pip.
# In development, `uv run agentic-rag` works without this via the source tree.
include = ["main.py"]

[project.scripts]
agentic-rag-mcp = "agentic_rag.agents.server:main"
agentic-rag = "main:main"
```

After editing, run `uv sync` to register the new script.

### `main.py` — full rewrite

```python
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
```

### `agentic_rag/config.py` — no changes needed

All required values already exist: `ANTHROPIC_API_KEY`, `TICKERS`, `DUCKDB_PATH`, `CHROMA_DIR`.

---

## Risks and Trade-offs

| Risk | Trade-off / Mitigation |
|---|---|
| `main.py` at project root is non-standard packaging | Explicit `include = ["main.py"]` in hatchling config + comments explain the constraint |
| DuckDB `companies` table may not exist | `try/except Exception` around entire DB check catches all DB errors cleanly |
| ChromaDB dir exists but partially ingested | `any(CHROMA_DIR.iterdir())` is a weak proxy; agent surfaces retrieval gaps naturally |
| `run_query_sync()` blocks 10-30s | "Thinking..." message gives feedback; threaded spinner adds complexity inappropriate for a learning project |
| Logging configured at module import time | Correct order; `--verbose` override in `main()` works because `setLevel` on root logger overrides `basicConfig` handler level |

---

## Post-Implementation Steps

1. Run `uv sync` to register the new `agentic-rag` script entry point
2. Test: `uv run agentic-rag --version`
3. Test: `uv run agentic-rag --help`
4. Test with data ingested: `uv run agentic-rag "What was Apple's revenue in FY2024?"`
5. Test REPL: `uv run agentic-rag`
6. Test error path: temporarily unset `ANTHROPIC_API_KEY` and verify error message

---

## Iteration History

- **Cycle 1 (Architect):** Complete plan covering argparse, REPL, data checks, error handling, deferred imports, logging.
- **Cycle 1 (Review):** REJECTED. Issues: `TICKERS` redeclared in main.py (divergence risk); hatchling wheel excludes `main.py` so installed entry point would fail.
- **Cycle 2 (Architect):** Fixed both issues: import `TICKERS` from config; add `include = ["main.py"]` to hatchling config with explanatory comment.
- **Cycle 2 (Review):** APPROVED.
