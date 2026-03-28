# Agentic RAG for SEC EDGAR Filings

A multi-agent RAG (Retrieval-Augmented Generation) system that answers financial questions about public companies using SEC EDGAR filings. Built with Claude Agent SDK, DuckDB, and ChromaDB.

This project is designed as a learning resource for building agentic RAG systems from scratch.

## What does it do?

You ask a natural language question like:

> "How does Apple's gross margin compare to Google's over the last 3 years?"

The system routes your question through specialized AI agents that:

1. Classify the question type (numeric, qualitative, or both)
2. Query structured financial data from DuckDB (revenue, margins, EPS, etc.)
3. Search narrative text from SEC filings (risk factors, management discussion)
4. Synthesize a verified answer with citations

## Architecture

```
User Question
      |
      v
Orchestrator (Opus)
      |
      v
Router (Haiku) -- classifies intent
      |
      +---> SQL Agent (Sonnet) -------> DuckDB (structured metrics)
      |
      +---> Retrieval Agent (Sonnet) -> ChromaDB (narrative text)
      |
      +---> Query Decomposer (Sonnet)   [for complex questions]
      |
      v
Synthesis Agent (Opus) -- merges results, verifies numbers, adds citations
      |
      v
Final Answer (with citations)
```

## Companies covered

AAPL (Apple), AMZN (Amazon), GOOG (Alphabet), NFLX (Netflix), META (Meta)

## Prerequisites

Before you start, make sure you have the following installed:

### Python 3.12+

Check your version:

```bash
python --version
```

If you need to install Python, use [pyenv](https://github.com/pyenv/pyenv):

```bash
# macOS
brew install pyenv
pyenv install 3.12.12
pyenv local 3.12.12

# Linux
curl https://pyenv.run | bash
pyenv install 3.12.12
pyenv local 3.12.12
```

### uv (Python package manager)

[uv](https://docs.astral.sh/uv/) is a fast Python package manager that replaces pip and virtualenv. This project uses uv for dependency management.

```bash
# macOS
brew install uv

# Linux / macOS (alternative)
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Verify it's installed:

```bash
uv --version
```

### API Keys

You'll need at least two API keys:

| Key | Required | What it's for |
|-----|----------|---------------|
| `ANTHROPIC_API_KEY` | Yes | Claude API for the agent orchestration |
| `VOYAGE_API_KEY` | Recommended | Voyage Finance-2 embeddings (24% better on financial text) |
| `OPENAI_API_KEY` | Fallback | OpenAI text-embedding-3-large (used if Voyage key is missing) |

Get your keys:
- Anthropic: https://console.anthropic.com/
- Voyage AI: https://dash.voyageai.com/
- OpenAI: https://platform.openai.com/

## Setup

### 1. Clone the repository

```bash
git clone <repo-url>
cd agentic-rag
```

### 2. Create the virtual environment and install dependencies

```bash
uv sync
```

This creates a `.venv/` directory, installs all dependencies from `pyproject.toml`, and sets up the package in editable mode.

### 3. Set up your environment variables

Create a `.env` file in the project root:

```bash
ANTHROPIC_API_KEY=sk-ant-...
VOYAGE_API_KEY=pa-...
OPENAI_API_KEY=sk-...           # optional fallback for embeddings
EDGAR_IDENTITY="Your Name your@email.com"  # required by SEC (any valid contact)
```

The SEC requires an identity string when accessing EDGAR. Use your name and email -- they don't verify it, but it's how they contact you if your scraper misbehaves.

### 4. Ingest the data

This downloads SEC filings and stores them in DuckDB (structured data) and ChromaDB (narrative text):

```bash
# Structured financial data only (faster, ~5 minutes)
uv run python scripts/ingest.py

# Structured + narrative text (full pipeline, ~15-20 minutes)
uv run python scripts/ingest.py --narrative
```

### 5. Run the tests

```bash
uv run pytest -v
```

## Project structure

```
agentic-rag/
|-- pyproject.toml                 # Dependencies and build config
|-- main.py                        # CLI entry point
|-- scripts/
|   +-- ingest.py                  # Data ingestion script
|
|-- agentic_rag/                   # Main package
|   |-- config.py                  # Settings, API keys, defaults
|   |
|   |-- ingestion/                 # Step 1-3: Data pipeline
|   |   |-- edgar_client.py        # SEC EDGAR API wrapper
|   |   |-- chunker.py             # Section-aware text chunking
|   |   +-- embedder.py            # Embedding pipeline (Voyage/OpenAI)
|   |
|   |-- storage/                   # Step 1-3: Data stores
|   |   |-- schema.sql             # DuckDB table definitions
|   |   |-- duckdb_store.py        # DuckDB wrapper
|   |   +-- vector_store.py        # ChromaDB wrapper
|   |
|   +-- agents/                    # Step 4-5: Agent system
|       |-- tools.py               # MCP tool definitions
|       |-- server.py              # MCP server entry point
|       |-- prompts.py             # System prompts for each agent
|       +-- orchestrator.py        # Multi-agent pipeline
|
|-- data/                          # Generated data (gitignored)
|   |-- duckdb/financials.duckdb
|   +-- chroma/
|
|-- tests/
|   |-- test_duckdb_store.py
|   |-- test_tools.py
|   +-- test_agents.py
|
+-- docs/                          # You are here
```

## Implementation guide

This project was built step by step. Each step has its own documentation:

| Step | Doc | What you'll learn |
|------|-----|-------------------|
| 1 | [DuckDB Schema & Storage](step-1-duckdb-schema-storage.md) | Designing a schema for financial data, building a DuckDB storage layer |
| 2 | [EDGAR Ingestion](step-2-edgar-ingestion.md) | Fetching SEC filings, parsing XBRL, mapping financial concepts |
| 3 | [Chunking & ChromaDB](step-3-chunking-chromadb.md) | Section-aware chunking, embeddings, vector storage |
| 4 | [MCP Tools](step-4-mcp-tools.md) | Exposing data stores as MCP tools, SQL safety, tool design |
| 5 | [Agent Orchestrator](step-5-agent-orchestrator.md) | Multi-agent pipelines, routing, synthesis, verification |

## Tech stack

| Component | Choice | Why |
|-----------|--------|-----|
| Structured data | DuckDB | Column-oriented OLAP, 20-50x faster than SQLite for aggregations |
| Vector store | ChromaDB | Embedded, Python-native, metadata filtering |
| Embeddings | Voyage Finance-2 | Finance-specific, 24% better retrieval on financial text |
| Agent framework | Claude Agent SDK | Native subagent support, MCP tool integration |
| SEC data | edgartools | Free, no API key, parses XBRL natively |
| Package manager | uv | Fast, modern Python dependency management |
