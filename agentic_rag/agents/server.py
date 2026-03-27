"""MCP server entry point for the agentic-RAG tools.

Run via installed script (preferred):
    uv run agentic-rag-mcp

Or directly:
    uv run python -m agentic_rag.agents.server

The server speaks stdio MCP protocol. In Step 5, the anthropic SDK agent
spawns this process as a subprocess and communicates over its stdin/stdout.

Four tools exposed:
    - query_financials
    - search_filings
    - get_company_info
    - list_available_metrics
"""

from agentic_rag.agents.tools import mcp


def main() -> None:
    """Start the MCP server over stdio transport."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
