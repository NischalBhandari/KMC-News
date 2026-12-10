"""MCP server exposing KMC notices to Claude Desktop / any MCP client.

Run: python -m kmc_rag.mcp_server   (stdio transport)
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from . import search as s

mcp = MCPServer("kmc-notices")


@mcp.tool()
def latest_kmc_notices(days: int = 1, limit: int = 30) -> list[dict]:
    """List Kathmandu Metropolitan City notices published in the last `days` days,
    newest first, with title, office (department/ward), date, source URL and OCR text.
    Use days=1 for "what's happening at KMC today"."""
    return s.latest(days=days, limit=limit)


@mcp.tool()
def search_kmc_notices(query: str, k: int = 8, since_days: int | None = None) -> list[dict]:
    """Semantic search over KMC notices (Nepali or English query). Returns the best
    matching passages with source URL and publish date; cite the URL in answers.
    Set since_days to restrict to recent notices."""
    return s.search(query, k=k, since_days=since_days)


if __name__ == "__main__":
    mcp.run()
