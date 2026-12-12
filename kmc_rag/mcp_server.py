"""MCP server for KMC notices and the Kathmandu business-law knowledge base.

Local (Claude Desktop, stdio):   python -m kmc_rag.mcp_server
Always-on on the home server:    python -m kmc_rag.mcp_server --http --host 0.0.0.0 --port 8765
                                 (systemd unit: deploy/kmc-mcp.service)
"""
from __future__ import annotations

import argparse
import logging

from mcp.server.mcpserver import MCPServer

from . import search as s

# Every tool here is read-only. Status, relations and overrides change only through the
# `kmc-rag law ...` CLI on the server (config/precedence.yaml + manual decisions).

INSTRUCTIONS = """Kathmandu Metropolitan City (KMC) notices and business law.
Rules for answering:
- Cite every factual claim: law title + provision (e.g. "दफा ५(२)") + URL from the tool result.
- Quote numbers (sizes, fees, distances, deadlines) exactly as in the quoted text; never compute or round them.
- Show the law's status. If status is amended/unknown or the text came from OCR, say so.
- Any result warning (from config/precedence.yaml) must be passed on to the user.
- `unconfirmed_suggestions` from get_law are unreviewed guesses: you may say "possibly amended by X",
  never state them as fact.
- Never present a superseded/repealed law as current. If a result carries a REPEALED/SUPERSEDED
  warning, say so and point to the newer law (replaced_by) instead of quoting the old rule.
- If no retrieved provision supports an answer, say you could not find a rule and suggest the ward office.
- Federal and KMC rules can differ: show both with their level; do not resolve conflicts yourself.
- Data covers KMC only; other municipalities have their own local rules.
- End with: general information, not legal advice."""

mcp = MCPServer("kmc-knowledge", instructions=INSTRUCTIONS)


@mcp.tool()
def latest_kmc_notices(days: int = 1, limit: int = 30) -> list[dict]:
    """KMC notices published in the last `days` days, newest first, with office,
    date, source URL and OCR text. days=1 answers "what's happening at KMC today"."""
    return s.latest(days=days, limit=limit)


@mcp.tool()
def search_kmc(query: str, k: int = 8, scope: str = "all", since_days: int | None = None,
               include_superseded: bool = False) -> list[dict]:
    """Hybrid keyword + semantic search (Nepali or English) over KMC notices and
    law provisions. scope: all | notices | laws. Superseded/repealed law text is
    excluded unless include_superseded=True (use that for "what changed" questions)."""
    return s.search(query, k=k, scope=scope, since_days=since_days, include_superseded=include_superseded)


@mcp.tool()
def ask_business_rule(question: str, k: int = 8) -> dict:
    """For questions like "how big can my shop signboard be?" or "when must business
    tax be renewed?". Returns the in-force law provisions that best match (with
    citation, status, hierarchy level and warnings), related KMC notices, and any
    structured numeric rules found in those provisions. Answer only from these."""
    provisions = s.search(question, k=k, scope="laws")
    notices = s.search(question, k=3, scope="notices")
    law_ids = {p["law_id"] for p in provisions}
    facts = [r for r in s.rules(limit=200) if r["law_id"] in law_ids][:20] if law_ids else []
    return {"provisions": provisions, "related_notices": notices, "numeric_rules": facts,
            "disclaimer": s.DISCLAIMER}


@mcp.tool()
def list_rules(topic: str | None = None, attribute: str | None = None, keyword: str | None = None,
               limit: int = 30) -> list[dict]:
    """Structured numeric facts extracted from laws, each with the verbatim quote and citation.
    topic (subject): signboard, advertising, footpath, building, food, pharmacy, rent, business.
    attribute (what the number measures): height, area, distance, fine, renewal, fee, tax,
    deadline, licence, registration. Unverified rules were found automatically: check
    the quote before relying on them."""
    return s.rules(topic=topic, attribute=attribute, keyword=keyword, limit=limit)


@mcp.tool()
def get_law(law_id: int | None = None, title: str | None = None) -> dict | None:
    """One law's metadata: type, issuer, hierarchy level, in-force status (and how it
    was decided), amendment/replacement links, and its table of contents."""
    return s.law(law_id=law_id, title=title)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.http:
        mcp.run("streamable-http", host=a.host, port=a.port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
