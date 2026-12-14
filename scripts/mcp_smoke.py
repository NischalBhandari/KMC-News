"""Smoke-test the running MCP server the way an AI client would.

    python scripts/mcp_smoke.py                       # http://192.168.0.51:8765/mcp
    python scripts/mcp_smoke.py http://127.0.0.1:8765/mcp

Connects over streamable HTTP, lists the tools, asks a few realistic questions
and prints a compact report (citations, status, warnings, timing). Read-only.
Paste the output back to Claude to have it checked.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

URL = sys.argv[1] if len(sys.argv) > 1 else "http://192.168.0.51:8765/mcp"

CALLS = [
    ("ask_business_rule", {"question": "साइनबोर्ड कति ठूलो राख्न पाइन्छ र कर कति लाग्छ?"}),
    ("search_kmc", {"query": "व्यवसाय दर्ता नवीकरण शुल्क", "scope": "laws", "k": 5}),
    ("search_kmc", {"query": "signboard size limit for shops", "scope": "laws", "k": 3}),
    ("list_rules", {"topic": "signboard"}),
    ("latest_kmc_notices", {"days": 3, "limit": 8}),
    ("get_law", {"title": "स्थानीय स्वायत्त शासन ऐन, २०५५"}),
    ("get_law", {"title": "कामपा आर्थिक ऐन २०७८"}),
]


def g(obj, *names, default=None):
    """Attribute under its mcp 1.x (camelCase) or 2.x (snake_case) name."""
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    return default


def short(s, n=110):
    return " ".join(str(s or "").split())[:n]


def show_hit(h: dict) -> str:
    rr = h.get("rerank") or {}
    line = (f"    - [{h.get('status', h.get('kind'))}] {short(h.get('citation') or h.get('title'), 90)}"
            f"  score={h.get('score')} {h.get('retrieval', '')}"
            + (f" q={rr.get('quality')} cov={rr.get('coverage')}" if rr else ""))
    for w in h.get("warnings") or []:
        line += f"\n        ! {short(w, 140)}"
    return line + f"\n        > {short(h.get('text'))}"


def report(name: str, args: dict, data) -> None:
    if isinstance(data, list):
        if name == "latest_kmc_notices":
            print(f"  {len(data)} notices")
            for n in data:
                print(f"    - {n.get('date_bs')} {short(n.get('title'), 90)} (text {len(n.get('text') or '')} chars)")
        elif name == "list_rules":
            for r in data[:8]:
                print(f"    - {r.get('value')} [{r.get('attribute')}] {short(r.get('citation'), 80)} ({r.get('status')})")
            print(f"  {len(data)} rules")
        else:
            for h in data:
                print(show_hit(h))
    elif isinstance(data, dict):
        if "provisions" in data:
            for h in data["provisions"][:5]:
                print(show_hit(h))
            for r in (data.get("numeric_rules") or data.get("rules") or [])[:6]:
                print(f"    rule: {r.get('value')} [{r.get('attribute')}] {short(r.get('citation'), 80)}")
            print(f"  related notices: {len(data.get('related_notices') or [])}; "
                  f"disclaimer: {'yes' if data.get('disclaimer') else 'MISSING'}")
        elif "status" in data:
            print(f"    #{data.get('id')} {short(data.get('title'), 80)}")
            print(f"    issuer={data.get('issuer')} rank={data.get('level_rank')} status={data.get('status')} "
                  f"({data.get('status_source')}): {short(data.get('status_note'), 120)}")
            for r in data.get("relations") or []:
                print(f"    rel: {short(r['from']['title'], 50)} --{r['relation']}--> {short(r['to']['title'], 50)}"
                      f" [{r['source']}]")
            for r in data.get("unconfirmed_suggestions") or []:
                print(f"    unconfirmed: {short(r['from']['title'], 50)} --{r['relation']}--> {short(r['to']['title'], 50)}")
        else:
            print("   ", short(json.dumps(data, ensure_ascii=False), 400))
    else:
        print("   ", short(data, 400))


async def main() -> None:
    print(f"MCP server: {URL}")
    async with streamable_http_client(URL) as streams:
        read, write = streams[0], streams[1]
        async with ClientSession(read, write) as s:
            init = await s.initialize()
            info = g(init, "server_info", "serverInfo")
            print(f"server: {info.name} {info.version}")
            tools = await s.list_tools()
            print("tools:", ", ".join(t.name for t in tools.tools))
            for name, args in CALLS:
                t0 = time.time()
                res = await s.call_tool(name, args)
                ms = round((time.time() - t0) * 1000)
                sc = g(res, "structured_content", "structuredContent")
                if sc:  # list results come wrapped as {"result": [...]}
                    data = sc["result"] if set(sc) == {"result"} else sc
                else:
                    parts = []
                    for c in res.content:  # a list may also arrive as one text item per element
                        try:
                            parts.append(json.loads(getattr(c, "text", "")))
                        except ValueError:
                            parts.append(getattr(c, "text", ""))
                    data = parts[0] if len(parts) == 1 and name in ("get_law", "ask_business_rule") else parts
                err = g(res, "is_error", "isError", default=False)
                print(f"\n== {name} {json.dumps(args, ensure_ascii=False)}  ({ms} ms){'  ERROR' if err else ''}")
                report(name, args, data)


if __name__ == "__main__":
    asyncio.run(main())
