"""Small REST API for phone and chat agents: one KMC business-law question in, one short,
voice-length answer out (the key number, the law's name, warnings, and "confirm at the ward office").

    python -m kmc_rag.ask_api --host 0.0.0.0 --port 8766      (systemd unit: deploy/kmc-ask.service)

    GET /ask?q=how big can a shop signboard be      X-API-Key: <KMC_ASK_API_KEY>, if that is set
    GET /health
    GET /docs                                        try it from a browser on the LAN

Same idea as the MCP server on :8765, for callers that are not MCP clients (TOMDUM's voice agent).
It only READS: it reuses search.py (in-force provisions, precedence warnings) and the legal_rule
table. LAN only: ufw lets in 192.168.0.0/24, and the port is never forwarded on the router.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import time
from functools import lru_cache

from fastapi import FastAPI, Header, HTTPException, Query

from . import search as s

API_KEY = os.environ.get("KMC_ASK_API_KEY", "")  # config.py has already loaded .env
CONFIRM = {"en": "Please confirm this at your ward office before acting on it.",
           "ne": "काम गर्नुअघि आफ्नो वडा कार्यालयमा पक्का गर्नुहोला।"}
NOT_FOUND = {"en": "I could not find a KMC rule about that. Please ask your ward office.",
             "ne": "यसबारे KMC को नियम भेटिनँ। कृपया आफ्नो वडा कार्यालयमा सोध्नुहोला।"}
SPOKEN_CHARS = 220  # one or two sentences when read aloud
MIN_SCORE = float(os.environ.get("KMC_ASK_MIN_SCORE", "0"))  # raise it if weak matches get answered

log = logging.getLogger("kmc_rag.ask_api")
app = FastAPI(title="KMC business-rule answers (read-only)")


def _short(text: str, n: int = SPOKEN_CHARS) -> str:
    """Body of a chunk (without its title header), cut at a sentence end near n characters."""
    body = text.split("\n\n", 1)[1] if "\n\n" in text else text
    body = re.sub(r"\s+", " ", body).strip()
    if len(body) <= n:
        return body
    cut = max(body.rfind(m, 0, n) for m in ("।", ". ", "; "))
    return (body[:cut + 1] if cut > n // 3 else body[:n].rsplit(" ", 1)[0] + " …").strip()


def _rule_for(provision: dict) -> dict | None:
    """The structured number (size, fee, deadline ...) whose verbatim quote is in this provision."""
    text = re.sub(r"\s+", "", provision["text"])
    for r in s.rules(keyword=None, limit=400):
        if r["law_id"] == provision["law_id"] and r["quote"] and re.sub(r"\s+", "", r["quote"]) in text:
            return r
    return None


def _old_law_warning(q: str, current: list[dict]) -> list[str]:
    """If the best match for the question is a repealed/superseded law, say so and name its
    replacement: callers often ask about the old rule by name."""
    old = s.search(q, k=3, scope="laws", include_superseded=True)
    shown = {p["law_id"] for p in current}
    out = []
    for p in old:
        if p["law_id"] in shown or not p.get("warnings"):
            continue
        if any(w.startswith(("SUPERSEDED", "REPEALED")) for w in p["warnings"]):
            newer = ", ".join(x["title"] for x in p.get("replaced_by", []) if x.get("title"))
            out.append(f"{p['title']} is no longer in force" + (f"; it was replaced by {newer}." if newer else "."))
    return out[:1]


@lru_cache(maxsize=256)
def _answer(q: str, lang: str, k: int, _ten_minutes: int = 0) -> dict:
    """Cached per 10 minutes, so a repeated question is instant but status changes still show up."""
    t0 = time.time()
    provisions = [p for p in s.search(q, k=k, scope="laws") if p["score"] >= MIN_SCORE]
    old = _old_law_warning(q, provisions)
    if not provisions:
        return {"found": False, "say": NOT_FOUND[lang], "warnings": old, "sources": [],
                "disclaimer": s.DISCLAIMER, "ms": int((time.time() - t0) * 1000)}
    top = provisions[0]
    rule = _rule_for(top)
    warnings = list(dict.fromkeys(top.get("warnings", []) + old))
    if rule:
        key = f"{rule['value']} {rule['unit'] or ''}".strip()
        fact = f"{key}: \"{_short(rule['quote'], 160)}\""
    else:
        key, fact = None, _short(top["text"])
    law = top["title"]
    say = f"According to {top['citation']}: {fact}" if lang == "en" else f"{top['citation']} अनुसार: {fact}"
    if warnings:
        say += " Note: " + " ".join(warnings)
    say += " " + CONFIRM[lang]
    sources = [{"law": p["title"], "provision": p.get("provision"), "status": p.get("status"),
                "level_rank": p.get("level_rank"), "url": p["url"], "warnings": p.get("warnings", []),
                "excerpt": _short(p["text"], 300)} for p in provisions[:3]]
    return {"found": True, "say": say, "key_number": key, "law": law, "provision": top.get("provision"),
            "status": top.get("status"), "source_url": top["url"], "warnings": warnings,
            "rule_verified": rule["verified"] if rule else None, "retrieval": top.get("retrieval"),
            "sources": sources, "disclaimer": s.DISCLAIMER, "ms": int((time.time() - t0) * 1000)}


def _check_key(x_api_key: str | None) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "missing or wrong X-API-Key")


@app.get("/ask")
def ask(q: str = Query(..., min_length=2, max_length=300, description="the caller's question, Nepali or English"),
        lang: str = Query("en", pattern="^(en|ne)$", description="language of the spoken answer"),
        k: int = Query(5, ge=1, le=10),
        x_api_key: str | None = Header(None)) -> dict:
    """Short answer for one business-rule question. `say` is ready to read aloud (or to paraphrase);
    `source_url` is the law's page for an SMS or chat link. Answers only from in-force KMC/federal text."""
    _check_key(x_api_key)
    try:
        return _answer(q.strip(), lang, k, int(time.time() // 600))
    except Exception as e:  # database down etc.: tell the agent plainly, never a half answer
        log.exception("ask failed")
        raise HTTPException(503, f"knowledge base unavailable: {e.__class__.__name__}") from e


@app.get("/health")
def health() -> dict:
    try:
        with s.connect() as conn:
            laws = conn.execute("SELECT count(*) FROM legal_document WHERE duplicate_of IS NULL").fetchone()[0]
        return {"ok": True, "laws": laws, "key_required": bool(API_KEY)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": e.__class__.__name__}


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(app, host=a.host, port=a.port, workers=1)


if __name__ == "__main__":
    main()
