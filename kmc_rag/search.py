"""Retrieval: hybrid (keyword + vector) search over notices and law provisions,
plus fact lookups straight from the relational law tables."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from .db import connect
from .query_embed import encode_query
from .precedence_config import load as load_rules
from .rerank import rerank

RRF_K = 60
CANDIDATES = 50
TOKEN_SPLIT = re.compile(r"[\s,.;:!?।|()\[\]{}\"'“”‘’/\\\-–—]+")
STOP = {"के", "को", "का", "की", "मा", "र", "छ", "हो", "कति", "कसरी", "the", "a", "of", "in", "for", "is", "what", "how"}
DISCLAIMER = ("General information from published KMC/federal texts, not legal advice. "
              "Check with the ward office, KMC or a lawyer before acting.")


def tokens(q: str) -> list[str]:
    return [t for t in TOKEN_SPLIT.split(q.lower()) if t and t not in STOP][:20]


def _filters(scope: str, since_days: int | None, include_superseded: bool) -> tuple[str, list]:
    where, params = ["(d.id IS NULL OR d.duplicate_of IS NULL)"], []
    if scope == "notices":
        where.append("c.provision_id IS NULL")
    elif scope == "laws":
        where.append("c.provision_id IS NOT NULL")
    if since_days:
        where.append("c.published_at >= %s")
        params.append(datetime.now(timezone.utc) - timedelta(days=since_days))
    if not include_superseded:  # statuses with `searchable: false` in config/precedence.yaml
        where.append("""(c.provision_id IS NULL OR (p.effective_to IS NULL
                         AND NOT (d.status = ANY(%s))))""")
        params.append(load_rules().hidden_statuses())
    return " AND ".join(where), params


def search(query: str, k: int = 8, since_days: int | None = None, scope: str = "all",
           include_superseded: bool = False) -> list[dict]:
    """Reciprocal-rank fusion of a vector ranking and a keyword ranking.

    Keyword side: Postgres full-text ('simple' config keeps Devanagari words
    whole) OR-ed over the query words, with a strong bonus for the exact
    phrase, so exact matches no longer sink below loosely similar text.
    If no query vector is available (model not loaded) it is keyword-only.
    """
    where, params = _filters(scope, since_days, include_superseded)
    base = """FROM chunks c
              LEFT JOIN legal_provision p ON p.id = c.provision_id
              LEFT JOIN legal_document d ON d.id = c.legal_doc_id"""
    ranks: dict[int, float] = {}
    qv = encode_query(query)
    with connect() as conn:
        if qv is not None:
            conn.execute("SET LOCAL hnsw.ef_search = 100")
            vec = conn.execute(f"SELECT c.id {base} WHERE {where} ORDER BY c.embedding <=> %s LIMIT %s",
                               [*params, qv, CANDIDATES]).fetchall()
            for r, (cid,) in enumerate(vec):
                ranks[cid] = ranks.get(cid, 0) + 1 / (RRF_K + r + 1)
        toks = tokens(query)
        phrase = query.strip()
        if toks or phrase:
            lex = conn.execute(
                f"""WITH q AS (SELECT to_tsquery('simple', coalesce(
                        (SELECT string_agg(quote_literal(t), ' | ') FROM unnest(%s::text[]) t), '')) AS tsq)
                    SELECT c.id,
                           (CASE WHEN position(lower(%s) in lower(c.content)) > 0 THEN 10 ELSE 0 END)
                           + ts_rank_cd(c.content_tsv, q.tsq) * 10 AS score
                    {base}, q
                    WHERE {where} AND (c.content_tsv @@ q.tsq OR c.content ILIKE %s)
                    ORDER BY score DESC LIMIT %s""",
                [toks, phrase, *params, f"%{phrase}%", CANDIDATES]).fetchall()
            for r, (cid, _) in enumerate(lex):
                ranks[cid] = ranks.get(cid, 0) + 1 / (RRF_K + r + 1)
        if not ranks:
            return []
        rows = conn.execute(
            """SELECT c.id, c.content, c.source_url, c.published_at, c.provision_id,
                      n.title_ne, n.office,
                      d.id, d.title_ne, d.doc_type, d.issuer, d.level_rank, d.year_bs, d.status, d.status_note,
                      d.status_checked_at, p.path_ne, p.heading, p.extract_method, p.effective_to, d.status_by
               FROM chunks c
               LEFT JOIN notices n ON n.id = c.notice_id
               LEFT JOIN legal_provision p ON p.id = c.provision_id
               LEFT JOIN legal_document d ON d.id = c.legal_doc_id
               WHERE c.id = ANY(%s)""", (list(ranks),)).fetchall()
        by_id = {r[0]: r for r in rows}
        cfg = load_rules()
        hidden = set(cfg.hidden_statuses())
        repealers = _repealers(conn, {r[7] for r in rows if r[13] in hidden})
    cands, best = [], {}
    for cid, r in by_id.items():
        key = _dedupe_key(r[1])  # one candidate per distinct text, before the (costly) reranker
        if key in best and ranks[best[key]] >= ranks[cid]:
            continue
        best[key] = cid
    for cid in best.values():
        r = by_id[cid]
        fused = ranks[cid] * (cfg.hidden_factor if r[13] in hidden else 1.0)
        cands.append({"id": cid, "fused": fused, "content": r[1], "extract_method": r[18]})
    cands = rerank(query, tokens(query), cands)
    out, seen = [], set()
    for c in cands:
        if len(out) >= k:
            break
        cid, score, r = c["id"], c["score"], by_id[c["id"]]
        key = _dedupe_key(r[1])
        if key in seen:
            continue  # same text from a re-published copy or a repeated section
        seen.add(key)
        item = {"score": round(score, 4), "url": r[2], "published_at": r[3].isoformat() if r[3] else None,
                "text": r[1], "retrieval": "hybrid" if qv is not None else "keyword-only"}
        if c.get("rerank"):
            item["rerank"] = c["rerank"]
        if r[4] is None:
            item.update(kind="notice", title=r[5], office=r[6])
        else:
            warn = []
            w = cfg.warning(r[13], r[14], r[20]) if r[13] else None
            if w:
                warn.append(w)
            if r[18] and "ocr" in r[18]:
                warn.append("text comes from OCR of a scan; check the original")
            item.update(kind="law", law_id=r[7], title=r[8], doc_type=r[9], issuer=r[10], level_rank=r[11],
                        year_bs=r[12], status=r[13], status_checked_at=r[15].isoformat() if r[15] else None,
                        provision=" ".join(x for x in (r[16], r[17]) if x), warnings=warn,
                        citation=f"{r[8]}, {r[16] or ''}".strip(", "))
            if r[7] in repealers:
                item["replaced_by"] = repealers[r[7]]
        out.append(item)
    return out


def _dedupe_key(content: str) -> str:
    """Chunk body without the title header, whitespace-insensitive."""
    body = content.split("\n\n", 1)[1] if "\n\n" in content else content
    return re.sub(r"\s+", "", body)


def _repealers(conn, doc_ids: set) -> dict[int, list[dict]]:
    if not doc_ids:
        return {}
    rows = conn.execute(
        """SELECT r.to_doc, r.relation, a.id, a.title_ne FROM legal_relation r
           JOIN legal_document a ON a.id = r.from_doc
           WHERE r.to_doc = ANY(%s) AND r.review_state IN ('manual', 'auto', 'approved')
             AND r.relation NOT IN ('duplicate_of', 'implements')""", (list(doc_ids),)).fetchall()
    out: dict[int, list[dict]] = {}
    for to_doc, rel, aid, title in rows:
        out.setdefault(to_doc, []).append({"relation": rel, "law_id": aid, "title": title})
    return out


def latest(days: int = 1, limit: int = 50) -> list[dict]:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    with connect() as conn:
        rows = conn.execute(
            """SELECT n.title_ne, n.office, n.date_bs, n.published_at, n.url,
                      (SELECT string_agg(a.text, E'\\n\\n') FROM attachments a WHERE a.notice_id = n.id)
               FROM notices n WHERE n.published_at >= %s
                 AND NOT EXISTS (SELECT 1 FROM legal_document d WHERE d.notice_id = n.id)
               ORDER BY n.published_at DESC LIMIT %s""",
            (since, limit),
        ).fetchall()
    return [
        {"title": t, "office": o, "date_bs": d, "published_at": p.isoformat() if p else None,
         "url": u, "text": (x or "")[:2000]}
        for t, o, d, p, u, x in rows
    ]


def rules(topic: str | None = None, keyword: str | None = None, limit: int = 30,
          include_superseded: bool = False, attribute: str | None = None) -> list[dict]:
    """Structured facts (sizes, fees, deadlines ...) with verbatim quotes and citations."""
    where, params = ["d.duplicate_of IS NULL"], []
    if topic:
        where.append("(r.topic = %s OR r.attribute = %s)")
        params += [topic, topic]
    if attribute:
        where.append("r.attribute = %s")
        params.append(attribute)
    if keyword:
        where.append("(r.quote ILIKE %s OR d.title_ne ILIKE %s)")
        params += [f"%{keyword}%", f"%{keyword}%"]
    if not include_superseded:
        where.append("p.effective_to IS NULL AND NOT (d.status = ANY(%s))")
        params.append(load_rules().hidden_statuses())
    with connect() as conn:
        rows = conn.execute(
            f"""SELECT r.topic, r.attribute, r.value_text, r.unit, r.quote, r.verified, r.source,
                       d.id, d.title_ne, d.status, d.level_rank, d.url, p.path_ne, p.heading
                FROM legal_rule r JOIN legal_provision p ON p.id = r.provision_id
                JOIN legal_document d ON d.id = r.doc_id
                WHERE {' AND '.join(where)}
                ORDER BY r.verified DESC, d.level_rank, d.year_bs DESC NULLS LAST LIMIT %s""",
            [*params, limit]).fetchall()
    return [{"topic": t, "attribute": at, "value": v, "unit": u, "quote": q, "verified": ver, "source": src,
             "law_id": did, "law": title, "status": st, "level_rank": rank, "url": url,
             "citation": f"{title}, {path or ''} {head or ''}".strip(", ")}
            for t, at, v, u, q, ver, src, did, title, st, rank, url, path, head in rows]


def law(law_id: int | None = None, title: str | None = None) -> dict | None:
    with connect() as conn:
        if law_id is None and title:
            hit = conn.execute("SELECT id FROM legal_document WHERE duplicate_of IS NULL "
                               "ORDER BY similarity(title_ne, %s) DESC LIMIT 1",
                               (title,)).fetchone()
            law_id = hit[0] if hit else None
        if law_id is None:
            return None
        d = conn.execute(
            """SELECT id, title_ne, doc_type, issuer, level_rank, year_bs, status, status_note, status_source,
                      status_checked_at, url, published_at FROM legal_document WHERE id = %s""", (law_id,)).fetchone()
        if not d:
            return None
        rels = conn.execute(
            """SELECT r.relation, r.source, r.note, a.id, coalesce(a.title_ne, r.from_title), b.id, b.title_ne,
                      r.review_state
               FROM legal_relation r LEFT JOIN legal_document a ON a.id = r.from_doc
               LEFT JOIN legal_document b ON b.id = r.to_doc
               WHERE (r.from_doc = %s OR r.to_doc = %s) AND r.review_state <> 'rejected'""",
            (law_id, law_id)).fetchall()
        provs = conn.execute(
            """SELECT path_ne, heading, kind FROM legal_provision WHERE doc_id = %s AND parent_id IS NULL
               ORDER BY ord""", (law_id,)).fetchall()
    keys = ["id", "title", "doc_type", "issuer", "level_rank", "year_bs", "status", "status_note",
            "status_source", "status_checked_at", "url", "published_at"]
    out = {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in zip(keys, d)}
    rel = lambda r, s, n, a, at, b, bt: {"relation": r, "source": s, "note": n, "from": {"id": a, "title": at},
                                         "to": {"id": b, "title": bt}}
    out["relations"] = [rel(*x[:7]) for x in rels if x[7] != "pending"]
    # unreviewed suggestions: shown so an answer can say "possibly amended", never treated as fact
    out["unconfirmed_suggestions"] = [rel(*x[:7]) for x in rels if x[7] == "pending"]
    out["contents"] = [" ".join(x for x in (p, h) if x) for p, h, k in provs]
    return out
