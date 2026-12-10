from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .db import connect
from .embed import encode


def search(query: str, k: int = 8, since_days: int | None = None) -> list[dict]:
    qv = encode([query])[0]
    sql = """SELECT c.content, c.source_url, c.published_at, n.title_ne, n.office,
                    1 - (c.embedding <=> %s) AS score
             FROM chunks c JOIN notices n ON n.id = c.notice_id"""
    params: list = [qv]
    if since_days:
        sql += " WHERE c.published_at >= %s"
        params.append(datetime.now(timezone.utc) - timedelta(days=since_days))
    sql += " ORDER BY c.embedding <=> %s LIMIT %s"
    params += [qv, k]
    with connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [
        {"title": t, "office": o, "published_at": p.isoformat() if p else None,
         "url": u, "score": round(float(s), 4), "text": c}
        for c, u, p, t, o, s in rows
    ]


def latest(days: int = 1, limit: int = 50) -> list[dict]:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    with connect() as conn:
        rows = conn.execute(
            """SELECT n.title_ne, n.office, n.date_bs, n.published_at, n.url,
                      (SELECT string_agg(a.text, E'\\n\\n') FROM attachments a WHERE a.notice_id = n.id)
               FROM notices n WHERE n.published_at >= %s
               ORDER BY n.published_at DESC LIMIT %s""",
            (since, limit),
        ).fetchall()
    return [
        {"title": t, "office": o, "date_bs": d, "published_at": p.isoformat() if p else None,
         "url": u, "text": (x or "")[:2000]}
        for t, o, d, p, u, x in rows
    ]
