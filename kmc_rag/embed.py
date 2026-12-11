"""Embed notices into pgvector. Only notices without chunks are embedded."""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from .chunking import chunk_text
from .config import settings
from .db import connect

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def model():
    from sentence_transformers import SentenceTransformer

    log.info("loading %s (first run downloads ~2 GB)", settings.embed_model)
    return SentenceTransformer(settings.embed_model, device=settings.embed_device or None)


def encode(texts: list[str]) -> np.ndarray:
    return model().encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)


def run(min_conf: float = 0.0) -> int:
    """Embed every notice that has extracted text but no chunks yet.

    The notice title + office + date is prefixed to every chunk so a chunk
    is understandable (and retrievable) on its own.
    """
    n = 0
    with connect() as conn:
        notices = conn.execute(
            """SELECT n.id, n.url, n.title_ne, n.office, n.date_bs, n.published_at
               FROM notices n
               WHERE n.detail_fetched
                 AND NOT EXISTS (SELECT 1 FROM legal_document d WHERE d.notice_id = n.id)
                 AND NOT EXISTS (SELECT 1 FROM chunks c WHERE c.notice_id = n.id)
                 AND NOT EXISTS (SELECT 1 FROM attachments a
                                 WHERE a.notice_id = n.id AND a.extracted_at IS NULL
                                   AND a.local_path IS NOT NULL)
               ORDER BY n.published_at DESC NULLS LAST"""
        ).fetchall()
        for notice_id, url, title, office, date_bs, published_at in notices:
            header = " | ".join(x for x in (title, office, date_bs) if x)
            rows: list[tuple] = []
            atts = conn.execute(
                "SELECT id, text, ocr_conf FROM attachments WHERE notice_id = %s ORDER BY id",
                (notice_id,),
            ).fetchall()
            for att_id, text, conf in atts:
                if not text or (conf is not None and conf < min_conf):
                    continue
                for i, c in enumerate(chunk_text(text)):
                    rows.append((att_id, i, f"{header}\n\n{c}"))
            if not rows:  # no usable text: index the title so it's still findable
                rows.append((None, 0, header))
            vecs = encode([r[2] for r in rows])
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO chunks (notice_id, attachment_id, chunk_index, content,
                                           source_url, published_at, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    [(notice_id, a, i, t, url, published_at, v) for (a, i, t), v in zip(rows, vecs)],
                )
            conn.commit()
            n += 1
            log.info("embedded notice %s (%d chunks)", notice_id, len(rows))
    return n


SECTION_MAX = 1600  # ~400 tokens: keep a section whole below this, else embed its sub-sections


def law_units(rows: list[tuple]) -> list[tuple[int, str, str]]:
    """rows: (id, parent_id, kind, path_ne, heading, text_ne) in reading order.
    Returns (provision_id, label, text) units to embed: whole sections when short,
    otherwise each sub-section with the section heading repeated."""
    children: dict[int, list[tuple]] = {}
    for r in rows:
        if r[1] is not None:
            children.setdefault(r[1], []).append(r)
    units = []
    for pid, parent, kind, path_ne, heading, text in rows:
        if parent is not None or kind == "chapter" or not (text or "").strip():
            continue
        label = " ".join(x for x in (path_ne, heading) if x)
        kids = children.get(pid, [])
        if kind == "section" and len(text) > SECTION_MAX and kids:
            intro = text.split(kids[0][5][:30])[0].strip() if kids[0][5] else ""
            if intro:
                units.append((pid, label, intro))
            for k in kids:
                units.append((k[0], f"{label} › {k[3]}", k[5]))
        else:
            units.append((pid, label, text))
    return units


def run_laws() -> int:
    """Embed parsed laws that have no chunks yet: one chunk per provision
    (split further only if a single provision is very long)."""
    n = 0
    with connect() as conn:
        docs = conn.execute(
            """SELECT d.id, d.url, d.title_ne, d.year_bs, d.issuer, d.doc_type, d.published_at
               FROM legal_document d
               WHERE d.parsed_at IS NOT NULL AND d.duplicate_of IS NULL
                 AND NOT EXISTS (SELECT 1 FROM chunks c WHERE c.legal_doc_id = d.id)
               ORDER BY d.id"""
        ).fetchall()
        for doc_id, url, title, year, issuer, doc_type, published_at in docs:
            rows = conn.execute(
                """SELECT id, parent_id, kind, path_ne, heading, text_ne FROM legal_provision
                   WHERE doc_id = %s ORDER BY ord""", (doc_id,)).fetchall()
            head = f"{title} | {issuer} {doc_type}" + (f" {year}" if year else "")
            items = []
            for prov_id, label, text in law_units(rows):
                for i, piece in enumerate(chunk_text(text, max_chars=SECTION_MAX, overlap=150)):
                    items.append((prov_id, i, f"{head}\n{label}\n\n{piece}"))
            if not items:
                continue
            vecs = encode([t for _, _, t in items])
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO chunks (notice_id, attachment_id, provision_id, legal_doc_id, chunk_index,
                                           content, source_url, published_at, embedding)
                       VALUES (NULL, NULL, %s, %s, %s, %s, %s, %s, %s)""",
                    [(p, doc_id, i, t, url, published_at, v) for (p, i, t), v in zip(items, vecs)],
                )
            conn.commit()
            n += 1
            log.info("embedded law %s (%d chunks)", doc_id, len(items))
    return n
