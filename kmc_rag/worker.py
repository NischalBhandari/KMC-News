"""OCR + embedding worker for a GPU machine (the Nitro) on the LAN.

Split of work:
  server (Ubuntu, 4 GB): Postgres/pgvector, daily `kmc-rag scrape`, search/MCP
  worker (Nitro, GPU):    `kmc-rag worker` -> claims un-extracted attachments in
                          the server's DB, downloads the files from KMC, runs OCR
                          (Surya or Tesseract), writes text back, embeds ready
                          notices and writes chunks back.

Offline-safe: work is claimed row by row (FOR UPDATE SKIP LOCKED) with a
timestamp; a claim older than CLAIM_TTL is considered abandoned, so if the
laptop sleeps or leaves the LAN mid-batch those files are simply picked up
again later. While the server is unreachable the worker backs off and retries;
the server keeps scraping and the queue just grows until the worker returns.
"""
from __future__ import annotations

import logging
import socket
import time

import psycopg

from .config import settings
from .db import connect

log = logging.getLogger(__name__)

CLAIM_TTL = "30 minutes"


def claim(conn, worker_id: str, n: int, redo_below: float | None = None,
          engine: str = "tesseract") -> list[tuple]:
    if redo_below is None:
        cond = "extracted_at IS NULL"
        params: list = []
    else:  # re-OCR weak results (e.g. Tesseract output) with this worker's engine
        cond = "text_method = 'ocr' AND ocr_conf < %s AND ocr_engine IS DISTINCT FROM %s"
        params = [redo_below, engine]
    rows = conn.execute(
        f"""UPDATE attachments SET claimed_by = %s, claimed_at = now()
            WHERE id IN (
                SELECT id FROM attachments
                WHERE {cond}
                  AND (claimed_at IS NULL OR claimed_at < now() - interval '{CLAIM_TTL}')
                ORDER BY id DESC          -- newest notices first
                LIMIT %s
                FOR UPDATE SKIP LOCKED)
            RETURNING id, notice_id, local_path, file_url""",
        [worker_id, *params, n],
    ).fetchall()
    conn.commit()
    return rows


def run_worker(engine: str | None = None, batch: int = 8, poll: int = 300, once: bool = False,
               redo_below: float | None = None, embed: bool = True) -> dict:
    from . import embed as embedder
    from .extract import process_attachment
    from .scraper import PoliteClient

    engine = engine or settings.ocr_engine
    worker_id = f"{socket.gethostname()}:{engine}"
    stats = {"extracted": 0, "embedded": 0}
    http = None
    backoff = 30
    log.info("worker %s -> %s", worker_id, settings.database_url.rsplit("@", 1)[-1])
    while True:
        try:
            with connect() as conn:
                backoff = 30
                rows = claim(conn, worker_id, batch, redo_below, engine)
                if rows:
                    http = http or PoliteClient()
                    for att_id, notice_id, local_path, file_url in rows:
                        process_attachment(conn, att_id, notice_id, local_path, file_url, engine,
                                           redo=redo_below is not None, http=http)
                        stats["extracted"] += 1
            if embed:
                stats["embedded"] += embedder.run()
                from . import laws
                laws.parse_documents()          # cheap: split laws into provisions + rules
                stats["laws_embedded"] = stats.get("laws_embedded", 0) + embedder.run_laws()
            if rows:
                continue  # keep draining the queue
            if once:
                return stats
            log.info("queue empty; sleeping %ss", poll)
            time.sleep(poll)
        except psycopg.OperationalError as e:
            if once:
                log.error("database unreachable (%s); giving up for this run", e)
                return stats
            log.warning("database unreachable (%s); retrying in %ss", str(e).splitlines()[0], backoff)
            time.sleep(backoff)
            backoff = min(backoff * 2, 1800)
        except KeyboardInterrupt:
            log.info("stopped: %s", stats)
            return stats
