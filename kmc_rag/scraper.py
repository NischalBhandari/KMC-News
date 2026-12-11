"""Polite, incremental scraper for https://kathmandu.gov.np/np/notices.

robots.txt (checked 2026-12) allows the HTML pages and /api/v1/files/ but
disallows /api/, */search, */dashboard and */auth. We only fetch the public
notice list, notice pages and their attached files.
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from .config import settings
from .db import connect
from .parse import parse_detail, parse_last_page, parse_listing

log = logging.getLogger(__name__)


class PoliteClient:
    def __init__(self) -> None:
        self.client = httpx.Client(
            headers={"User-Agent": settings.user_agent, "Accept-Language": "ne,en;q=0.8"},
            timeout=httpx.Timeout(30.0),
            follow_redirects=True,
        )
        self.robots = RobotFileParser()
        self.robots.set_url(f"{settings.base_url}/robots.txt")
        try:
            self.robots.parse(self.client.get(self.robots.url).text.splitlines())
        except httpx.HTTPError:
            log.warning("could not read robots.txt; continuing with conservative defaults")
        self._last = 0.0

    def get(self, url: str, retries: int = 3) -> httpx.Response:
        if urlparse(url).netloc == urlparse(settings.base_url).netloc and not self.robots.can_fetch(
            settings.user_agent, url
        ):
            raise PermissionError(f"robots.txt disallows {url}")
        for attempt in range(retries):
            wait = settings.request_delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.client.get(url)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
                r.raise_for_status()
                return r
            except httpx.HTTPError as e:
                backoff = settings.request_delay * (2 ** (attempt + 1))
                log.warning("GET %s failed (%s); retrying in %.0fs", url, e, backoff)
                time.sleep(backoff)
        raise RuntimeError(f"giving up on {url}")


def upsert_stubs(conn, stubs) -> int:
    new = 0
    for s in stubs:
        row = conn.execute(
            """INSERT INTO notices (slug, url, title_ne, date_bs, office, office_url)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (url) DO NOTHING RETURNING id""",
            (s.slug, s.url, s.title_ne, s.date_bs, s.office, s.office_url),
        ).fetchone()
        if row:
            new += 1
    conn.commit()
    return new


def fetch_details(conn, http: PoliteClient) -> int:
    n = 0
    pending = conn.execute("SELECT id, url FROM notices WHERE NOT detail_fetched ORDER BY id").fetchall()
    for notice_id, url in pending:
        try:
            d = parse_detail(http.get(url).text)
        except Exception as e:  # keep going; it will be retried next run
            log.error("detail %s: %s", url, e)
            continue
        conn.execute(
            """UPDATE notices SET published_at = %s,
                   title_ne = COALESCE(title_ne, %s), detail_fetched = true
               WHERE id = %s""",
            (d.published_at, d.title_ne, notice_id),
        )
        for f in d.files:
            conn.execute(
                "INSERT INTO attachments (notice_id, file_url) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (notice_id, f),
            )
        conn.commit()
        n += 1
    return n


def download_pending(conn, http: PoliteClient) -> int:
    """Download files on this machine. The Nitro worker downloads on demand
    instead, so the server can skip this with download=False."""
    n = 0
    files = conn.execute(
        "SELECT id, file_url FROM attachments WHERE local_path IS NULL ORDER BY id"
    ).fetchall()
    for att_id, file_url in files:
        try:
            path, mime = download(http, file_url)
        except Exception as e:
            log.error("file %s: %s", file_url, e)
            continue
        conn.execute(
            "UPDATE attachments SET local_path = %s, mime = %s WHERE id = %s",
            (str(path), mime, att_id),
        )
        conn.commit()
        n += 1
    return n


def scrape(max_pages: int | None = None, full: bool = False, download_files: bool = True) -> dict:
    """Walk listing pages newest-first.

    Incremental: keeps paging until it reaches a page where every notice is
    already known, so the first run backfills everything (~178 pages, ~3,500
    notices) and daily runs fetch only page 1-2. full=True ignores the early
    stop to fill gaps; max_pages caps a trial run.
    """
    http = PoliteClient()
    stats = {"pages": 0, "new": 0, "details": 0, "files": 0}
    with connect() as conn:
        page = 1
        last_page = None
        while True:
            r = http.get(f"{settings.base_url}/np/notices?page={page}")
            stubs = parse_listing(r.text)
            if last_page is None:
                last_page = parse_last_page(r.text)
            stats["pages"] += 1
            new_here = upsert_stubs(conn, stubs)
            stats["new"] += new_here
            log.info("page %s/%s: %d notices, %d new", page, last_page, len(stubs), new_here)
            if not stubs or (max_pages and page >= max_pages) or (last_page and page >= last_page):
                break
            if not full and new_here == 0:
                break
            page += 1
        stats["details"] = fetch_details(conn, http)
        if download_files:
            stats["files"] = download_pending(conn, http)
    return stats


def download(http: PoliteClient, url: str) -> tuple[Path, str]:
    r = http.get(url)
    ext = Path(urlparse(url).path).suffix.lower() or ".bin"
    name = hashlib.sha1(url.encode()).hexdigest()[:16] + ext
    out = settings.data_dir / "files" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(r.content)
    return out, r.headers.get("content-type", "").split(";")[0]
