"""Scrape KMC's law library (/np/contents/law/<category>).

Every item is an ordinary KMC notice page (/np/notices/<slug>) with a PDF
attachment, so items go into `notices` + `attachments` like any notice (the
worker extracts them) and get a `legal_document` row with type, issuer and
hierarchy rank. ~270 documents in 10 categories; small enough to re-walk
fully each run.
"""
from __future__ import annotations

import logging

from .config import settings
from .db import connect
from .laws import categories as law_categories, classify
from .parse import parse_last_page, parse_listing
from .scraper import PoliteClient, download_pending, fetch_details, upsert_stubs

log = logging.getLogger(__name__)


def scrape_laws(categories: list[str] | None = None, download_files: bool = True) -> dict:
    http = PoliteClient()
    stats = {"pages": 0, "items": 0, "new_docs": 0, "details": 0, "files": 0}
    with connect() as conn:
        for cat in categories or law_categories():
            page, last = 1, None
            while True:
                r = http.get(f"{settings.base_url}/np/contents/law/{cat}?page={page}")
                stubs = parse_listing(r.text)
                # the header ticker repeats the latest notices without <h3>; parse_listing skips it
                last = last or parse_last_page(r.text) or 1
                stats["pages"] += 1
                upsert_stubs(conn, stubs)
                for s in stubs:
                    stats["items"] += 1
                    nid = conn.execute("SELECT id FROM notices WHERE url = %s", (s.url,)).fetchone()[0]
                    c = classify(s.title_ne, cat)
                    row = conn.execute(
                        """INSERT INTO legal_document (notice_id, category, url, title_ne, base_title, doc_type,
                                                       is_amendment, issuer, level_rank, year_bs, date_bs)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                           ON CONFLICT (url) DO NOTHING RETURNING id""",
                        (nid, cat, s.url, s.title_ne, c["base_title"], c["doc_type"], c["is_amendment"],
                         c["issuer"], c["level_rank"], c["year_bs"], s.date_bs),
                    ).fetchone()
                    stats["new_docs"] += bool(row)
                conn.commit()
                log.info("law/%s page %d/%d: %d items", cat, page, last, len(stubs))
                if not stubs or page >= last:
                    break
                page += 1
        stats["details"] = fetch_details(conn, http)
        conn.execute("""UPDATE legal_document d SET published_at = n.published_at
                        FROM notices n WHERE n.id = d.notice_id AND d.published_at IS NULL""")
        conn.commit()
        if download_files:
            stats["files"] = download_pending(conn, http)
    return stats
