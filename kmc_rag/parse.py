"""HTML parsing for kathmandu.gov.np (Next.js, server-rendered)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.parse import unquote, urljoin

from selectolax.lexbor import LexborHTMLParser as HTMLParser

BASE = "https://kathmandu.gov.np"
NPT = timezone(timedelta(hours=5, minutes=45))  # Nepal time; the site emits naive timestamps
FILE_RE = re.compile(
    r"https://files\.kathmandu\.gov\.np/uploads/(?:medias|law)/[^\"'\s\\<>)]+?\.(?:pdf|jpe?g|png|webp|docx?)",
    re.IGNORECASE,
)


ATTR_FILE_RE = re.compile(
    r"(?:href|src)=\"(https://files\.kathmandu\.gov\.np/uploads/(?:medias|law)/[^\"<>]+?\."
    r"(?:pdf|jpe?g|png|webp|docx?))\"",
    re.IGNORECASE,
)


@dataclass
class NoticeStub:
    slug: str
    url: str
    title_ne: str
    date_bs: Optional[str] = None
    office: Optional[str] = None
    office_url: Optional[str] = None


@dataclass
class NoticeDetail:
    title_ne: Optional[str]
    published_at: Optional[datetime]
    files: list[str] = field(default_factory=list)


def parse_listing(html: str, lang: str = "np") -> list[NoticeStub]:
    """Return notice cards from /{lang}/notices?page=N.

    Cards are the <a href="/np/notices/<slug>"> that contain an <h3>; the
    header ticker repeats the latest notices without <h3>, so it's skipped.
    """
    tree = HTMLParser(html)
    prefix = f"/{lang}/notices/"
    out: list[NoticeStub] = []
    seen: set[str] = set()
    for a in tree.css(f'a[href^="{prefix}"]'):
        h3 = a.css_first("h3")
        if h3 is None:
            continue
        href = a.attributes.get("href", "").split("?")[0].split("#")[0]
        slug = href[len(prefix):].strip("/")
        if not slug or slug in seen:
            continue
        seen.add(slug)
        stub = NoticeStub(slug=slug, url=urljoin(BASE, href), title_ne=_clean(h3.text()))
        meta = a.next  # the sibling <div> holding date + office badge
        while meta is not None and meta.tag != "div":
            meta = meta.next
        if meta is not None:
            span = meta.css_first("span")
            if span is not None:
                stub.date_bs = _clean(span.text()) or None
            badge = meta.css_first("a[data-badge-link]")
            if badge is not None:
                stub.office = _clean(badge.text()) or None
                stub.office_url = urljoin(BASE, badge.attributes.get("href", ""))
        out.append(stub)
    return out


def parse_last_page(html: str) -> Optional[int]:
    tree = HTMLParser(html)
    nav = tree.css_first('nav[aria-label="Pagination"]')
    if nav is None:
        return None
    nums = [int(t) for t in re.findall(r"\b\d+\b", nav.text(separator=" "))]
    return max(nums) if nums else None


def parse_detail(html: str) -> NoticeDetail:
    tree = HTMLParser(html)

    def meta(prop: str) -> Optional[str]:
        node = tree.css_first(f'meta[property="{prop}"]') or tree.css_first(f'meta[name="{prop}"]')
        return node.attributes.get("content") if node else None

    published = None
    raw = meta("article:published_time")
    if raw:
        try:
            published = datetime.fromisoformat(raw)
            if published.tzinfo is None:
                published = published.replace(tzinfo=NPT)
        except ValueError:
            published = None
    # Attachment URLs appear in <link rel=preload>, <img>, <a> and in the RSC payload.
    # Attribute values may contain raw spaces in older law file names
    # ("uploads/law/2020/05/व्यवसाय कर उपनियम.pdf"); encode them so they're fetchable.
    found = [(m.start(), m.group(1)) for m in ATTR_FILE_RE.finditer(html)]
    found += [(m.start(), m.group(0)) for m in FILE_RE.finditer(html)]
    files, seen = [], set()
    for _, u in sorted(found):
        u = u.strip().replace(" ", "%20")
        key = unquote(u)  # same file written percent-encoded in one place and raw in another
        if key not in seen:
            seen.add(key)
            files.append(u)
    return NoticeDetail(title_ne=meta("og:title"), published_at=published, files=files)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()
