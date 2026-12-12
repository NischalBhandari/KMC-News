"""Law knowledge base: classify documents, split them into provisions,
pull numeric rules out with verbatim quotes, and track versions.

"Postgres for facts, vectors for knowledge":
  legal_document / legal_relation / legal_provision / legal_rule  = facts
  chunks (provision_id)                                           = knowledge
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field

from .config import settings
from .db import connect

log = logging.getLogger(__name__)

NE_DIGITS = "०१२३४५६७८९"
TO_ASCII = str.maketrans(NE_DIGITS, "0123456789")
NUM = r"[०-९0-9]+"

# ------------------------------------------------------------------ classification
# All classification, ranking and version rules live in config/precedence.yaml
# (see precedence_config.py / precedence.py). These wrappers keep the old API.
NOTICE_RANK = 90


def classify(title: str, category: str | None) -> dict:
    from .precedence_config import load

    c = load().classify(title, category)
    return {"doc_type": c["doc_type"], "issuer": c["issuer"], "level_rank": c["level_rank"],
            "year_bs": c["year"], "is_amendment": c["is_amendment"], "base_title": c["base_title"]}


def base_title(title: str) -> str:
    from .precedence_config import load

    return load().base_title(title)


def categories() -> list[str]:
    from .precedence_config import load

    return list(load().categories)


# ------------------------------------------------------------------ provision splitter
CHAPTER_RE = re.compile(rf"^\s*परिच्छेद\s*[-–—]?\s*({NUM})\s*(.*)$")
SCHEDULE_RE = re.compile(rf"^\s*अनुसूची\s*[-–—]?\s*({NUM})?\s*(.*)$")
SECTION_RE = re.compile(rf"^\s*({NUM})\s*\.\s+(.*)$")
SUBSECTION_RE = re.compile(rf"^\s*\(\s*({NUM})\s*\)\s*(.*)$")
HEADING_END = re.compile(r"\s*[:ः]\s*[-–—]*\s*")


@dataclass
class Provision:
    kind: str
    path_ne: str
    path: str
    heading: str
    text: str
    is_table: bool = False
    children: list["Provision"] = field(default_factory=list)


def _num(s: str) -> str:
    return s.translate(TO_ASCII)


def split_provisions(text: str) -> list[Provision]:
    """Split a Nepali law into preamble / chapters / sections (+ sub-sections) / schedules."""
    out: list[Provision] = []
    cur: Provision | None = None
    sub: Provision | None = None
    in_schedule = False
    pending_chapter: Provision | None = None
    pre: list[str] = []

    def add_line(line: str) -> None:
        nonlocal sub
        target = sub or cur
        if target is None:
            pre.append(line)
        else:
            target.text = f"{target.text}\n{line}" if target.text else line

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = CHAPTER_RE.match(line)
        if m and not in_schedule:
            pending_chapter = Provision("chapter", f"परिच्छेद-{m.group(1)}", f"ch{_num(m.group(1))}",
                                        m.group(2).strip(), "")
            out.append(pending_chapter)
            cur, sub = None, None
            continue
        m = SCHEDULE_RE.match(line)
        if m and (len(line) < 80):
            n = m.group(1)
            cur = Provision("schedule", f"अनुसूची-{n}" if n else "अनुसूची", f"sch{_num(n)}" if n else "sch",
                            m.group(2).strip(), "")
            out.append(cur)
            sub, in_schedule, pending_chapter = None, True, None
            continue
        if not in_schedule:
            m = SECTION_RE.match(line)
            if m:
                n, rest = m.group(1), m.group(2)
                parts = HEADING_END.split(rest, maxsplit=1)
                heading, body = (parts[0], parts[1]) if len(parts) == 2 and len(parts[0]) < 120 else ("", rest)
                cur = Provision("section", f"दफा {n}", f"s{_num(n)}", heading.strip(), "")
                out.append(cur)
                sub = None
                pending_chapter = None
                if body.strip():
                    m2 = SUBSECTION_RE.match(body)
                    if m2:
                        sub = Provision("subsection", f"दफा {n}({m2.group(1)})", f"s{_num(n)}({_num(m2.group(1))})",
                                        "", body.strip())
                        cur.children.append(sub)
                    else:
                        cur.text = body.strip()
                continue
            m = SUBSECTION_RE.match(line)
            if m and cur is not None and cur.kind == "section":
                sub = Provision("subsection", f"{cur.path_ne}({m.group(1)})", f"{cur.path}({_num(m.group(1))})",
                                "", line)
                cur.children.append(sub)
                continue
        if pending_chapter is not None and not pending_chapter.heading and len(line) < 80:
            pending_chapter.heading = line
            continue
        add_line(line)

    if pre:
        out.insert(0, Provision("preamble", "प्रस्तावना", "preamble", "", "\n".join(pre)))
    for p in out:
        if p.kind == "schedule":
            p.is_table = looks_like_table(p.text)
    return out


def looks_like_table(text: str) -> bool:
    lines = [l for l in text.splitlines() if l.strip()]
    numeric = sum(1 for l in lines if len(re.findall(NUM, l)) >= 2 or "|" in l)
    return len(lines) >= 3 and numeric / len(lines) > 0.4


def full_text(p: Provision) -> str:
    parts = [p.text] if p.text else []
    parts += [c.text for c in p.children]
    return "\n".join(parts).strip()


# ------------------------------------------------------------------ rule extraction
UNIT_AFTER = (r"वर्ग\s*फिट|वर्ग\s*मिटर|वर्ग\s*फुट|फिट|फुट|मिटर|मि\.|से\.?\s*मि\.?|सेन्टिमिटर|इन्च|"
              r"प्रतिशत|%|रुपैयाँ|रुपैया|दिन|महिना|वर्ष|तला|किलो(?:ग्राम)?|लिटर")
VALUE_AFTER = re.compile(rf"({NUM}(?:[.,]{NUM})*)\s*({UNIT_AFTER})")
VALUE_BEFORE = re.compile(rf"(रु\.?|रू\.?)\s*({NUM}(?:[,.]{NUM})*)")
# What the rule is about ...
SUBJECTS = [
    ("signboard", r"साइनबोर्ड|साईनबोर्ड|होर्डिङ|होडिङ|विज्ञापन\s*बोर्ड|बोर्ड"),
    ("advertising", r"विज्ञापन"),
    ("footpath", r"फुटपाथ|पेटी"),
    ("building", r"भवन|घर\s*निर्माण|तला"),
    ("food", r"खाद्य|खाना|होटल|रेष्टुरेन्ट|रेस्टुरेन्ट"),
    ("pharmacy", r"फार्मेसी|औषधि"),
    ("rent", r"घरबहाल|भाडा"),
    ("business", r"व्यवसाय|पसल|उद्योग|फर्म"),
]
# ... and which property of it the number measures
ATTRIBUTES = [
    ("height", r"उचाइ|उचाई|अग्लो"),
    ("area", r"क्षेत्रफल|आकार|साइज|वर्ग\s*फिट|वर्ग\s*मिटर"),
    ("distance", r"सेटब्याक|दूरी|छाड्नु\s*पर्ने|छोड्नु\s*पर्ने|निकाल्न"),
    ("fine", r"जरिवाना|दण्ड"),
    ("renewal", r"नवीकरण|नविकरण"),
    ("fee", r"शुल्क|दस्तुर"),
    ("tax", r"कर\b|करको|कर\s|राजस्व"),
    ("deadline", r"भित्र|म्याद|अवधि|मसान्त"),
    ("licence", r"इजाजत|अनुमतिपत्र|लाइसेन्स|अनुमति"),
    ("registration", r"दर्ता"),
]
TOPICS = SUBJECTS + ATTRIBUTES  # for the "topic" filter in tools
UNIT_CANON = {"फुट": "फिट", "रुपैया": "रुपैयाँ", "रू": "रु", "रू.": "रु", "रु.": "रु", "%": "प्रतिशत"}


def to_number(s: str) -> float | None:
    s = s.translate(TO_ASCII).replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[।?!])\s+|\n+", text) if s.strip()]


def nearest(table, sent: str, pos: int) -> str | None:
    best, best_d = None, 10**9
    for t, pat in table:
        for m in re.finditer(pat, sent):
            d = abs(m.start() - pos)
            if d < best_d:
                best, best_d = t, d
    return best


def extract_rules(text: str, context: str = "") -> list[dict]:
    """Numeric facts with the sentence they come from. Values are kept verbatim.
    topic = what it is about (signboard, building ...), attribute = what the
    number measures (height, fee, fine ...). context (provision heading / first
    lines) fills in for table rows that carry no keyword themselves."""
    ctx_subject = next((t for t, pat in SUBJECTS if re.search(pat, context)), None) if context else None
    ctx_attr = next((t for t, pat in ATTRIBUTES if re.search(pat, context)), None) if context else None
    rules = []
    for sent in sentences(text):
        found = [(m.start(), m.group(0), m.group(1), m.group(2)) for m in VALUE_AFTER.finditer(sent)]
        found += [(m.start(), m.group(0), m.group(2), m.group(1)) for m in VALUE_BEFORE.finditer(sent)]
        for pos, value_text, num, unit in sorted(found):
            unit = re.sub(r"\s+", " ", unit.strip())
            attr = nearest(ATTRIBUTES, sent, pos) or ctx_attr
            subject = nearest(SUBJECTS, sent, pos) or ctx_subject
            rules.append({"topic": subject or attr or "other", "attribute": attr,
                          "value_text": value_text.strip(), "value_num": to_number(num),
                          "unit": UNIT_CANON.get(unit, unit), "quote": sent[:1000]})
    return rules


# ------------------------------------------------------------------ DB: parse + versions
def parse_documents(redo: bool = False) -> int:
    """Split every extracted law into provisions and rules (cheap, runs anywhere)."""
    n = 0
    with connect() as conn:
        docs = conn.execute(
            f"""SELECT d.id, d.title_ne FROM legal_document d
                WHERE d.notice_id IS NOT NULL AND d.duplicate_of IS NULL
                  {'' if redo else 'AND d.parsed_at IS NULL'}
                  AND NOT EXISTS (SELECT 1 FROM attachments a WHERE a.notice_id = d.notice_id
                                  AND a.extracted_at IS NULL)
                  AND EXISTS (SELECT 1 FROM attachments a WHERE a.notice_id = d.notice_id)
                ORDER BY d.id"""
        ).fetchall()
        for doc_id, title in docs:
            atts = conn.execute(
                """SELECT a.text, a.text_method FROM attachments a JOIN legal_document d ON d.notice_id = a.notice_id
                   WHERE d.id = %s AND a.text IS NOT NULL ORDER BY a.id""", (doc_id,)).fetchall()
            text = "\n\n".join(unique_texts([t for t, _ in atts]))
            method = ",".join(sorted({m for _, m in atts})) or None
            conn.execute("DELETE FROM legal_provision WHERE doc_id = %s", (doc_id,))
            ord_ = 0
            seen_prov: set[str] = set()
            for p in split_provisions(text):
                key = norm_text(p.path_ne + p.text)
                if len(key) > 100 and key in seen_prov:
                    continue  # the same section/schedule printed twice in the file
                seen_prov.add(key)
                ord_ += 1
                pid = _insert_provision(conn, doc_id, None, ord_, p, method, full_text(p) if p.kind == "section" else p.text)
                rules_src = [] if p.kind == "chapter" else [(pid, p.text)]
                for c in p.children:
                    ord_ += 1
                    cid = _insert_provision(conn, doc_id, pid, ord_, c, method, c.text)
                    rules_src.append((cid, c.text))
                context = " ".join(x for x in (p.heading, p.text[:300]) if x)
                for prov_id, t in rules_src:
                    for r in extract_rules(t, context):
                        conn.execute(
                            """INSERT INTO legal_rule (provision_id, doc_id, topic, attribute, value_text, value_num,
                                                     unit, quote)
                               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                            (prov_id, doc_id, r["topic"], r["attribute"], r["value_text"], r["value_num"],
                             r["unit"], r["quote"]))
            conn.execute("UPDATE legal_document SET parsed_at = now() WHERE id = %s", (doc_id,))
            conn.commit()
            n += 1
            log.info("parsed law %s: %d provisions (%s)", doc_id, ord_, title[:60])
    # duplicates, versions and statuses: rules in config/precedence.yaml
    from .precedence import refresh

    refresh()
    return n


def _insert_provision(conn, doc_id, parent_id, ord_, p: Provision, method, text) -> int:
    return conn.execute(
        """INSERT INTO legal_provision (doc_id, parent_id, ord, kind, path_ne, path, heading, text_ne,
                                        is_table, extract_method)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (doc_id, parent_id, ord_, p.kind, p.path_ne, p.path, p.heading or None, text or "",
         p.is_table, method)).fetchone()[0]


# ------------------------------------------------------------------ duplicates
PUNCT_WS = re.compile(r"[\s.,;:!?।॥|()\[\]{}\"'“”‘’/\\\-–—_*•]+")


def norm_text(text: str) -> str:
    """Text with whitespace/punctuation removed, for spotting identical content
    that was published twice (two notices, or the same PDF under two URLs)."""
    return PUNCT_WS.sub("", (text or "").lower())


def text_hash(text: str) -> str | None:
    n = norm_text(text)
    return hashlib.sha1(n.encode()).hexdigest() if len(n) >= 200 else None


def unique_texts(texts: list[str]) -> list[str]:
    """Drop attachments whose text repeats an earlier one."""
    seen, out = set(), []
    for t in texts:
        key = norm_text(t)
        if key and key in seen:
            continue
        seen.add(key)
        out.append(t)
    return out


def norm_title(title: str) -> str:
    return PUNCT_WS.sub("", (title or "").translate(TO_ASCII)).replace("छात्राबास", "छात्रावास")


def _doc_text(conn, doc_id: int) -> str:
    atts = conn.execute(
        """SELECT a.text FROM attachments a JOIN legal_document d ON d.notice_id = a.notice_id
           WHERE d.id = %s AND a.text IS NOT NULL ORDER BY a.id""", (doc_id,)).fetchall()
    return "\n\n".join(unique_texts([t for (t,) in atts]))


def mark_duplicate(conn, doc_id: int, original: int) -> None:
    """Keep the earlier document; the copy keeps its row (so the scraper does not
    re-add it) but loses provisions, rules and chunks."""
    conn.execute("DELETE FROM legal_provision WHERE doc_id = %s", (doc_id,))
    conn.execute("DELETE FROM chunks WHERE legal_doc_id = %s", (doc_id,))
    conn.execute(
        """UPDATE legal_document SET duplicate_of = %s, status = 'duplicate', status_source = 'auto',
               status_note = %s, parsed_at = now() WHERE id = %s""",
        (original, f"same content as #{original}", doc_id))
    log.info("law %s is a duplicate of %s", doc_id, original)


def dedupe_within_docs(conn) -> dict:
    """Remove repeats inside one document (same section printed twice, chunks
    or rules stored twice), without re-embedding anything."""
    stats = {}
    stats["provisions"] = conn.execute(
        """DELETE FROM legal_provision p USING legal_provision q
           WHERE p.doc_id = q.doc_id AND p.parent_id IS NULL AND q.parent_id IS NULL AND p.id > q.id
             AND p.path_ne IS NOT DISTINCT FROM q.path_ne AND length(p.text_ne) > 100
             AND regexp_replace(p.text_ne, '\\s+', '', 'g') = regexp_replace(q.text_ne, '\\s+', '', 'g')""").rowcount
    stats["chunks"] = conn.execute(
        """DELETE FROM chunks c USING chunks o
           WHERE c.legal_doc_id = o.legal_doc_id AND c.id > o.id
             AND regexp_replace(c.content, '\\s+', '', 'g') = regexp_replace(o.content, '\\s+', '', 'g')""").rowcount
    stats["rules"] = conn.execute(
        """DELETE FROM legal_rule r USING legal_rule o
           WHERE r.doc_id = o.doc_id AND r.id > o.id AND r.value_text = o.value_text AND r.quote = o.quote
             AND r.attribute IS NOT DISTINCT FROM o.attribute""").rowcount
    return stats


def refresh() -> dict:
    """Kept for the CLI: see precedence.refresh()."""
    from .precedence import refresh as _refresh

    return _refresh()
