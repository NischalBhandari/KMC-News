"""Law knowledge base: classify documents, split them into provisions,
pull numeric rules out with verbatim quotes, and track versions.

"Postgres for facts, vectors for knowledge":
  legal_document / legal_relation / legal_provision / legal_rule  = facts
  chunks (provision_id)                                           = knowledge
"""
from __future__ import annotations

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
# KMC law-library categories: /np/contents/law/<category>
CATEGORIES = {
    "act": ("act", "kmc"), "by-law": ("bylaw", "kmc"), "criteria": ("criteria", "kmc"),
    "directives": ("directive", "kmc"), "procedure": ("procedure", "kmc"),
    "regulation": ("regulation", "kmc"), "others": ("other", "kmc"),
    "existing-laws": ("other", "kmc"), "federal-law": ("act", "federal"),
    "provincial-law": ("act", "province"),
}
# title keyword -> doc_type (checked in order; more specific first)
TITLE_TYPES = [
    ("अध्यादेश", "ordinance"), ("नियमावली", "rule"), ("विनियमावली", "regulation"),
    ("विनियम", "regulation"), ("उपनियम", "bylaw"), ("निर्देशिका", "directive"),
    ("कार्यविधि", "procedure"), ("मापदण्ड", "criteria"), ("नीति", "policy"),
    ("बजेट", "budget"), ("ऐन", "act"),
]
RANK = {  # lower = higher authority
    ("federal", "constitution"): 10, ("federal", "act"): 20, ("federal", "ordinance"): 20,
    ("federal", "rule"): 30, ("province", "act"): 40, ("province", "rule"): 45,
    ("kmc", "act"): 50, ("kmc", "budget"): 50, ("kmc", "bylaw"): 60, ("kmc", "regulation"): 60,
    ("kmc", "rule"): 60,
}
DEFAULT_RANK = 70  # directives, criteria, procedures, policies, others
NOTICE_RANK = 90


def classify(title: str, category: str | None) -> dict:
    doc_type, issuer = CATEGORIES.get(category or "", ("other", "kmc"))
    for kw, t in TITLE_TYPES:
        if kw in title:
            doc_type = t
            break
    if "संविधान" in title:
        doc_type, issuer = "constitution", "federal"
    years = [int(y) for y in re.findall(r"(?<!\d)(\d{4})(?!\d)", title.translate(TO_ASCII)) if 1990 <= int(y) <= 2200]
    is_amendment = "संशोधन" in title
    return {
        "doc_type": doc_type, "issuer": issuer,
        "level_rank": RANK.get((issuer, doc_type), DEFAULT_RANK),
        "year_bs": max(years) if years else None,
        "is_amendment": is_amendment,
        "base_title": base_title(title),
    }


def base_title(title: str) -> str:
    """Title without issuer prefix, years, punctuation and amendment words:
    'काठमाडौँ महानगरपालिका राजस्व ऐन, २०८२' -> 'राजस्व ऐन'."""
    t = title.translate(TO_ASCII)
    t = re.sub(r"\(.*?\)", " ", t)
    t = re.sub(r"काठमाडौ[ँं]\s*महानगरपालिका(को)?", " ", t)
    t = re.sub(r"\d{4}([_/\-]\d{2,4})?", " ", t)
    t = re.sub(r"(पहिलो|दोस्रो|तेस्रो|चौथो)?\s*संशोधन", " ", t)
    t = re.sub(r"[,.।:;\-–—_()\"'“”]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def amendment_target(title: str) -> str | None:
    """'... महानगर प्रहरी ऐन २०८० लाई संशोधन गर्न बनेको ऐन २०८२' -> 'महानगर प्रहरी ऐन २०८०'."""
    m = re.search(r"(.+?)\s*लाई\s*संशोधन", title)
    if not m:
        return None
    return re.sub(r"^काठमाडौ[ँं]\s*महानगरपालिका(को)?\s*", "", m.group(1)).strip()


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
                WHERE d.notice_id IS NOT NULL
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
            text = "\n\n".join(t for t, _ in atts)
            method = ",".join(sorted({m for _, m in atts})) or None
            conn.execute("DELETE FROM legal_provision WHERE doc_id = %s", (doc_id,))
            ord_ = 0
            for p in split_provisions(text):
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
        link_versions(conn)
    return n


def _insert_provision(conn, doc_id, parent_id, ord_, p: Provision, method, text) -> int:
    return conn.execute(
        """INSERT INTO legal_provision (doc_id, parent_id, ord, kind, path_ne, path, heading, text_ne,
                                        is_table, extract_method)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (doc_id, parent_id, ord_, p.kind, p.path_ne, p.path, p.heading or None, text or "",
         p.is_table, method)).fetchone()[0]


def link_versions(conn) -> None:
    """Automatic precedence (source='auto'; manual relations/status always win):
    * same issuer + type + base title, newer year  -> newer 'replaces' older;
      older becomes 'superseded' and its provisions get effective_to
    * '<X> लाई संशोधन गर्न बनेको ऐन'               -> amendment 'amends' X; X becomes 'amended'
    """
    docs = conn.execute(
        """SELECT id, title_ne, base_title, issuer, doc_type, year_bs, is_amendment, published_at
           FROM legal_document"""
    ).fetchall()
    by_key: dict[tuple, list] = {}
    for d in docs:
        if d[6] or not d[2] or d[5] is None or d[4] in ("budget",):
            continue
        by_key.setdefault((d[3], d[4], d[2]), []).append(d)
    for group in by_key.values():
        group.sort(key=lambda d: d[5])
        for older, newer in zip(group, group[1:]):
            if newer[5] > older[5]:
                _relate(conn, newer[0], older[0], "replaces", "same title, newer year")
                _auto_status(conn, older[0], "superseded", f"replaced by #{newer[0]} ({newer[1]})")
                conn.execute(
                    """UPDATE legal_provision SET effective_to = COALESCE(effective_to, %s::timestamptz::date)
                       WHERE doc_id = %s""", (newer[7], older[0]))
    for d in docs:
        if not d[6]:
            continue
        target = amendment_target(d[1])
        if not target:
            continue
        hit = conn.execute(
            """SELECT id FROM legal_document WHERE id <> %s AND NOT is_amendment
               ORDER BY similarity(title_ne, %s) DESC LIMIT 1""", (d[0], target)).fetchone()
        if hit and conn.execute("SELECT similarity(title_ne, %s) FROM legal_document WHERE id = %s",
                                (target, hit[0])).fetchone()[0] > 0.45:
            _relate(conn, d[0], hit[0], "amends", f"title says it amends '{target}'")
            _auto_status(conn, hit[0], "amended", f"amended by #{d[0]} ({d[1]})")
    conn.execute("""UPDATE legal_document SET status = 'in_force', status_source = 'auto',
                        status_note = 'no newer version found in the KMC library'
                    WHERE status = 'unknown' AND status_source IS NULL AND doc_type <> 'budget'""")
    conn.commit()


def _relate(conn, a, b, rel, note) -> None:
    conn.execute(
        """INSERT INTO legal_relation (from_doc, to_doc, relation, source, note)
           VALUES (%s, %s, %s, 'auto', %s) ON CONFLICT (from_doc, to_doc, relation) DO NOTHING""",
        (a, b, rel, note))


def _auto_status(conn, doc_id, status, note) -> None:
    # never overwrite a status a human set
    conn.execute(
        """UPDATE legal_document SET status = %s, status_source = 'auto', status_note = %s
           WHERE id = %s AND COALESCE(status_source, 'auto') = 'auto'
             AND NOT (status = 'superseded' AND %s = 'amended')""",
        (status, note, doc_id, status))


def set_status(doc_id: int, status: str, note: str | None = None) -> None:
    with connect() as conn:
        conn.execute(
            """UPDATE legal_document SET status = %s, status_source = 'manual', status_note = %s,
                   status_checked_at = now() WHERE id = %s""", (status, note, doc_id))
        if status in ("superseded", "repealed"):
            conn.execute("UPDATE legal_provision SET effective_to = COALESCE(effective_to, now()::date) "
                         "WHERE doc_id = %s", (doc_id,))
        conn.commit()


def add_relation(from_doc: int, to_doc: int, relation: str, note: str | None = None) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO legal_relation (from_doc, to_doc, relation, source, note)
               VALUES (%s, %s, %s, 'manual', %s)
               ON CONFLICT (from_doc, to_doc, relation) DO UPDATE SET source = 'manual', note = EXCLUDED.note""",
            (from_doc, to_doc, relation, note))
        conn.commit()
    if relation in ("replaces", "repeals"):
        set_status(to_doc, "superseded" if relation == "replaces" else "repealed", f"{relation} by #{from_doc}")
    elif relation == "amends":
        with connect() as conn:
            conn.execute("""UPDATE legal_document SET status = 'amended', status_source = 'manual',
                              status_note = %s, status_checked_at = now() WHERE id = %s""",
                         (f"amended by #{from_doc}", to_doc))
            conn.commit()
