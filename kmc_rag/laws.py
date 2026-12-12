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
KMC_MARK = re.compile(r"महानगरपालिका|कामपा|का\.म\.पा|नगरपालिका|नगर\s*सभा|गाउँपालिका")
KNOWN_FEDERAL = re.compile(
    r"स्थानीय\s*सरकार\s*सञ्चालन|स्थानीय\s*स्वायत्त?\s*शासन|खाद्य\s*स्वच्छता|उपभोक्ता\s*संरक्षण|^कम्पनी\s*ऐन|"
    r"^श्रम\s*ऐन|औद्योगिक\s*व्यवसाय|^आयकर|मूल्य\s*अभिवृद्धि\s*कर|^भवन\s*ऐन|विदेशी\s*लगानी|"
    r"अन्तर\s*सरकारी\s*वित्त|वातावरण\s*संरक्षण|फोहोरमैला\s*व्यवस्थापन\s*ऐन|सार्वजनिक\s*खरिद")
KMC_MADE = {"act", "by-law", "regulation", "criteria", "directives", "procedure"}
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
    year = max(years) if years else None
    is_amendment = "संशोधन" in title
    if "प्रदेश" in title and doc_type in ("act", "rule", "ordinance"):
        issuer = "province"
    elif issuer == "kmc" and doc_type in ("act", "rule", "ordinance") and not KMC_MARK.search(title):
        # Local bodies could not make acts/rules before the Local Government Operation Act 2074,
        # and outside the KMC-made categories an unprefixed act is a federal one
        # (e.g. 'स्थानीय स्वायत्त शासन ऐन, २०५५' listed under existing laws).
        if (year is not None and year < 2074) or category not in KMC_MADE or KNOWN_FEDERAL.search(title):
            issuer = "federal"
    return {
        "doc_type": doc_type, "issuer": issuer,
        "level_rank": RANK.get((issuer, doc_type), DEFAULT_RANK),
        "year_bs": year,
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


# Laws re-issued every fiscal year under varying titles: each year's act replaces
# the previous one ('कामपा आर्थिक ऐन २०७८' -> '... आर्थिक ऐन, २०७९' -> '... बनेको आर्थिक ऐन, २०८०').
ANNUAL_FAMILIES = [
    (re.compile(r"आर्थिक\s*ऐन"), "आर्थिक ऐन (annual)"),
    (re.compile(r"विनियोजन\s*ऐन"), "विनियोजन ऐन (annual)"),
]


def version_family(title: str, base: str | None) -> str | None:
    """Key under which newer years replace older ones."""
    for rx, key in ANNUAL_FAMILIES:
        if rx.search(title or ""):
            return key
    return base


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
            year = conn.execute("SELECT year_bs FROM legal_document WHERE id = %s", (doc_id,)).fetchone()[0]
            h = text_hash(text)
            conn.execute("UPDATE legal_document SET content_hash = %s WHERE id = %s", (h, doc_id))
            # a copy of a document that is already parsed: keep that one
            orig = next((d for d in find_duplicates(conn, doc_id, title, year, h, text)
                         if _has_provisions(conn, d)), None)
            if orig is not None:
                mark_duplicate(conn, doc_id, orig)
                conn.commit()
                continue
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
           FROM legal_document WHERE duplicate_of IS NULL"""
    ).fetchall()
    by_key: dict[tuple, list] = {}
    for d in docs:
        if d[6] or not d[2] or d[5] is None or d[4] in ("budget",):
            continue
        by_key.setdefault((d[3], d[4], version_family(d[1], d[2])), []).append(d)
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
            """SELECT id FROM legal_document WHERE id <> %s AND NOT is_amendment AND duplicate_of IS NULL
               ORDER BY similarity(title_ne, %s) DESC LIMIT 1""", (d[0], target)).fetchone()
        if hit and conn.execute("SELECT similarity(title_ne, %s) FROM legal_document WHERE id = %s",
                                (target, hit[0])).fetchone()[0] > 0.45:
            _relate(conn, d[0], hit[0], "amends", f"title says it amends '{target}'")
            _auto_status(conn, hit[0], "amended", f"amended by #{d[0]} ({d[1]})")
    detect_repeals(conn)
    conn.execute("""UPDATE legal_document SET status = 'in_force', status_source = 'auto',
                        status_note = 'no newer version found in the KMC library'
                    WHERE status = 'unknown' AND status_source IS NULL AND doc_type <> 'budget'""")
    conn.commit()


def _relate(conn, a, b, rel, note, source: str = "auto") -> None:
    conn.execute(
        """INSERT INTO legal_relation (from_doc, to_doc, relation, source, note)
           VALUES (%s, %s, %s, %s, %s) ON CONFLICT (from_doc, to_doc, relation) DO NOTHING""",
        (a, b, rel, source, note))


# strength of an automatic status: a weaker one never overwrites a stronger one
STATUS_WEIGHT = {"unknown": 0, "in_force": 1, "amended": 2, "superseded": 3, "repealed": 4, "duplicate": 5}


def _auto_status(conn, doc_id, status, note, source: str = "auto") -> int:
    # never overwrite a status a human set
    row = conn.execute("SELECT status, status_source FROM legal_document WHERE id = %s", (doc_id,)).fetchone()
    if not row or row[1] == "manual":
        return 0
    cur, cur_src = row
    if cur == status and cur_src in ("auto", "curated"):
        return 0
    if cur_src in ("auto", "curated") and STATUS_WEIGHT.get(cur, 0) > STATUS_WEIGHT.get(status, 0):
        return 0
    conn.execute("UPDATE legal_document SET status = %s, status_source = %s, status_note = %s WHERE id = %s",
                 (status, source, note, doc_id))
    return 1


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


def find_duplicates(conn, doc_id: int, title: str, year, h: str | None, text: str) -> list[int]:
    """Other documents with the same content: identical text, or the same title
    and year with near-identical text (two KMC pages for one law)."""
    found = []
    if h:
        found += [r[0] for r in conn.execute(
            """SELECT id FROM legal_document WHERE content_hash = %s AND id <> %s AND duplicate_of IS NULL
               ORDER BY id""", (h, doc_id)).fetchall()]
    from rapidfuzz import fuzz
    cands = conn.execute(
        """SELECT d.id, d.title_ne FROM legal_document d
           WHERE d.id <> %s AND d.duplicate_of IS NULL AND d.year_bs IS NOT DISTINCT FROM %s
             AND similarity(d.title_ne, %s) > 0.6 ORDER BY d.id""", (doc_id, year, title)).fetchall()
    for cid, ctitle in cands:
        if cid in found or norm_title(ctitle) != norm_title(title):
            continue
        other = _doc_text(conn, cid)
        if other and text and fuzz.ratio(norm_text(other)[:20000], norm_text(text)[:20000]) >= 95:
            found.append(cid)
    return found


def _chunk_count(conn, doc_id: int) -> int:
    return conn.execute("SELECT count(*) FROM chunks WHERE legal_doc_id = %s", (doc_id,)).fetchone()[0]


def _has_provisions(conn, doc_id: int) -> bool:
    return conn.execute("SELECT EXISTS (SELECT 1 FROM legal_provision WHERE doc_id = %s)", (doc_id,)).fetchone()[0]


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


def dedupe_existing(conn) -> dict:
    """Clean data that was parsed/embedded before de-duplication existed,
    without re-embedding anything."""
    stats = {"duplicate_docs": 0, "duplicate_provisions": 0, "duplicate_chunks": 0, "duplicate_rules": 0}
    docs = conn.execute(
        """SELECT id, title_ne, year_bs FROM legal_document
           WHERE duplicate_of IS NULL AND parsed_at IS NOT NULL ORDER BY id""").fetchall()
    texts = {}
    for doc_id, title, year in docs:
        texts[doc_id] = _doc_text(conn, doc_id)
        conn.execute("UPDATE legal_document SET content_hash = %s WHERE id = %s", (text_hash(texts[doc_id]), doc_id))
    for doc_id, title, year in docs:
        if conn.execute("SELECT duplicate_of FROM legal_document WHERE id = %s", (doc_id,)).fetchone()[0]:
            continue
        group = find_duplicates(conn, doc_id, title, year, text_hash(texts[doc_id]), texts[doc_id])
        if not group:
            continue
        # keep the copy that is already embedded (most chunks), then the oldest row
        keep = max([doc_id, *group], key=lambda d: (_chunk_count(conn, d), -d))
        for d in [doc_id, *group]:
            if d != keep:
                mark_duplicate(conn, d, keep)
                stats["duplicate_docs"] += 1
    # the same top-level provision twice in one document (text repeated in the file)
    stats["duplicate_provisions"] = conn.execute(
        """DELETE FROM legal_provision p USING legal_provision q
           WHERE p.doc_id = q.doc_id AND p.parent_id IS NULL AND q.parent_id IS NULL AND p.id > q.id
             AND p.path_ne IS NOT DISTINCT FROM q.path_ne AND length(p.text_ne) > 100
             AND regexp_replace(p.text_ne, '\\s+', '', 'g') = regexp_replace(q.text_ne, '\\s+', '', 'g')""").rowcount
    stats["duplicate_chunks"] = conn.execute(
        """DELETE FROM chunks c USING chunks o
           WHERE c.legal_doc_id = o.legal_doc_id AND c.id > o.id
             AND regexp_replace(c.content, '\\s+', '', 'g') = regexp_replace(o.content, '\\s+', '', 'g')""").rowcount
    stats["duplicate_rules"] = conn.execute(
        """DELETE FROM legal_rule r USING legal_rule o
           WHERE r.doc_id = o.doc_id AND r.id > o.id AND r.value_text = o.value_text AND r.quote = o.quote
             AND r.attribute IS NOT DISTINCT FROM o.attribute""").rowcount
    conn.commit()
    return stats


# ------------------------------------------------------------------ repeals
# Repeals the KMC library itself does not show. Federal facts, checked Dec 2026;
# applied as source 'curated' (a manual status still wins). Each entry:
# (repealed title pattern, year, repealing law, where it says so)
KNOWN_REPEALS = [
    (r"स्थानीय\s*स्वायत्त?\s*शासन\s*ऐन", 2055, "स्थानीय सरकार सञ्चालन ऐन, २०७४", "दफा १३६"),
    (r"स्थानीय\s*स्वायत्त?\s*शासन\s*नियमावली", 2056, "स्थानीय सरकार सञ्चालन ऐन, २०७४",
     "parent act (स्थानीय स्वायत्त शासन ऐन, २०५५) repealed"),
    (r"^खाद्य\s*ऐन", 2023, "खाद्य स्वच्छता तथा गुणस्तर ऐन, २०८१", "खारेजी दफा"),
    (r"^पशु\s*आहार\s*ऐन", 2033, "खाद्य स्वच्छता तथा गुणस्तर ऐन, २०८१", "खारेजी दफा"),
    (r"उपभोक्ता\s*संरक्षण\s*ऐन", 2054, "उपभोक्ता संरक्षण ऐन, २०७५", "खारेजी दफा"),
    (r"^कम्पनी\s*ऐन", 2053, "कम्पनी ऐन, २०६३", "खारेजी दफा"),
    (r"^श्रम\s*ऐन", 2048, "श्रम ऐन, २०७४", "खारेजी दफा"),
    (r"औद्योगिक\s*व्यवसाय\s*ऐन", 2049, "औद्योगिक व्यवसाय ऐन, २०७३", "खारेजी दफा"),
    (r"औद्योगिक\s*व्यवसाय\s*ऐन", 2073, "औद्योगिक व्यवसाय ऐन, २०७६", "खारेजी दफा"),
    (r"विदेशी\s*लगानी\s*(तथा|र)\s*प्रविधि\s*हस्तान्तरण\s*ऐन", 2049,
     "विदेशी लगानी तथा प्रविधि हस्तान्तरण ऐन, २०७५", "खारेजी दफा"),
    (r"^आयकर\s*ऐन", 2031, "आयकर ऐन, २०५८", "खारेजी दफा"),
]
REPEAL_WORD = re.compile(r"खारेज")
LAW_NAME = re.compile(
    rf"((?:[^\s।,;:()०-९0-9]+\s+){{1,8}}?(?:ऐन|नियमावली|विनियमावली|नियमहरू|कार्यविधि|निर्देशिका|मापदण्ड|उपनियम)\s*,?\s*({NUM}))")


def repealed_names(text: str) -> list[tuple[str, int]]:
    """Law names in a repeal clause: '... खाद्य ऐन, २०२३ खारेज गरिएको छ' -> [('खाद्य ऐन, २०२३', 2023)]."""
    out = []
    for sent in re.split(r"[।\n]|\(\s*[०-९0-9]+\s*\)", text):
        if not REPEAL_WORD.search(sent):
            continue
        for m in LAW_NAME.finditer(sent):
            name = re.sub(r"^(देहायका|देहायको|यो|सो|तथा|र|र\s+)\s*", "", m.group(1).strip())
            out.append((name, int(_num(m.group(2)))))
    return out


def _find_doc(conn, pattern_or_title: str, year: int, regex: bool):
    rows = conn.execute(
        "SELECT id, title_ne FROM legal_document WHERE year_bs = %s AND duplicate_of IS NULL AND NOT is_amendment",
        (year,)).fetchall()
    for did, title in rows:
        t = re.sub(r"^(काठमाडौ[ँं]\s*महानगरपालिका(को)?|नेपाल)\s*", "", title)
        if regex and re.search(pattern_or_title, t):
            return did
        if not regex and norm_title(base_title(t)) == norm_title(base_title(pattern_or_title)):
            return did
    return None


def detect_repeals(conn) -> int:
    """Mark repealed laws from (1) the curated list and (2) the repeal
    ('खारेजी') sections of the laws we hold."""
    n = 0
    for pattern, year, by, where in KNOWN_REPEALS:
        did = _find_doc(conn, pattern, year, regex=True)
        if did is None:
            continue
        by_year = int(_num(re.findall(NUM, by)[-1]))
        by_id = _find_doc(conn, by, by_year, regex=False)
        note = f"repealed by {by} ({where})"
        if by_id:
            _relate(conn, by_id, did, "repeals", note, source="curated")
        n += _auto_status(conn, did, "repealed", note, source="curated")
    provs = conn.execute(
        """SELECT p.doc_id, d.title_ne, d.year_bs, p.text_ne FROM legal_provision p
           JOIN legal_document d ON d.id = p.doc_id
           WHERE d.duplicate_of IS NULL AND (p.heading ~ 'खारेज' OR (p.text_ne ~ 'खारेज' AND p.kind <> 'chapter'))""").fetchall()
    for doc_id, title, year, text in provs:
        for name, y in repealed_names(text):
            if year is not None and y >= year:
                continue
            did = _find_doc(conn, name, y, regex=False)
            if did is None or did == doc_id:
                continue
            note = f"repealed by {title} (its repeal section names '{name}')"
            _relate(conn, doc_id, did, "repeals", note)
            n += _auto_status(conn, did, "repealed", note)
    for did in (r[0] for r in conn.execute("SELECT id FROM legal_document WHERE status = 'repealed'").fetchall()):
        conn.execute("UPDATE legal_provision SET effective_to = COALESCE(effective_to, now()::date) WHERE doc_id = %s",
                     (did,))
    return n


def refresh() -> dict:
    """Re-classify, de-duplicate and re-link versions/repeals for data already in
    the database. Cheap (no OCR, no embedding): safe to run on the server."""
    with connect() as conn:
        changed = 0
        for did, title, cat in conn.execute("SELECT id, title_ne, category FROM legal_document").fetchall():
            c = classify(title, cat)
            changed += conn.execute(
                """UPDATE legal_document SET issuer = %s, doc_type = %s, level_rank = %s, base_title = %s,
                       year_bs = COALESCE(%s, year_bs), is_amendment = %s
                   WHERE id = %s AND (issuer, doc_type, level_rank) IS DISTINCT FROM (%s, %s, %s)""",
                (c["issuer"], c["doc_type"], c["level_rank"], c["base_title"], c["year_bs"], c["is_amendment"],
                 did, c["issuer"], c["doc_type"], c["level_rank"])).rowcount
        conn.commit()
        stats = {"reclassified": changed, **dedupe_existing(conn)}
        link_versions(conn)
        stats["status"] = dict(conn.execute("SELECT status, count(*) FROM legal_document GROUP BY 1").fetchall())
    return stats
