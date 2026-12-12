"""Precedence engine: rebuild relations and statuses from config/precedence.yaml.

    kmc-rag law refresh      runs `refresh()`: re-classify, find duplicates, derive
                             relations (series, explicit text, declared), sync them
                             into legal_relation, recompute every status.

Relations carry `source` (manual | declared | explicit_text | series | heuristic)
and `review_state`:
    manual    added by hand (`law relate`)              never touched by refresh
    auto      from a source with apply: auto            rebuilt on every refresh
    pending   from a source with apply: review          waits for `law approve/reject`
    approved  pending, then approved by you             kept even if no longer derived
    rejected  pending, then rejected by you             kept so it is never suggested again
Active relations (manual, auto, approved) decide statuses. Manual status overrides
live in legal_status_override and always win.
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass

from rapidfuzz import fuzz

from .db import connect
from .precedence_config import Config, load

log = logging.getLogger(__name__)
ACTIVE = ("manual", "auto", "approved")


@dataclass
class Rel:
    from_doc: int | None
    to_doc: int
    relation: str
    source: str
    rule: str
    note: str
    from_title: str | None = None
    confidence: float | None = None

    @property
    def key(self):
        return (self.from_doc, self.to_doc, self.relation, self.from_title or "")


# ------------------------------------------------------------------ documents
def load_docs(conn, cfg: Config) -> dict[int, dict]:
    rows = conn.execute(
        """SELECT d.id, d.title_ne, d.category, d.doc_type, d.issuer, d.year_bs, d.is_amendment, d.base_title,
                  d.published_at, d.duplicate_of, d.content_hash,
                  (SELECT count(*) FROM chunks c WHERE c.legal_doc_id = d.id)
           FROM legal_document d""").fetchall()
    docs = {}
    for (i, title, cat, dt, iss, year, am, base, pub, dup, h, nchunks) in rows:
        docs[i] = {"id": i, "title": title, "title_norm": cfg.norm_digits(title), "category": cat, "doc_type": dt,
                   "issuer": iss, "year": year, "is_amendment": am, "base_title": base, "published_at": pub,
                   "duplicate_of": dup, "content_hash": h, "chunks": nchunks,
                   "key": cfg.title_key(cfg.base_title(title))}
    return docs


def reclassify(conn, cfg: Config) -> int:
    changed = 0
    for did, title, cat in conn.execute("SELECT id, title_ne, category FROM legal_document").fetchall():
        c = cfg.classify(title, cat)
        changed += conn.execute(
            """UPDATE legal_document SET issuer = %s, doc_type = %s, level_rank = %s, base_title = %s,
                   year_bs = COALESCE(%s, year_bs), is_amendment = %s
               WHERE id = %s AND (issuer, doc_type, level_rank, base_title, is_amendment, year_bs)
                     IS DISTINCT FROM (%s, %s, %s, %s, %s, COALESCE(%s, year_bs))""",
            (c["issuer"], c["doc_type"], c["level_rank"], c["base_title"], c["year"], c["is_amendment"],
             did, c["issuer"], c["doc_type"], c["level_rank"], c["base_title"], c["is_amendment"], c["year"])).rowcount
    return changed


def _when(d: dict) -> tuple:
    return (d["year"] or 0, d["published_at"].timestamp() if d["published_at"] else 0, d["id"])


def find_by_name(cfg: Config, docs: dict, name: str, year: int | None, fuzzy_min: float | None = None,
                 exclude: int | None = None) -> tuple[list[int], list[tuple[int, float]]]:
    """Documents a name refers to: (exact matches, fuzzy [(id, similarity)])."""
    key = cfg.title_key(cfg.base_title(name))
    pool = [d for d in docs.values() if d["id"] != exclude and not d["duplicate_of"] and not d["is_amendment"]
            and (year is None or d["year"] == year)]
    exact = [d["id"] for d in pool if d["key"] == key and key]
    fuzzy = []
    if not exact and fuzzy_min is not None and key:
        for d in pool:
            s = fuzz.ratio(key, d["key"]) / 100
            if s >= fuzzy_min:
                fuzzy.append((d["id"], round(s, 3)))
        fuzzy.sort(key=lambda x: -x[1])
    return exact, fuzzy[:1]


# ------------------------------------------------------------------ derivations (pure)
def series_relations(cfg: Config, docs: dict) -> list[Rel]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for d in docs.values():
        if d["duplicate_of"] or d["year"] is None:
            continue
        for s in cfg.series:
            if s.match(d):
                key = re.sub(r"\{(\w+)\}", lambda m: str(d.get(m.group(1)) or ""), s.key).strip()
                if key:
                    groups[(s.name, key, *[d.get(g) for g in s.group_by])].append(d)
                break  # first matching series only
    by_name = {s.name: s for s in cfg.series}
    out = []
    for (name, key, *_), members in groups.items():
        s = by_name[name]
        by_year: dict[int, list[dict]] = defaultdict(list)
        for d in members:
            by_year[d["year"]].append(d)
        years = sorted(by_year)
        for i, y in enumerate(years):
            newer = by_year[y]
            if s.same_year == "review" and len(newer) > 1:
                ordered = sorted(newer, key=_when)
                for a, b in zip(ordered, ordered[1:]):
                    out.append(Rel(b["id"], a["id"], s.relation, "heuristic", name,
                                   f"{s.note}; same year {y}, published later", confidence=0.5))
            if i == 0:
                continue
            older_years = years[i - 1:i] if s.link == "consecutive" else (years[:i] if i == len(years) - 1 else [])
            for oy in older_years:
                for n in newer:
                    for o in by_year[oy]:
                        out.append(Rel(n["id"], o["id"], s.relation, s.source, name, s.note))
    return out


def repeal_names(cfg: Config, text: str) -> list[tuple[str, int | None]]:
    """Names in the repeal sentences of a provision: [('खाद्य ऐन, 2023', 2023), ...]."""
    rc = cfg.repeal
    out = []
    for sent in rc["split"].split(cfg.norm_digits(text)):
        if not rc["trigger"].search(sent):
            continue
        for m in rc["name"].finditer(sent):
            name = rc["strip"].sub("", m.group(1).strip()).strip()
            try:
                year = int(m.group(2))
            except (TypeError, ValueError):
                year = None
            out.append((name, year))
    return out


def amendment_target(cfg: Config, title: str) -> str | None:
    if not cfg.amend_title:
        return None
    m = cfg.amend_title["pattern"].search(cfg.norm_digits(title))
    return cfg.strip_prefix(m.group(1)).strip() if m else None


def explicit_relations(conn, cfg: Config, docs: dict) -> list[Rel]:
    out = []
    if cfg.repeal:
        rc = cfg.repeal
        provs = conn.execute(
            """SELECT p.doc_id, p.text_ne FROM legal_provision p
               WHERE p.kind <> 'chapter' AND (coalesce(p.heading, '') ~ %s OR p.text_ne ~ %s)""",
            (rc["provision_pattern"], rc["provision_pattern"])).fetchall()
        seen = set()
        for doc_id, text in provs:
            src = docs.get(doc_id)
            if not src or src["duplicate_of"]:
                continue
            for name, y in repeal_names(cfg, text):
                if rc["older"] and src["year"] is not None and y is not None and y >= src["year"]:
                    continue
                exact, fuzzy = find_by_name(cfg, docs, name, y, rc["fuzzy_min"], exclude=doc_id)
                for t in exact:
                    if (doc_id, t) not in seen:
                        seen.add((doc_id, t))
                        out.append(Rel(doc_id, t, rc["relation"], "explicit_text", "repeal_clause",
                                       f"its repeal clause names '{name}'"))
                for t, sim in fuzzy:
                    if (doc_id, t) not in seen:
                        seen.add((doc_id, t))
                        out.append(Rel(doc_id, t, rc["relation"], "heuristic", "repeal_clause",
                                       f"its repeal clause names '{name}' (title similarity {sim})", confidence=sim))
    if cfg.amend_title:
        at = cfg.amend_title
        for d in docs.values():
            if not d["is_amendment"] or d["duplicate_of"]:
                continue
            target = amendment_target(cfg, d["title"])
            if not target:
                continue
            exact, fuzzy = find_by_name(cfg, docs, target, cfg.year_of(target), at["fuzzy_min"], exclude=d["id"])
            for t in exact:
                out.append(Rel(d["id"], t, at["relation"], "explicit_text", "amendment_title",
                               f"title says it amends '{target}'"))
            for t, sim in fuzzy:
                out.append(Rel(d["id"], t, at["relation"], "heuristic", "amendment_title",
                               f"title says it amends '{target}' (title similarity {sim})", confidence=sim))
    return out


def declared_relations(cfg: Config, docs: dict) -> list[Rel]:
    out = []
    for i, x in enumerate(cfg.declared):
        targets = [d for d in docs.values() if not d["duplicate_of"]
                   and (x.target_year is None or d["year"] == x.target_year)
                   and x.target_title.search(cfg.strip_prefix(d["title"]))]
        by_name = f"{x.by_title}" + (f", {x.by_year}" if x.by_year else "")
        exact, _ = find_by_name(cfg, docs, x.by_title, x.by_year)
        verb = cfg.relations[x.relation]["target_status"] or x.relation
        note = f"{verb} by {by_name}" + (f" ({x.cite})" if x.cite else "") + \
               (f"; checked {x.checked}" if x.checked else "")
        for t in targets:
            froms = [f for f in exact if f != t["id"]]
            if froms:
                out += [Rel(f, t["id"], x.relation, "declared", f"declared[{i}]", note) for f in froms]
            else:
                out.append(Rel(None, t["id"], x.relation, "declared", f"declared[{i}]", note, from_title=by_name))
    return out


def doc_texts(conn) -> dict[int, str]:
    rows = conn.execute(
        """SELECT d.id, a.text FROM legal_document d JOIN attachments a ON a.notice_id = d.notice_id
           WHERE a.text IS NOT NULL ORDER BY d.id, a.id""").fetchall()
    from .laws import unique_texts

    acc: dict[int, list[str]] = defaultdict(list)
    for i, t in rows:
        acc[i].append(t)
    return {i: "\n\n".join(unique_texts(ts)) for i, ts in acc.items()}


def duplicate_relations(conn, cfg: Config, docs: dict) -> list[Rel]:
    from .laws import norm_text, text_hash

    texts = doc_texts(conn)
    for i, t in texts.items():
        h = text_hash(t) if len(norm_text(t)) >= cfg.dup_exact["min_chars"] else None
        if h != docs[i]["content_hash"]:
            conn.execute("UPDATE legal_document SET content_hash = %s WHERE id = %s", (h, i))
            docs[i]["content_hash"] = h
    keep = lambda grp: max(grp, key=lambda d: (d["chunks"], -d["id"]))  # embedded copy, then oldest
    out, grouped = [], set()
    if cfg.dup_exact["enabled"]:
        by_hash: dict[str, list[dict]] = defaultdict(list)
        for d in docs.values():
            if d["content_hash"]:
                by_hash[d["content_hash"]].append(d)
        for grp in by_hash.values():
            if len(grp) > 1:
                k = keep(grp)
                for d in grp:
                    grouped.add(d["id"])
                    if d is not k:
                        out.append(Rel(d["id"], k["id"], "duplicate_of", cfg.dup_exact["source"], "exact_text",
                                       "identical text"))
    if cfg.dup_near["enabled"]:
        by_title: dict[tuple, list[dict]] = defaultdict(list)
        for d in docs.values():
            if d["id"] in texts:
                by_title[(cfg.title_key(d["title"]), d["year"])].append(d)
        for grp in by_title.values():
            if len(grp) < 2:
                continue
            k = keep(grp)
            for d in grp:
                if d is k or (d["id"] in grouped and k["id"] in grouped
                              and d["content_hash"] == k["content_hash"]):
                    continue
                ratio = fuzz.ratio(norm_text(texts[d["id"]])[:20000], norm_text(texts[k["id"]])[:20000])
                if ratio >= cfg.dup_near["min_ratio"]:
                    out.append(Rel(d["id"], k["id"], "duplicate_of", cfg.dup_near["source"], "near_identical",
                                   f"same title and year, text {ratio:.0f}% alike", confidence=round(ratio / 100, 3)))
    return out


# ------------------------------------------------------------------ database sync
def sync_relations(conn, cfg: Config, derived: list[Rel]) -> dict:
    existing = {}
    manual = set()
    for (rid, f, t, rel, ft, src, state) in conn.execute(
            "SELECT id, from_doc, to_doc, relation, from_title, source, review_state FROM legal_relation").fetchall():
        rel = cfg.aliases.get(rel, rel)
        if state == "manual" or src == "manual":
            manual.add((f, t, rel))
            continue
        existing[(f, t, rel, ft or "")] = (rid, state)
    stats = {"added": 0, "updated": 0, "removed": 0, "pending": 0}
    wanted = {}
    for r in derived:  # one row per key; the highest-priority source wins
        cur = wanted.get(r.key)
        if cur is None or cfg.sources[r.source]["priority"] > cfg.sources[cur.source]["priority"]:
            wanted[r.key] = r
    for key, r in wanted.items():
        if (r.from_doc, r.to_doc, r.relation) in manual:
            continue
        auto = cfg.sources[r.source]["apply"] == "auto"
        if key in existing:
            rid, state = existing.pop(key)
            new_state = state if state in ("approved", "rejected") else ("auto" if auto else "pending")
            conn.execute(
                """UPDATE legal_relation SET relation = %s, source = %s, rule = %s, note = %s, confidence = %s,
                       review_state = %s WHERE id = %s""",
                (r.relation, r.source, r.rule, r.note, r.confidence, new_state, rid))
            stats["updated"] += 1
        else:
            new_state = "auto" if auto else "pending"
            conn.execute(
                """INSERT INTO legal_relation (from_doc, to_doc, relation, source, rule, note, confidence,
                                               review_state, from_title)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (r.from_doc, r.to_doc, r.relation, r.source, r.rule, r.note, r.confidence, new_state, r.from_title))
            stats["added"] += 1
        stats["pending"] += new_state == "pending"
    for key, (rid, state) in existing.items():  # no longer derived; keep your decisions
        if state not in ("approved", "rejected"):
            conn.execute("DELETE FROM legal_relation WHERE id = %s", (rid,))
            stats["removed"] += 1
    return stats


def apply_duplicates(conn) -> dict:
    """Active duplicate_of relations make the copy a duplicate; a copy without one
    is restored (and re-parsed/re-embedded by the next worker run)."""
    from .laws import mark_duplicate

    active = dict(conn.execute(
        f"""SELECT from_doc, min(to_doc) FROM legal_relation WHERE relation = 'duplicate_of'
            AND review_state IN {ACTIVE} AND from_doc IS NOT NULL GROUP BY from_doc""").fetchall())
    stats = {"marked": 0, "restored": 0}
    for copy, orig in active.items():
        cur = conn.execute("SELECT duplicate_of FROM legal_document WHERE id = %s", (copy,)).fetchone()[0]
        if cur != orig:
            mark_duplicate(conn, copy, orig)
            stats["marked"] += 1
    for (did,) in conn.execute("SELECT id FROM legal_document WHERE duplicate_of IS NOT NULL").fetchall():
        if did not in active:
            conn.execute("UPDATE legal_document SET duplicate_of = NULL, parsed_at = NULL WHERE id = %s", (did,))
            stats["restored"] += 1
    return stats


def compute_statuses(conn, cfg: Config) -> dict:
    docs = {r[0]: r[1:] for r in conn.execute(
        "SELECT id, title_ne, doc_type, duplicate_of, year_bs, published_at FROM legal_document").fetchall()}
    overrides = {r[0]: r[1:] for r in conn.execute(
        "SELECT doc_id, status, note FROM legal_status_override").fetchall()}
    incoming: dict[int, list] = defaultdict(list)
    for (f, t, rel, src, note, ft, eff) in conn.execute(
            f"""SELECT from_doc, to_doc, relation, source, note, from_title, effective_date FROM legal_relation
                WHERE review_state IN {ACTIVE}""").fetchall():
        rel = cfg.aliases.get(rel, rel)
        if rel in cfg.relations and cfg.relations[rel]["target_status"]:
            incoming[t].append((f, rel, src, note, ft, eff))
    counts: dict[str, int] = defaultdict(int)
    for did, (title, doc_type, dup, year, pub) in docs.items():
        by, end = None, None
        if did in overrides:
            status, note = overrides[did]
            source = "manual"
        elif dup:
            status, source, note = "duplicate", "auto", f"same content as #{dup}"
            by = docs.get(dup, (None,))[0]
        elif incoming.get(did):
            def rank(x):
                f, rel, src, *_ = x
                fy = docs[f][3] if f in docs else 0
                return (cfg.sources.get(src, {"priority": 0})["priority"], cfg.relations[rel]["strength"], fy or 0)
            f, rel, source, note, ft, eff = max(incoming[did], key=rank)
            status = cfg.relations[rel]["target_status"]
            by = docs[f][0] if f in docs else ft
            end = eff or (docs[f][4] if f in docs else None)
            note = f"{note} [#{f}]" if f else note
        else:
            status = cfg.default_by_type.get(doc_type, cfg.default_status)
            source, note = "default", cfg.default_note
        conn.execute(
            """UPDATE legal_document SET status = %s, status_source = %s, status_note = %s, status_by = %s
               WHERE id = %s AND (status, status_source, status_note, status_by)
                     IS DISTINCT FROM (%s, %s, %s, %s)""",
            (status, source, note, by, did, status, source, note, by))
        if cfg.statuses.get(status, {}).get("ends_effect"):
            conn.execute(
                """UPDATE legal_provision SET effective_to = COALESCE(%s::timestamptz::date, now()::date)
                   WHERE doc_id = %s AND effective_to IS NULL""", (end, did))
        else:
            conn.execute("UPDATE legal_provision SET effective_to = NULL WHERE doc_id = %s AND effective_to IS NOT NULL",
                         (did,))
        counts[status] += 1
    return dict(counts)


def _derive(conn, cfg: Config, docs: dict) -> list[Rel]:
    return declared_relations(cfg, docs) + series_relations(cfg, docs) + explicit_relations(conn, cfg, docs)


def refresh(conn=None) -> dict:
    """Re-read the YAML and rebuild classification, relations and statuses.
    No OCR, no embedding: safe to run on the server any time."""
    if conn is None:
        with connect() as c:
            return refresh(c)
    from .laws import dedupe_within_docs

    cfg = load()
    stats = {"config": str(cfg.path), "reclassified": reclassify(conn, cfg)}
    docs = load_docs(conn, cfg)
    dups = duplicate_relations(conn, cfg, docs)
    # pass 1 settles duplicates; pass 2 derives versions from the de-duplicated set
    sync_relations(conn, cfg, dups + _derive(conn, cfg, docs))
    stats["duplicates"] = apply_duplicates(conn)
    docs = load_docs(conn, cfg)
    stats["relations"] = sync_relations(conn, cfg, dups + _derive(conn, cfg, docs))
    stats["cleanup"] = dedupe_within_docs(conn)
    stats["status"] = compute_statuses(conn, cfg)
    conn.commit()
    stats["pending_review"] = stats["relations"]["pending"]
    return stats


# ------------------------------------------------------------------ human decisions (CLI only)
def review_queue(rule: str | None = None) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """SELECT r.id, r.relation, r.rule, r.note, r.confidence, a.id, a.title_ne, b.id, b.title_ne, r.from_title
               FROM legal_relation r LEFT JOIN legal_document a ON a.id = r.from_doc
               JOIN legal_document b ON b.id = r.to_doc
               WHERE r.review_state = 'pending' AND (%s::text IS NULL OR r.rule = %s)
               ORDER BY r.rule, r.confidence DESC NULLS LAST, r.id""", (rule, rule)).fetchall()
    return [{"id": i, "suggestion": f"#{aid or '-'} {at or ft} --{rel}--> #{bid} {bt}", "rule": rule_, "why": note,
             "confidence": conf} for i, rel, rule_, note, conf, aid, at, bid, bt, ft in rows]


def decide(ids: list[int], approve: bool, note: str | None = None, rule: str | None = None) -> dict:
    state = "approved" if approve else "rejected"
    with connect() as conn:
        if rule:
            ids = [r[0] for r in conn.execute(
                "SELECT id FROM legal_relation WHERE review_state = 'pending' AND rule = %s", (rule,)).fetchall()]
        n = conn.execute(
            """UPDATE legal_relation SET review_state = %s, reviewed_at = now(),
                   note = CASE WHEN %s::text IS NULL THEN note ELSE note || ' | review: ' || %s END
               WHERE id = ANY(%s) AND review_state IN ('pending', 'approved', 'rejected')""",
            (state, note, note, ids)).rowcount
        conn.commit()
        return {state: n, **refresh(conn)}


def set_override(doc_id: int, status: str | None, note: str | None = None) -> dict:
    cfg = load()
    with connect() as conn:
        if status is None:
            conn.execute("DELETE FROM legal_status_override WHERE doc_id = %s", (doc_id,))
        else:
            if status not in cfg.statuses:
                raise ValueError(f"unknown status {status!r}; defined in YAML: {sorted(cfg.statuses)}")
            conn.execute(
                """INSERT INTO legal_status_override (doc_id, status, note) VALUES (%s, %s, %s)
                   ON CONFLICT (doc_id) DO UPDATE SET status = EXCLUDED.status, note = EXCLUDED.note,
                       created_at = now()""", (doc_id, status, note))
        conn.execute("UPDATE legal_document SET status_checked_at = now() WHERE id = %s", (doc_id,))
        conn.commit()
        return refresh(conn)


def add_manual_relation(from_doc: int, to_doc: int, relation: str, note: str | None = None) -> dict:
    cfg = load()
    relation = cfg.relation_name(relation)
    with connect() as conn:
        conn.execute(
            """INSERT INTO legal_relation (from_doc, to_doc, relation, source, review_state, note)
               VALUES (%s, %s, %s, 'manual', 'manual', %s)
               ON CONFLICT (from_doc, to_doc, relation) DO UPDATE SET source = 'manual', review_state = 'manual',
                   note = EXCLUDED.note, rule = NULL""", (from_doc, to_doc, relation, note))
        conn.commit()
        return refresh(conn)


def remove_manual_relation(rel_id: int) -> dict:
    with connect() as conn:
        n = conn.execute("DELETE FROM legal_relation WHERE id = %s AND review_state = 'manual'", (rel_id,)).rowcount
        conn.commit()
        return {"removed": n, **refresh(conn)}


def explain(doc_id: int) -> dict:
    with connect() as conn:
        d = conn.execute(
            """SELECT id, title_ne, category, doc_type, issuer, level_rank, year_bs, status, status_source,
                      status_note, status_by, duplicate_of FROM legal_document WHERE id = %s""", (doc_id,)).fetchone()
        if not d:
            return {}
        ov = conn.execute("SELECT status, note, created_at FROM legal_status_override WHERE doc_id = %s",
                          (doc_id,)).fetchone()
        rels = conn.execute(
            """SELECT r.id, r.from_doc, coalesce(a.title_ne, r.from_title), r.relation, r.to_doc, b.title_ne,
                      r.source, r.rule, r.review_state, r.note
               FROM legal_relation r LEFT JOIN legal_document a ON a.id = r.from_doc
               LEFT JOIN legal_document b ON b.id = r.to_doc
               WHERE r.from_doc = %s OR r.to_doc = %s ORDER BY r.id""", (doc_id, doc_id)).fetchall()
    cfg = load()
    keys = ["id", "title", "category", "doc_type", "issuer", "level_rank", "year", "status", "status_source",
            "status_note", "status_by", "duplicate_of"]
    out = dict(zip(keys, d))
    out["classification_rules_applied"] = cfg.classify(d[1], d[2])["rules_applied"]
    out["manual_override"] = {"status": ov[0], "note": ov[1], "since": ov[2].isoformat()} if ov else None
    out["relations"] = [{"id": i, "from": f"#{f} {ft}", "relation": rel, "to": f"#{t} {tt}", "source": src,
                         "rule": rule, "state": st, "note": note} for i, f, ft, rel, t, tt, src, rule, st, note in rels]
    return out
