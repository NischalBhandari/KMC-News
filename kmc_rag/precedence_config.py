"""Load and validate config/precedence.yaml, and the pure (no database) parts of
the precedence engine: title normalisation, classification, rule matching.

Everything corpus-specific lives in the YAML; see the comments there.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
PUNCT_WS = re.compile(r"[\s.,;:!?।॥|()\[\]{}\"'“”‘’/\\\-–—_*•]+")
CONDITION_KEYS = {"title", "title_not", "category", "category_not", "doc_type", "doc_type_not",
                  "issuer", "issuer_not", "year_lt", "year_gte", "is_amendment", "any"}
FIELDS = {"title", "category", "doc_type", "issuer", "year", "is_amendment", "base_title"}


class ConfigError(ValueError):
    pass


def config_path() -> Path:
    p = Path(os.getenv("PRECEDENCE_CONFIG", "config/precedence.yaml"))
    return p if p.is_absolute() or p.exists() else ROOT / p


# ------------------------------------------------------------------ validation helpers
def _need(d: dict, key: str, where: str):
    if not isinstance(d, dict) or key not in d:
        raise ConfigError(f"{where}: missing '{key}'")
    return d[key]


def _only(d: dict, allowed: set, where: str) -> None:
    if not isinstance(d, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(d).__name__}")
    extra = set(d) - allowed
    if extra:
        raise ConfigError(f"{where}: unknown key(s) {sorted(extra)}; allowed: {sorted(allowed)}")


def _rx(pattern: Any, where: str) -> re.Pattern:
    if not isinstance(pattern, str):
        raise ConfigError(f"{where}: expected a regex string")
    try:
        return re.compile(pattern)
    except re.error as e:
        raise ConfigError(f"{where}: bad regex {pattern!r}: {e}") from None


def _list(v: Any, where: str) -> list:
    if isinstance(v, str):
        return [v]
    if not isinstance(v, list):
        raise ConfigError(f"{where}: expected a list")
    return v


# ------------------------------------------------------------------ conditions
@dataclass
class Condition:
    title: re.Pattern | None = None
    title_not: re.Pattern | None = None
    sets: dict | None = None            # field -> (allowed set, negate)
    year_lt: int | None = None
    year_gte: int | None = None
    is_amendment: bool | None = None
    any_of: list["Condition"] | None = None

    @classmethod
    def parse(cls, d: dict | None, where: str) -> "Condition":
        d = d or {}
        _only(d, CONDITION_KEYS, where)
        c = cls(sets={})
        if "title" in d:
            c.title = _rx(d["title"], f"{where}.title")
        if "title_not" in d:
            c.title_not = _rx(d["title_not"], f"{where}.title_not")
        for f in ("category", "doc_type", "issuer"):
            if f in d:
                c.sets[f] = (set(_list(d[f], f"{where}.{f}")), False)
            if f + "_not" in d:
                c.sets[f] = (set(_list(d[f + "_not"], f"{where}.{f}_not")), True)
        for f in ("year_lt", "year_gte"):
            if f in d:
                if not isinstance(d[f], int):
                    raise ConfigError(f"{where}.{f}: expected a whole number")
                setattr(c, f, d[f])
        if "is_amendment" in d:
            if not isinstance(d["is_amendment"], bool):
                raise ConfigError(f"{where}.is_amendment: expected true/false")
            c.is_amendment = d["is_amendment"]
        if "any" in d:
            c.any_of = [cls.parse(x, f"{where}.any[{i}]") for i, x in enumerate(_list(d["any"], f"{where}.any"))]
        return c

    def __call__(self, doc: dict) -> bool:
        title = doc.get("title_norm") or ""
        if self.title and not self.title.search(title):
            return False
        if self.title_not and self.title_not.search(title):
            return False
        for f, (allowed, neg) in (self.sets or {}).items():
            if (doc.get(f) in allowed) == neg:
                return False
        y = doc.get("year")
        if self.year_lt is not None and not (y is not None and y < self.year_lt):
            return False
        if self.year_gte is not None and not (y is not None and y >= self.year_gte):
            return False
        if self.is_amendment is not None and bool(doc.get("is_amendment")) != self.is_amendment:
            return False
        if self.any_of and not any(c(doc) for c in self.any_of):
            return False
        return True


# ------------------------------------------------------------------ the config object
@dataclass
class Series:
    name: str
    match: Condition
    key: str
    group_by: list[str]
    relation: str
    link: str
    same_year: str
    source: str
    note: str


@dataclass
class Declared:
    relation: str
    target_title: re.Pattern
    target_year: int | None
    by_title: str
    by_year: int | None
    cite: str
    checked: str | None


class Config:
    def __init__(self, raw: dict, path: Path | None = None) -> None:
        self.path = path
        _only(raw, {"version", "statuses", "defaults", "hidden_result_factor", "relations", "sources", "ranks",
                    "titles", "classification", "series", "explicit_text", "duplicates", "declared"}, "top level")
        if raw.get("version") != 1:
            raise ConfigError("version: only version 1 is supported")

        # statuses
        self.statuses: dict[str, dict] = {}
        for name, s in (_need(raw, "statuses", "top level") or {}).items():
            _only(s, {"searchable", "ends_effect", "warning"}, f"statuses.{name}")
            self.statuses[name] = {"searchable": bool(s.get("searchable", True)),
                                   "ends_effect": bool(s.get("ends_effect", False)), "warning": s.get("warning")}
        for required in ("duplicate", "unknown"):
            if required not in self.statuses:
                raise ConfigError(f"statuses: '{required}' must be defined")
        d = raw.get("defaults") or {}
        _only(d, {"status", "status_note", "status_by_doc_type"}, "defaults")
        self.default_status = d.get("status", "in_force")
        self.default_note = d.get("status_note", "")
        self.default_by_type = d.get("status_by_doc_type") or {}
        for st in [self.default_status, *self.default_by_type.values()]:
            self._check_status(st, "defaults")
        self.hidden_factor = float(raw.get("hidden_result_factor", 0.5))

        # relations
        self.relations: dict[str, dict] = {}
        self.aliases: dict[str, str] = {}
        for name, r in (_need(raw, "relations", "top level") or {}).items():
            _only(r, {"target_status", "strength", "aliases"}, f"relations.{name}")
            if r.get("target_status") is not None:
                self._check_status(r["target_status"], f"relations.{name}.target_status")
            self.relations[name] = {"target_status": r.get("target_status"), "strength": int(r.get("strength", 0))}
            for a in r.get("aliases") or []:
                self.aliases[a] = name
        if "duplicate_of" not in self.relations:
            raise ConfigError("relations: 'duplicate_of' must be defined")

        # sources
        self.sources: dict[str, dict] = {}
        for name, s in (_need(raw, "sources", "top level") or {}).items():
            _only(s, {"priority", "apply"}, f"sources.{name}")
            if s.get("apply", "auto") not in ("auto", "review"):
                raise ConfigError(f"sources.{name}.apply: use auto or review")
            self.sources[name] = {"priority": int(_need(s, "priority", f"sources.{name}")),
                                  "apply": s.get("apply", "auto")}
        for required in ("manual", "heuristic", "declared", "explicit_text", "series"):
            if required not in self.sources:
                raise ConfigError(f"sources: '{required}' must be defined")
        if self.sources["heuristic"]["apply"] != "review":
            raise ConfigError("sources.heuristic.apply must be 'review': fuzzy matches are never applied unreviewed")

        # ranks
        rk = raw.get("ranks") or {}
        _only(rk, {"default", "table"}, "ranks")
        self.rank_default = int(rk.get("default", 70))
        self.rank_table = []
        for i, row in enumerate(rk.get("table") or []):
            _only(row, {"issuer", "doc_type", "rank"}, f"ranks.table[{i}]")
            self.rank_table.append((row.get("issuer", "*"), row.get("doc_type", "*"), int(_need(row, "rank", f"ranks.table[{i}]"))))

        # titles
        t = raw.get("titles") or {}
        _only(t, {"digits", "strip_prefixes", "base_title_remove", "equivalent_spellings"}, "titles")
        if t.get("digits", "none") not in ("devanagari", "none"):
            raise ConfigError("titles.digits: use devanagari or none")
        self.digits = t.get("digits", "none")
        self.strip_prefixes = [_rx(p, f"titles.strip_prefixes[{i}]") for i, p in enumerate(t.get("strip_prefixes") or [])]
        self.base_remove = [_rx(p, f"titles.base_title_remove[{i}]") for i, p in enumerate(t.get("base_title_remove") or [])]
        self.spellings = [tuple(x) for x in t.get("equivalent_spellings") or []]

        # classification
        c = _need(raw, "classification", "top level")
        _only(c, {"default", "categories", "title_doc_types", "rules", "year", "amendment"}, "classification")
        self.cls_default = c.get("default") or {"doc_type": "other", "issuer": "other"}
        self.categories = c.get("categories") or {}
        for k, v in self.categories.items():
            _only(v, {"doc_type", "issuer"}, f"classification.categories.{k}")
        self.title_types = []
        for i, x in enumerate(c.get("title_doc_types") or []):
            _only(x, {"pattern", "doc_type"}, f"classification.title_doc_types[{i}]")
            self.title_types.append((_rx(x["pattern"], f"classification.title_doc_types[{i}].pattern"), x["doc_type"]))
        self.cls_rules = []
        for i, r in enumerate(c.get("rules") or []):
            where = f"classification.rules[{i}]"
            _only(r, {"name", "when", "set"}, where)
            _only(r.get("set") or {}, {"doc_type", "issuer"}, f"{where}.set")
            self.cls_rules.append((r.get("name", str(i)), Condition.parse(r.get("when"), f"{where}.when"), r.get("set") or {}))
        y = c.get("year") or {}
        _only(y, {"pattern", "min", "max", "pick"}, "classification.year")
        self.year_rx = _rx(y.get("pattern", r"(?<!\d)(\d{4})(?!\d)"), "classification.year.pattern")
        self.year_min, self.year_max = int(y.get("min", 0)), int(y.get("max", 10 ** 6))
        if y.get("pick", "max") not in ("max", "min", "first", "last"):
            raise ConfigError("classification.year.pick: use max, min, first or last")
        self.year_pick = y.get("pick", "max")
        am = c.get("amendment") or {}
        _only(am, {"title"}, "classification.amendment")
        self.amend_rx = _rx(am["title"], "classification.amendment.title") if am.get("title") else None

        # series
        self.series: list[Series] = []
        for i, s in enumerate(raw.get("series") or []):
            where = f"series[{i}]"
            _only(s, {"name", "match", "key", "group_by", "relation", "link", "same_year", "source", "note"}, where)
            rel = self.relation_name(_need(s, "relation", where), where)
            for g in s.get("group_by") or []:
                if g not in FIELDS:
                    raise ConfigError(f"{where}.group_by: unknown field {g!r}; use {sorted(FIELDS)}")
            for f in re.findall(r"\{(\w+)\}", str(_need(s, "key", where))):
                if f not in FIELDS:
                    raise ConfigError(f"{where}.key: unknown field {{{f}}}; use {sorted(FIELDS)}")
            if s.get("link", "consecutive") not in ("consecutive", "latest"):
                raise ConfigError(f"{where}.link: use consecutive or latest")
            if s.get("same_year", "skip") not in ("skip", "review"):
                raise ConfigError(f"{where}.same_year: use skip or review")
            src = s.get("source", "series")
            self._check_source(src, f"{where}.source")
            self.series.append(Series(s.get("name", f"series{i}"), Condition.parse(s.get("match"), f"{where}.match"),
                                      str(s["key"]), list(s.get("group_by") or []), rel, s.get("link", "consecutive"),
                                      s.get("same_year", "skip"), src, s.get("note", "")))

        # explicit text
        e = raw.get("explicit_text") or {}
        _only(e, {"repeal_clause", "amendment_title"}, "explicit_text")
        rc = e.get("repeal_clause") or {"enabled": False}
        _only(rc, {"enabled", "relation", "provision_pattern", "sentence_split", "trigger", "name_pattern",
                   "strip_name_prefix", "target_must_be_older", "fuzzy_min"}, "explicit_text.repeal_clause")
        self.repeal = None
        if rc.get("enabled"):
            w = "explicit_text.repeal_clause"
            self.repeal = {
                "relation": self.relation_name(rc.get("relation", "repeals"), w),
                "provision_pattern": _need(rc, "provision_pattern", w),
                "split": _rx(rc.get("sentence_split", r"[\n.]"), f"{w}.sentence_split"),
                "trigger": _rx(_need(rc, "trigger", w), f"{w}.trigger"),
                "name": _rx(_need(rc, "name_pattern", w), f"{w}.name_pattern"),
                "strip": _rx(rc.get("strip_name_prefix", r"^$"), f"{w}.strip_name_prefix"),
                "older": bool(rc.get("target_must_be_older", True)),
                "fuzzy_min": float(rc.get("fuzzy_min", 0.6)),
            }
            _rx(self.repeal["provision_pattern"], f"{w}.provision_pattern")
            if self.repeal["name"].groups < 2:
                raise ConfigError(f"{w}.name_pattern: needs 2 groups (name, year)")
        at = e.get("amendment_title") or {"enabled": False}
        _only(at, {"enabled", "relation", "pattern", "fuzzy_min"}, "explicit_text.amendment_title")
        self.amend_title = None
        if at.get("enabled"):
            w = "explicit_text.amendment_title"
            self.amend_title = {"relation": self.relation_name(at.get("relation", "amends"), w),
                                "pattern": _rx(_need(at, "pattern", w), f"{w}.pattern"),
                                "fuzzy_min": float(at.get("fuzzy_min", 0.45))}

        # duplicates
        du = raw.get("duplicates") or {}
        _only(du, {"exact_text", "near_identical"}, "duplicates")
        ex, ni = du.get("exact_text") or {}, du.get("near_identical") or {}
        _only(ex, {"enabled", "min_chars", "source"}, "duplicates.exact_text")
        _only(ni, {"enabled", "min_ratio", "source"}, "duplicates.near_identical")
        self.dup_exact = {"enabled": bool(ex.get("enabled", True)), "min_chars": int(ex.get("min_chars", 200)),
                          "source": ex.get("source", "explicit_text")}
        self.dup_near = {"enabled": bool(ni.get("enabled", True)), "min_ratio": float(ni.get("min_ratio", 95)),
                         "source": ni.get("source", "heuristic")}
        self._check_source(self.dup_exact["source"], "duplicates.exact_text.source")
        self._check_source(self.dup_near["source"], "duplicates.near_identical.source")

        # declared
        self.declared: list[Declared] = []
        for i, x in enumerate(raw.get("declared") or []):
            where = f"declared[{i}]"
            _only(x, {"relation", "target", "by", "cite", "checked"}, where)
            tg, by = _need(x, "target", where), _need(x, "by", where)
            _only(tg, {"title", "year"}, f"{where}.target")
            _only(by, {"title", "year"}, f"{where}.by")
            self.declared.append(Declared(self.relation_name(_need(x, "relation", where), where),
                                          _rx(_need(tg, "title", f"{where}.target"), f"{where}.target.title"),
                                          tg.get("year"), str(_need(by, "title", f"{where}.by")), by.get("year"),
                                          str(x.get("cite", "")), str(x["checked"]) if x.get("checked") else None))

    # -------------------------------------------------------------- checks
    def _check_status(self, st: str, where: str) -> None:
        if st not in self.statuses:
            raise ConfigError(f"{where}: unknown status {st!r}; defined: {sorted(self.statuses)}")

    def _check_source(self, src: str, where: str) -> None:
        if src not in self.sources:
            raise ConfigError(f"{where}: unknown source {src!r}; defined: {sorted(self.sources)}")

    def relation_name(self, name: str, where: str = "relation") -> str:
        name = self.aliases.get(name, name)
        if name not in self.relations:
            raise ConfigError(f"{where}: unknown relation {name!r}; defined: {sorted(self.relations)}")
        return name

    # -------------------------------------------------------------- titles
    def norm_digits(self, s: str) -> str:
        return (s or "").translate(DEVANAGARI_DIGITS) if self.digits == "devanagari" else (s or "")

    def strip_prefix(self, title: str) -> str:
        t = self.norm_digits(title).strip()
        for rx in self.strip_prefixes:
            t = rx.sub(" ", t, count=1).strip()
        return t

    def base_title(self, title: str) -> str:
        t = self.strip_prefix(title)
        for rx in self.base_remove:
            t = rx.sub(" ", t)
        t = re.sub(r"[,.।:;\-–—_()\"'“”]", " ", t)
        return re.sub(r"\s+", " ", t).strip()

    def title_key(self, title: str) -> str:
        """Comparable form: no spaces/punctuation, equivalent spellings unified."""
        t = PUNCT_WS.sub("", self.norm_digits(title))
        for variant, canon in self.spellings:
            t = t.replace(variant, canon)
        return t

    def year_of(self, title: str) -> int | None:
        ys = [int(m.group(1)) for m in self.year_rx.finditer(self.norm_digits(title))]
        ys = [y for y in ys if self.year_min <= y <= self.year_max]
        if not ys:
            return None
        return {"max": max, "min": min, "first": lambda v: v[0], "last": lambda v: v[-1]}[self.year_pick](ys)

    # -------------------------------------------------------------- classification
    def classify(self, title: str, category: str | None) -> dict:
        start = self.categories.get(category or "", self.cls_default)
        doc = {"title": title, "title_norm": self.norm_digits(title), "category": category,
               "doc_type": start.get("doc_type", self.cls_default.get("doc_type")),
               "issuer": start.get("issuer", self.cls_default.get("issuer")),
               "year": self.year_of(title),
               "is_amendment": bool(self.amend_rx and self.amend_rx.search(self.norm_digits(title)))}
        for rx, t in self.title_types:
            if rx.search(doc["title_norm"]):
                doc["doc_type"] = t
                break
        applied = []
        for name, cond, sets in self.cls_rules:
            if cond(doc):
                doc.update(sets)
                applied.append(name)
        doc["base_title"] = self.base_title(title)
        doc["level_rank"] = self.rank(doc["issuer"], doc["doc_type"])
        doc["rules_applied"] = applied
        return doc

    def rank(self, issuer: str, doc_type: str) -> int:
        for i, t, r in self.rank_table:
            if i in ("*", issuer) and t in ("*", doc_type):
                return r
        return self.rank_default

    # -------------------------------------------------------------- statuses
    def hidden_statuses(self) -> list[str]:
        return [s for s, v in self.statuses.items() if not v["searchable"]]

    def warning(self, status: str, note: str | None, by: str | None) -> str | None:
        w = (self.statuses.get(status) or {}).get("warning")
        if not w:
            return None
        return w.replace("{note}", note or "").replace("{by}", by or note or "a newer document")

    def summary(self) -> dict:
        return {
            "file": str(self.path), "statuses": list(self.statuses), "hidden_in_search": self.hidden_statuses(),
            "relations": list(self.relations),
            "sources_by_priority": [f"{k} ({v['priority']}, {v['apply']})" for k, v in
                                    sorted(self.sources.items(), key=lambda kv: -kv[1]["priority"])],
            "classification_categories": len(self.categories), "classification_rules": [r[0] for r in self.cls_rules],
            "series": [s.name for s in self.series],
            "explicit_text": [k for k, v in (("repeal_clause", self.repeal), ("amendment_title", self.amend_title)) if v],
            "declared": len(self.declared),
        }


_cache: dict = {}


def load(path: Path | None = None) -> Config:
    """The parsed config, re-read whenever the file changes (no restart needed)."""
    p = Path(path) if path else config_path()
    mtime = p.stat().st_mtime
    hit = _cache.get(p)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{p}: not valid YAML: {e}") from None
    cfg = Config(raw, p)
    _cache[p] = (mtime, cfg)
    return cfg
