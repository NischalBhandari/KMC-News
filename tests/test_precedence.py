"""The YAML-driven precedence engine, without a database."""
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from kmc_rag import precedence as pr
from kmc_rag.precedence_config import Config, ConfigError, config_path, load

RAW = yaml.safe_load(Path(config_path()).read_text(encoding="utf-8"))


def docs_from(cfg, rows):
    out = {}
    for i, (title, cat) in enumerate(rows, 1):
        c = cfg.classify(title, cat)
        out[i] = {"id": i, "title": title, "title_norm": c["title_norm"], "category": cat, "doc_type": c["doc_type"],
                  "issuer": c["issuer"], "year": c["year"], "is_amendment": c["is_amendment"],
                  "base_title": c["base_title"], "published_at": datetime(2020, 1, i, tzinfo=timezone.utc),
                  "duplicate_of": None, "content_hash": None, "chunks": 0,
                  "key": cfg.title_key(cfg.base_title(title))}
    return out


def test_shipped_config_is_valid():
    cfg = load()
    assert cfg.hidden_statuses() == ["superseded", "repealed", "duplicate"]
    assert cfg.relation_name("replaces") == "supersedes"  # alias
    assert cfg.sources["heuristic"]["apply"] == "review"


@pytest.mark.parametrize("mutate, msg", [
    (lambda r: r["sources"]["heuristic"].update(apply="auto"), "never applied unreviewed"),
    (lambda r: r["relations"]["repeals"].update(target_status="gone"), "unknown status"),
    (lambda r: r["series"][0].update(relation="replaced_by"), "unknown relation"),
    (lambda r: r["series"][0]["match"].update(title="([unclosed"), "bad regex"),
    (lambda r: r["series"][0].update(colour="red"), "unknown key"),
    (lambda r: r["series"][0].update(key="{publisher}"), "unknown field"),
])
def test_config_errors_name_the_problem(mutate, msg):
    raw = yaml.safe_load(yaml.safe_dump(RAW, allow_unicode=True))
    mutate(raw)
    with pytest.raises(ConfigError, match=msg):
        Config(raw)


def test_annual_series_and_same_title_series():
    cfg = load()
    docs = docs_from(cfg, [
        ("कामपा आर्थिक ऐन २०७८", "act"),
        ("काठमाडौँ महानगरपालिकाको आर्थिक ऐन, २०७९", "act"),
        ("काठमाडौँ महानगरपालिकाको अर्थसम्बन्धी प्रस्तावलाई कार्यान्वयन गर्न बनेको आर्थिक ऐन, २०८०", "act"),
        ("काठमाडौँ महानगरपालिका राजस्व ऐन, २०८१", "act"),
        ("काठमाडौँ महानगरपालिका राजस्व ऐन, २०८२", "act"),
        ("काठमाडौँ महानगरपालिकाको आर्थिक ऐन ( पहिलो संशोधन २०८१ )", "act"),  # amendment: not an edition
    ])
    rels = {(r.from_doc, r.to_doc, r.relation, r.source, r.rule) for r in pr.series_relations(cfg, docs)}
    assert rels == {(2, 1, "supersedes", "series", "annual_economic_act"),
                    (3, 2, "supersedes", "series", "annual_economic_act"),
                    (5, 4, "supersedes", "series", "same_base_title")}


def test_same_year_editions_go_to_review():
    cfg = load()
    docs = docs_from(cfg, [("कामपा आर्थिक ऐन २०८०", "act"), ("काठमाडौँ महानगरपालिकाको आर्थिक ऐन, २०८०", "act")])
    (r,) = pr.series_relations(cfg, docs)
    assert (r.from_doc, r.to_doc, r.source) == (2, 1, "heuristic")
    assert cfg.sources[r.source]["apply"] == "review"


def test_repeal_clause_names_and_amendment_titles():
    cfg = load()
    t = ("१३६. खारेजी र बचाउ : (१) स्थानीय स्वायत्त शासन ऐन, २०५५ खारेज गरिएको छ ।\n"
         "(२) खाद्य ऐन, २०२३ र पशु आहार ऐन, २०३३ खारेज गरिएका छन् ।\n(३) यो ऐन बमोजिम भएको मानिनेछ ।")
    assert pr.repeal_names(cfg, t) == [("स्थानीय स्वायत्त शासन ऐन, 2055", 2055), ("खाद्य ऐन, 2023", 2023),
                                       ("पशु आहार ऐन, 2033", 2033)]
    title = "काठमाडौँ महानगरपालिका महानगर प्रहरी ऐन २०८० लाई संशोधन गर्न बनेका ऐन २०८२"
    assert pr.amendment_target(cfg, title) == "महानगर प्रहरी ऐन 2080"


def test_exact_names_auto_fuzzy_names_review():
    cfg = load()
    docs = docs_from(cfg, [("महानगर प्रहरी ऐन, २०८०", "act"), ("महानगरीय प्रहरी ऐन, २०८०", "act")])
    exact, fuzzy = pr.find_by_name(cfg, docs, "महानगर प्रहरी ऐन 2080", 2080, 0.45)
    assert exact == [1] and fuzzy == []
    exact, fuzzy = pr.find_by_name(cfg, {2: docs[2]}, "महानगर प्रहरी ऐन 2080", 2080, 0.45)
    assert exact == [] and fuzzy[0][0] == 2


def test_declared_works_without_the_repealing_law_in_the_db():
    cfg = load()
    docs = docs_from(cfg, [("स्थानीय स्वायत्त शासन ऐन, २०५५", "existing-laws"), ("खाद्य ऐन, २०२३", "existing-laws")])
    rels = pr.declared_relations(cfg, docs)
    assert {(r.from_doc, r.to_doc, r.relation, r.source) for r in rels} == {(None, 1, "repeals", "declared"),
                                                                             (None, 2, "repeals", "declared")}
    assert rels[0].from_title.startswith("स्थानीय सरकार सञ्चालन ऐन")


def test_warning_placeholders():
    cfg = load()
    assert "स्थानीय सरकार" in cfg.warning("superseded", None, "स्थानीय सरकार सञ्चालन ऐन")
    assert cfg.warning("in_force", None, None) is None
