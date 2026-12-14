"""/ask builds a short spoken answer from search results without touching a database."""
from kmc_rag import ask_api
from kmc_rag import search as s

SIGN = {"law_id": 1, "title": "विज्ञापन निर्देशिका २०७९", "citation": "विज्ञापन निर्देशिका २०७९, दफा ५",
        "provision": "दफा ५", "status": "in_force", "level_rank": 3, "score": 0.5, "retrieval": "hybrid",
        "url": "https://kathmandu.gov.np/np/notices/x", "warnings": [],
        "text": "विज्ञापन निर्देशिका\n\nसाइनबोर्डको उचाइ ३ फिट भन्दा बढी हुनु हुँदैन। अरू कुरा।"}
OLD = {**SIGN, "law_id": 2, "title": "पुरानो ऐन", "warnings": ["REPEALED (x): no longer in force"],
       "replaced_by": [{"title": "नयाँ ऐन"}]}


def _patch(monkeypatch, current, old, rules=()):
    monkeypatch.setattr(s, "search", lambda q, k=8, scope="all", include_superseded=False, **_:
                        (current + old) if include_superseded else current)
    monkeypatch.setattr(s, "rules", lambda **_: list(rules))
    ask_api._answer.cache_clear()


def test_number_law_and_ward_office(monkeypatch):
    rule = {"law_id": 1, "value": "३", "unit": "फिट", "quote": "साइनबोर्डको उचाइ ३ फिट भन्दा बढी हुनु हुँदैन।",
            "verified": False}
    _patch(monkeypatch, [SIGN], [], [rule])
    out = ask_api._answer("signboard height", "en", 5)
    assert out["found"] and out["key_number"] == "३ फिट"
    assert "विज्ञापन निर्देशिका २०७९" in out["say"] and "ward office" in out["say"]
    assert out["source_url"] == SIGN["url"] and not out["warnings"]


def test_repealed_law_is_flagged(monkeypatch):
    _patch(monkeypatch, [SIGN], [OLD])
    out = ask_api._answer("old act", "en", 5)
    assert any("no longer in force" in w and "नयाँ ऐन" in w for w in out["warnings"])
    assert "Note:" in out["say"]


def test_not_found(monkeypatch):
    _patch(monkeypatch, [], [])
    out = ask_api._answer("anything", "ne", 5)
    assert not out["found"] and "वडा" in out["say"]
