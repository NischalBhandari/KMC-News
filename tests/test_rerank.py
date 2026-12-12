from kmc_rag import rerank as rr
from kmc_rag.laws import base_title, version_family
from kmc_rag.search import tokens

FORM = "अनुसूची फाराम\n\n" + "\n".join(["पुरा", "नभएकोमा", "कार्या", "लयले", "प्रमाणि", "त पत्र", "सिफारि", "सपत्र",
                                        "जारी", "वडा", "अध्यक्ष", "्नेछ", "कागजात"])
TABLE = ("अनुसूची-९\n\nविज्ञापन करको दररेट\nक्र.सं\nविवरण\n१\nडिजिटल बोर्ड, ग्लो साइनबोर्ड, स्टिकरबाट गरिने\n"
         "विज्ञापन प्रचार सामग्रीको प्रतिवर्ष प्रतिवर्ग फुट\n७००\nपरिचयपाटी (Sign Board) ६ (छ) वर्ग फुटसम्म\n५००")


def test_economic_acts_are_one_annual_family():
    a, b = "कामपा आर्थिक ऐन २०७८", "काठमाडौँ महानगरपालिकाको अर्थसम्बन्धी प्रस्तावलाई कार्यान्वयन गर्न बनेको आर्थिक ऐन, २०८०"
    assert version_family(a, base_title(a)) == version_family(b, base_title(b))
    c = "काठमाडौँ महानगरपालिका राजस्व ऐन, २०८२"
    assert version_family(c, base_title(c)) == base_title(c)


def test_quality_and_coverage():
    assert rr.quality(rr.body(FORM)) < 0.6 < rr.quality(rr.body(TABLE))
    assert rr.coverage(tokens("साइनबोर्डको कर"), TABLE) == 1.0
    assert rr.coverage(["कर"], "प्रकार सरकारी") == 0.0  # short words only match whole words


def test_heuristic_pushes_noisy_vector_only_chunk_down():
    cands = [{"id": 1, "fused": 1 / 61, "content": "h\n" + FORM, "extract_method": "ocr"},
             {"id": 2, "fused": 1 / 62, "content": "h\n" + TABLE, "extract_method": "pdf-preeti"}]
    assert [c["id"] for c in rr.rerank("साइनबोर्ड", tokens("साइनबोर्ड"), cands)] == [2, 1]


def test_cross_encoder_orders_head_and_disables_when_slow(monkeypatch):
    monkeypatch.setenv("RERANKER", "onnx")
    monkeypatch.setenv("RERANK_TOP", "2")
    monkeypatch.setenv("RERANK_BUDGET_MS", "-1")  # any run is "too slow"
    monkeypatch.setattr(rr, "_disabled", False)
    monkeypatch.setattr(rr, "_cross_encoder", lambda: (lambda q, docs: [0.1 if "पहिलो" in d else 0.9 for d in docs]))
    mk = lambda i, t: {"id": i, "fused": 0.02 - i / 1000, "content": "h\n\nसाइनबोर्ड " + t, "extract_method": None}
    out = rr.rerank("साइनबोर्ड", ["साइनबोर्ड"], [mk(1, "पहिलो"), mk(2, "दोस्रो"), mk(3, "तेस्रो")])
    assert [c["id"] for c in out] == [2, 1, 3]
    assert out[0]["rerank"]["cross_encoder"] == 0.9
    assert rr._disabled  # next searches fall back to the heuristic


def test_missing_model_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv("RERANKER", "onnx")
    monkeypatch.setenv("RERANK_ONNX_DIR", str(tmp_path))
    monkeypatch.setattr(rr, "_disabled", False)
    rr._cross_encoder.cache_clear()
    cands = [{"id": 1, "fused": 0.02, "content": "h\n\nसाइनबोर्ड", "extract_method": None}]
    assert rr.rerank("साइनबोर्ड", ["साइनबोर्ड"], cands)[0]["rerank"]["coverage"] == 1.0
    rr._cross_encoder.cache_clear()
