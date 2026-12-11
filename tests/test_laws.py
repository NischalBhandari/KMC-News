from kmc_rag.laws import (amendment_target, base_title, classify, extract_rules, looks_like_table,
                          split_provisions)
from kmc_rag.search import tokens

LAW = """काठमाडौँ महानगरपालिका बाह्य विज्ञापन नियमन निर्देशिका, २०७९
प्रस्तावनाः महानगरपालिका क्षेत्रभित्र बाह्य विज्ञापनलाई व्यवस्थित गर्न वाञ्छनीय भएकोले,
परिच्छेद-१
प्रारम्भिक
१. संक्षिप्त नाम र प्रारम्भः (१) यस निर्देशिकाको नाम "बाह्य विज्ञापन नियमन निर्देशिका, २०७९" रहेको छ ।
(२) यो निर्देशिका तुरुन्त प्रारम्भ हुनेछ ।
२. परिभाषाः विषय वा प्रसङ्गले अर्को अर्थ नलागेमा यस निर्देशिकामा,–
(क) "साइनबोर्ड" भन्नाले व्यवसायको नाम लेखिएको बोर्ड सम्झनु पर्छ ।
परिच्छेद-२
साइनबोर्ड सम्बन्धी व्यवस्था
३. साइनबोर्डको आकारः (१) पसलको साइनबोर्डको उचाइ ३ फिट भन्दा बढी हुनु हुँदैन ।
(२) साइनबोर्ड सडकतर्फ ०.५ मिटर भन्दा बढी निकाल्न पाइने छैन ।
(३) यो दफा उल्लङ्घन गर्नेलाई रु. ५,००० सम्म जरिवाना हुनेछ ।
४. नवीकरणः साइनबोर्ड अनुमति प्रत्येक वर्ष आषाढ मसान्तभित्र नवीकरण गर्नु पर्नेछ र नवीकरण शुल्क ५०० रुपैयाँ लाग्नेछ ।
अनुसूची-१
(दफा ३ सँग सम्बन्धित)
क्र.सं. | बोर्डको किसिम | अधिकतम क्षेत्रफल
१. | सामान्य | १२ वर्ग फिट
२. | प्रकाशयुक्त | ८ वर्ग फिट
"""


def test_split_provisions_structure():
    ps = split_provisions(LAW)
    kinds = [(p.kind, p.path_ne, p.heading) for p in ps]
    assert kinds[0][0] == "preamble"
    assert ("chapter", "परिच्छेद-१", "प्रारम्भिक") in kinds
    assert ("section", "दफा ३", "साइनबोर्डको आकार") in kinds
    s3 = next(p for p in ps if p.path == "s3")
    assert [c.path for c in s3.children] == ["s3(1)", "s3(2)", "s3(3)"]
    assert s3.children[0].text.startswith("(१) पसलको साइनबोर्डको उचाइ ३ फिट")
    s2 = next(p for p in ps if p.path == "s2")
    assert "(क) \"साइनबोर्ड\" भन्नाले" in s2.text  # clauses stay inside their section
    sch = next(p for p in ps if p.kind == "schedule")
    assert sch.path_ne == "अनुसूची-१" and sch.is_table
    assert "१२ वर्ग फिट" in sch.text
    # numbered rows inside the schedule are not sections
    assert not any(p.kind == "section" and p.path == "s1" and "सामान्य" in p.text for p in ps)


def test_extract_rules_verbatim():
    rules = extract_rules("(१) पसलको साइनबोर्डको उचाइ ३ फिट भन्दा बढी हुनु हुँदैन । "
                          "(३) उल्लङ्घन गर्नेलाई रु. ५,००० सम्म जरिवाना हुनेछ ।")
    by_val = {r["value_text"]: r for r in rules}
    assert (by_val["३ फिट"]["topic"], by_val["३ फिट"]["attribute"], by_val["३ फिट"]["value_num"]) == \
        ("signboard", "height", 3)
    assert by_val["रु. ५,०००"]["attribute"] == "fine" and by_val["रु. ५,०००"]["value_num"] == 5000
    assert by_val["रु. ५,०००"]["quote"].startswith("(३) उल्लङ्घन")
    r = extract_rules("नवीकरण शुल्क ५०० रुपैयाँ लाग्नेछ ।")[0]
    assert (r["attribute"], r["unit"], r["value_num"]) == ("fee", "रुपैयाँ", 500)
    rows = extract_rules("१. | सामान्य | १२ वर्ग फिट", context="साइनबोर्डको अधिकतम क्षेत्रफल")
    assert (rows[0]["topic"], rows[0]["attribute"], rows[0]["unit"], rows[0]["value_num"]) == \
        ("signboard", "area", "वर्ग फिट", 12)
    assert extract_rules("सडकतर्फ ०.५ मिटर भन्दा बढी")[0]["value_num"] == 0.5


def test_classify_and_versions():
    c = classify("काठमाडौँ महानगरपालिका राजस्व ऐन, २०८२", "act")
    assert (c["doc_type"], c["issuer"], c["year_bs"], c["level_rank"]) == ("act", "kmc", 2082, 50)
    assert c["base_title"] == "राजस्व ऐन"
    assert classify("खाद्य स्वच्छता तथा गुणस्तर ऐन, २०८१", "federal-law")["level_rank"] == 20
    assert classify("फार्मेसी सञ्चालन निर्देशिका २०८१", "directives")["doc_type"] == "directive"
    assert classify("व्यवसाय कर उपनियम, २०६९", "by-law")["doc_type"] == "bylaw"
    assert base_title("काठमाडौँ महानगरपालिकाको आर्थिक ऐन ( पहिलो संशोधन २०८१ )") == "आर्थिक ऐन"
    t = "काठमाडौँ महानगरपालिका महानगर प्रहरी ऐन २०८० लाई संशोधन गर्न बनेका ऐन २०८२"
    assert amendment_target(t) == "महानगर प्रहरी ऐन २०८०"
    assert classify(t, "act")["is_amendment"]


def test_table_detection_and_tokens():
    assert not looks_like_table("एउटा वाक्य मात्र ।")
    assert tokens("साइनबोर्डको अधिकतम आकार कति हो?") == ["साइनबोर्डको", "अधिकतम", "आकार"]


def test_federal_issuer_for_unprefixed_old_acts():
    from kmc_rag.laws import classify
    assert classify("स्थानीय स्वायत्त शासन ऐन, २०५५", "act")["issuer"] == "federal"
    assert classify("स्थानीय सरकार सञ्चालन ऐन, २०७४", "act")["issuer"] == "federal"
    assert classify("कामपा आर्थिक ऐन २०७८", "act")["issuer"] == "kmc"
    assert classify("व्यवसाय कर उपनियम, २०६९", "by-law")["issuer"] == "kmc"


def test_repeal_clause_names():
    from kmc_rag.laws import repealed_names
    t = ("१३६. खारेजी र बचाउ : (१) स्थानीय स्वायत्त शासन ऐन, २०५५ खारेज गरिएको छ ।\n"
         "(२) खाद्य ऐन, २०२३ र पशु आहार ऐन, २०३३ खारेज गरिएका छन् ।\n(३) यो ऐन बमोजिम भएको मानिनेछ ।")
    assert repealed_names(t) == [("स्थानीय स्वायत्त शासन ऐन, २०५५", 2055), ("खाद्य ऐन, २०२३", 2023),
                                 ("पशु आहार ऐन, २०३३", 2033)]


def test_duplicate_text_helpers():
    from kmc_rag.laws import norm_title, text_hash, unique_texts
    a = "अनुसूची-९\nविज्ञापन करको दररेट " * 20
    assert unique_texts([a, a.replace("\n", "  "), "अर्को"]) == [a, "अर्को"]
    assert text_hash(a) == text_hash(a.replace(" ", "\n"))
    assert norm_title("छात्राबास (होस्टल) संचालन सम्बन्धि मापदण्ड, २०८०") == \
        norm_title("छात्रावास (होस्टल) संचालन सम्बन्धि मापदण्ड २०८०")


def test_search_dedupe_key_ignores_title_header():
    from kmc_rag.search import _dedupe_key
    body = "अनुसूची-१\n\n(१४) छात्रावासको साइनबोर्ड ..."
    assert _dedupe_key("मापदण्ड, २०८० | kmc criteria 2080\n" + body.split("\n\n")[0] + "\n\n x  y") == \
        _dedupe_key("अर्को शीर्षक\nअनुसूची-१\n\nx y")
