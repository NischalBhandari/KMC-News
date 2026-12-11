from types import SimpleNamespace

from kmc_rag.engines import blocks_to_text, html_to_text
from kmc_rag.evaluate import cer, date_recall, dates


def test_cer_basic():
    assert cer("काठमाडौं महानगरपालिका", "काठमाडौं महानगरपालिका") == 0
    assert round(cer("abcd", "abxd"), 2) == 0.25
    # whitespace and line breaks don't count as errors
    assert cer("नतिजा  प्रकाशन\nसम्बन्धमा", "नतिजा प्रकाशन सम्बन्धमा") == 0


def test_dates_nepali_and_latin_digits():
    assert dates("मिति २०८३/०८/२० गते र 2083-8-5") == {"2083-08-20", "2083-08-05"}
    assert dates("२०८३.०८.२०") == {"2083-08-20"}
    assert date_recall("मिति: २०८३/०८/२० गते", "मिति: RORR/06/95 गते") == (0, 1)
    assert date_recall("मिति: २०८३/०८/२० गते", "मिति २०८३/०८/२० गते") == (1, 1)


def test_surya_blocks_to_text():
    blocks = [
        SimpleNamespace(html="<h1>काठमाडौं महानगरपालिका</h1>", confidence=0.9),
        SimpleNamespace(html="<p>नतिजा प्रकाशन<br/>मिति: २०८३/०८/२०</p>", confidence=None),
        SimpleNamespace(html="<table><tr><td>पद</td><td>गणक</td></tr></table>", confidence=0.7),
        SimpleNamespace(html="", confidence=0.1),
    ]
    text, conf = blocks_to_text(blocks)
    assert "काठमाडौं महानगरपालिका" in text
    assert "नतिजा प्रकाशन\nमिति: २०८३/०८/२०" in text
    assert "पद | गणक" in text
    assert round(conf) == 57  # mean of 90, 70, 10
    assert html_to_text("a &amp; b") == "a & b"
