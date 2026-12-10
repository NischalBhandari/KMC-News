from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from kmc_rag import extract
from kmc_rag.extract import clean_ocr, extract_file, is_broken_text, preprocess

# Real text-layer output from a KMC budget PDF with a broken font map
BROKEN = """काठमाडɋ महानगरपाǓलका
नगर काय[पाǓलकाको काया[लय
काठमाडɋ Üलाजा, कमलादȣ, काठमाडɊ, बागमती Ĥदेश
आǓथ[क वष[ २०८3/०८4 को काठमाडɊ महानगरपाǓलकाको बजेट तथा कार्यक्रम"""

GOOD = """काठमाडौँ महानगरपालिका वायु गुणस्तर व्यवस्थापन कार्ययोजना, २०८३
वायु प्रदुषणका कारण जनस्वास्थ्यमा पर्ने गरेको तथा पर्नसक्ने प्रतिकुल असरलाई न्यूनीकरण गर्न
[क] सडक धुलो नियन्त्रण, (ख) फोहोर व्यवस्थापन। Ref: KMC/2083"""

ENGLISH = "Invitation for Electronic Bids. Kathmandu Metropolitan City invites sealed bids " * 3


def test_broken_pdf_text_detected():
    assert is_broken_text(BROKEN)


def test_good_nepali_and_english_not_flagged():
    assert not is_broken_text(GOOD)
    assert not is_broken_text(ENGLISH)


def test_preeti_detected():
    preeti = "sf7df8f}+ dxfgu/kflnsf gu/ sfo{kflnsfsf] sfof{no ;cg'sn ePsf] \\ ljifo{ " * 3
    assert is_broken_text(preeti)


def test_clean_ocr_drops_junk_keeps_words():
    raw = "नतिजा प्रकाशन\nwe पाँ\nae\n=f\nपदः:- Vehicle Supervisor = सेवा/समूहः-प्रशासन"
    out = clean_ocr(raw).split("\n")
    assert out[0] == "नतिजा प्रकाशन"
    assert out[1] == "पाँ"
    assert "ae" not in out and "=f" not in out
    assert "Vehicle Supervisor" in out[-1]


def test_clean_ocr_keeps_english_lines():
    assert clean_ocr("Invitation for Bids\nNo. 12") == "Invitation for Bids\nNo. 12"


def test_preprocess_upscales_and_binarises():
    img = Image.new("RGB", (1131, 400), (200, 200, 200))
    out = preprocess(img)
    assert out.width >= 2000
    assert {c for _, c in out.getcolors()} <= {0, 255}


def test_broken_pdf_falls_back_to_ocr(tmp_path, monkeypatch):
    font = Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf")
    if not font.exists():
        pytest.skip("Devanagari font not installed")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_font(fontname="deva", fontfile=str(font))
    page.insert_text((50, 80), BROKEN * 2, fontname="deva", fontsize=11)
    p = tmp_path / "broken.pdf"
    doc.save(p)
    monkeypatch.setattr(extract, "ocr_image", lambda img: ("OCR TEXT", 80.0))
    text, method, conf = extract_file(p)
    assert (text, method, conf) == ("OCR TEXT", "ocr", 80.0)


def test_docx(tmp_path):
    import docx

    d = docx.Document()
    d.add_paragraph("काठमाडौँ महानगरपालिका")
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text = "पद"
    t.cell(0, 1).text = "गणक"
    p = tmp_path / "n.docx"
    d.save(p)
    text, method, _ = extract_file(p)
    assert method == "docx"
    assert "काठमाडौँ महानगरपालिका" in text and "पद | गणक" in text


def test_unsupported(tmp_path):
    p = tmp_path / "x.doc"
    p.write_bytes(b"\xd0\xcf")
    with pytest.raises(extract.Unsupported):
        extract_file(p)


def test_clean_ocr_fixes_danda_and_date_slash():
    assert clean_ocr("सम्बन्धमा |") == "सम्बन्धमा।"
    assert clean_ocr("मिति: २०८३/०८|२० गते") == "मिति: २०८३/०८/२० गते"


def test_tessdata_dir_fallback(tmp_path, monkeypatch):
    from dataclasses import replace

    from kmc_rag import config

    monkeypatch.setattr(extract, "settings", replace(config.settings, tessdata_dir=str(tmp_path), ocr_langs="nep"))
    assert "--tessdata-dir" not in extract.tesseract_config()
    (tmp_path / "nep.traineddata").write_bytes(b"x")
    assert "--tessdata-dir" in extract.tesseract_config()
