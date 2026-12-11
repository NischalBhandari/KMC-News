from datetime import timedelta
from pathlib import Path

from kmc_rag.chunking import chunk_text
from kmc_rag.parse import parse_detail, parse_last_page, parse_listing

FIX = Path(__file__).parent / "fixtures"


def test_listing_cards_skip_ticker_and_read_metadata():
    html = (FIX / "listing_page1.html").read_text(encoding="utf-8")
    stubs = parse_listing(html)
    assert len(stubs) == 3
    first = stubs[0]
    assert first.url.startswith("https://kathmandu.gov.np/np/notices/regarding-the-development")
    assert first.title_ne.startswith("बाल संरक्षण")
    assert first.date_bs == "२३ मंसिर २०८३"
    assert first.office == "शिक्षा-विभाग"
    assert first.office_url == "https://kathmandu.gov.np/np/departments/education"
    assert stubs[1].office == "वडा नं. ३१"
    assert "  " not in stubs[1].title_ne


def test_last_page():
    assert parse_last_page((FIX / "listing_page1.html").read_text(encoding="utf-8")) == 178


def test_detail_files_and_date():
    d = parse_detail((FIX / "detail.html").read_text(encoding="utf-8"))
    assert d.title_ne.startswith("फिल्ड कोर्डिनेटर")
    assert d.published_at.year == 2026 and d.published_at.utcoffset() == timedelta(hours=5, minutes=45)
    assert d.files == [
        "https://files.kathmandu.gov.np/uploads/medias/2026/12/bd772fe4ef0c4fe090455fa4e2a5d479.jpg",
        "https://files.kathmandu.gov.np/uploads/medias/2026/12/3cf0c9134fdd440692decffbd03c9be9.jpg",
        "https://files.kathmandu.gov.np/uploads/medias/2024/11/0a1b2c3d4e5f.pdf",
        "https://files.kathmandu.gov.np/uploads/law/2020/05/व्यवसाय%20कर%20उपनियम.pdf",
        "https://files.kathmandu.gov.np/uploads/law/2021/02/%E0%A4%AA%E0%A4%B0.pdf",
        "https://files.kathmandu.gov.np/uploads/medias/2026/12/d55bf11d1e024c088679411c12e3b085.jpg",
    ]


def test_chunking_nepali():
    text = "काठमाडौं महानगरपालिकाले सूचना जारी गरेको छ। " * 80
    chunks = chunk_text(text, max_chars=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 560 for c in chunks)
    assert chunk_text("") == []
