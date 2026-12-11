"""Text extraction for KMC attachments.

* PDF  -> use the text layer if it is real Unicode Nepali; if the layer is
          mis-encoded (legacy fonts such as Preeti/Kantipur, or a broken
          ToUnicode map giving "महानगरपाǓलका", "काय[पाǓलका") render the pages
          and OCR them instead.
* JPG/PNG -> Tesseract (Nepali model, tessdata_best recommended) after
          grayscale / upscale / denoise / Otsu binarisation.
* DOCX -> python-docx (paragraphs + tables).

Light enough for a 4 GB machine: pages are rendered and OCR'd one at a time.
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

import pymupdf as fitz
import pytesseract
from PIL import Image, ImageFilter, ImageOps

from .config import settings
from .db import connect

log = logging.getLogger(__name__)

if settings.tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

DEVANAGARI = re.compile(r"[\u0900-\u097f]")
# Characters that never belong in Nepali/English notices but show up when a PDF
# font's glyph->Unicode map is broken (Latin-1 supplement / Latin Extended / IPA).
MOJIBAKE = re.compile(r"[\u00c0-\u02af]")
BRACKET_IN_WORD = re.compile(r"[\u0900-\u097f][\[\]]|[\[\]][\u0900-\u097f]")
LATIN_WORD = re.compile(r"^[A-Za-z]{1,2}$")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


# ---------------------------------------------------------------- PDF text checks
def is_broken_text(text: str) -> bool:
    """True if a PDF text layer is mis-encoded and should be OCR'd instead."""
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 20:
        return False
    deva = sum(1 for c in letters if DEVANAGARI.match(c))
    moji = len(MOJIBAKE.findall(text))
    brackets = len(BRACKET_IN_WORD.findall(text))
    if deva:
        # Real Nepali text has essentially none of these.
        if moji >= 3 and moji / len(letters) > 0.002:
            return True
        if brackets >= 3:
            return True
        return False
    return looks_like_preeti(text)


def looks_like_preeti(text: str) -> bool:
    """Legacy-font Nepali (Preeti etc.) is Latin gibberish full of symbols."""
    if DEVANAGARI.search(text):
        return False
    words = re.findall(r"\S+", text)
    if len(words) < 10:
        return False
    odd = sum(1 for w in words if re.search(r"[{}|\]\[\;'\"]|[a-z][A-Z]{1}[a-z]", w))
    return odd / len(words) > 0.25


# ---------------------------------------------------------------- image OCR
def otsu_threshold(img: Image.Image) -> int:
    hist = img.histogram()[:256]
    total = sum(hist)
    sum_all = sum(i * h for i, h in enumerate(hist))
    sum_b = w_b = 0
    best, thresh = 0.0, 127
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b, m_f = sum_b / w_b, (sum_all - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
        if between > best:
            best, thresh = between, t
    return thresh


def preprocess(img: Image.Image) -> Image.Image:
    """Grayscale -> upscale small scans (~2x) -> denoise -> contrast -> Otsu binarise."""
    img = ImageOps.exif_transpose(img).convert("L")
    if img.width < 2000:  # KMC scans are ~1131 px wide (~135 DPI on A4)
        scale = min(2.5, 2400 / img.width)
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    img = img.filter(ImageFilter.MedianFilter(3))
    img = ImageOps.autocontrast(img, cutoff=1)
    t = otsu_threshold(img)
    return img.point(lambda p: 255 if p > t else 0, mode="1").convert("L")


def tesseract_config() -> str:
    cfg = "--oem 1 --psm 3 --dpi 300 -c preserve_interword_spaces=1"
    d = Path(settings.tessdata_dir) if settings.tessdata_dir else None
    if d is not None:
        missing = [l for l in settings.ocr_langs.split("+") if not (d / f"{l}.traineddata").exists()]
        if missing:
            _warn_once(f"TESSDATA_DIR={d} lacks {missing}; using system tessdata "
                       "(run scripts/install_tessdata_best.sh for better accuracy)")
        else:
            cfg += f' --tessdata-dir "{d.resolve()}"'
    return cfg


_warned: set[str] = set()


def _warn_once(msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        log.warning(msg)


def ocr_image(img: Image.Image) -> tuple[str, float]:
    """One tesseract pass; rebuild lines from word boxes and average confidence."""
    img = preprocess(img)
    data = pytesseract.image_to_data(
        img, lang=settings.ocr_langs, config=tesseract_config(), output_type=pytesseract.Output.DICT
    )
    lines: dict[tuple, list[str]] = {}
    confs: list[float] = []
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        c = float(data["conf"][i])
        if c >= 0:
            confs.append(c)
    text, prev_block = [], None
    for key in sorted(lines):
        if prev_block is not None and key[:2] != prev_block:
            text.append("")
        text.append(" ".join(lines[key]))
        prev_block = key[:2]
    return clean_ocr("\n".join(text)), (sum(confs) / len(confs) if confs else 0.0)


def clean_ocr(text: str) -> str:
    """Drop OCR noise: junk-only lines ("ae", "=f") and 1-2 letter Latin
    fragments inside Nepali lines ("we पाँ"). English words (Vehicle) stay."""
    # Tesseract often reads the danda (।) as a pipe after Devanagari text.
    # Between Nepali digits a pipe is a misread date slash: २०८३/०८|२० -> २०८३/०८/२०
    text = re.sub(r"(?<=[\u0966-\u096F])\s*[|\u0964]\s*(?=[\u0966-\u096F])", "/", text)
    text = re.sub(r"(?<=[\u0900-\u097F])\s*\|", "\u0964", text)
    out = []
    for line in clean_text(text).split("\n"):
        letters = [c for c in line if c.isalnum()]
        has_deva = bool(DEVANAGARI.search(line))
        if line.strip() and not has_deva and len(letters) <= 3:
            continue  # e.g. "ae", "=f", "|"
        if has_deva:
            deva = len(DEVANAGARI.findall(line))
            latin = len(re.findall(r"[A-Za-z]", line))
            if deva / (deva + latin) >= 0.5:
                line = " ".join(w for w in line.split(" ") if not LATIN_WORD.match(w))
                line = re.sub(r"(?<=\s)[=~_^`]+(?=\s)|^[=~_^`]+\s*", "", line)
        out.append(line.strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# ---------------------------------------------------------------- file types
# ---------------------------------------------------------------- legacy Nepali fonts
# PDF font name (subset prefix stripped, lowercased) -> npttf2utf map name
LEGACY_FONTS = {
    "preeti": "Preeti", "kantipur": "Kantipur", "sagarmatha": "Sagarmatha",
    "pcs nepali": "PCS NEPALI", "pcsnepali": "PCS NEPALI", "himali": "FONTASY_HIMALI_TT",
}


def legacy_font(fontname: str) -> str | None:
    name = fontname.split("+", 1)[-1].lower().replace("-", " ").replace("_", " ")
    for key, mapping in LEGACY_FONTS.items():
        if key in name:
            return mapping
    return None


@lru_cache(maxsize=1)
def _font_mapper():
    import os
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # npttf2utf has harmless escape-sequence warnings
        import npttf2utf
        from npttf2utf import FontMapper
    return FontMapper(os.path.join(os.path.dirname(npttf2utf.__file__), "map.json"))


def legacy_to_unicode(text: str, font: str = "Preeti") -> str:
    """Convert Preeti/Kantipur/... encoded text to Unicode Devanagari (npttf2utf, GPL-3.0)."""
    return _font_mapper().map_to_unicode(text, from_font=font)


def pdf_text(doc) -> tuple[str, str]:
    """Text layer of a PDF, converting legacy-font spans span by span.

    Mixed documents (Preeti body, Kalimati/Unicode headings) are common in
    Nepali law PDFs, so only the spans set in a legacy font are converted.
    Returns (text, method) with method "pdf-preeti" if anything was converted.
    """
    lines, converted = [], False
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                parts = []
                for span in line["spans"]:
                    t = span["text"]
                    font = legacy_font(span.get("font", ""))
                    if font and t.strip():
                        t = legacy_to_unicode(t, font)
                        converted = True
                    parts.append(t)
                lines.append("".join(parts))
            lines.append("")
    # Fonts embedded under generic names: fall back to a per-line heuristic
    if not converted:
        for i, line in enumerate(lines):
            if line_looks_preeti(line):
                lines[i] = legacy_to_unicode(line)
                converted = True
    text = "\n".join(lines).strip()
    return text, ("pdf-preeti" if converted else "pdf-text")


PREETI_MARKS = re.compile(r"[{}\]\\|;@#)(*&^%$!+=/\[`~]")


def line_looks_preeti(line: str) -> bool:
    """A line of Preeti-encoded Nepali: no Devanagari, Latin 'words' full of
    symbols that Preeti uses for vowel signs and digits (}, ], /, @, ) ...)."""
    if DEVANAGARI.search(line):
        return False
    words = [w for w in line.split() if any(c.isalpha() for c in w)]
    if len(words) < 2:
        return False
    odd = sum(1 for w in words if PREETI_MARKS.search(w) or re.search(r"[a-z][A-Z]|[a-z]f[a-z]", w))
    return odd / len(words) >= 0.5


# ---------------------------------------------------------------- file types
def extract_pdf(path: Path, ocr=None) -> tuple[str, str, float | None]:
    ocr = ocr or ocr_image
    with fitz.open(path) as doc:
        text, method = pdf_text(doc)
        if len(text) > 100 and not is_broken_text(text):
            return clean_text(text), method, None
        if text:
            log.info("%s: text layer looks broken, OCR'ing pages instead", path.name)
        parts, confs = [], []
        for i, page in enumerate(doc):
            if i >= settings.ocr_max_pages:
                log.warning("%s: OCR stopped at %d pages (OCR_MAX_PAGES)", path.name, i)
                break
            pix = page.get_pixmap(dpi=300, colorspace=fitz.csGRAY)
            img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            del pix
            t, c = ocr(img)
            parts.append(t)
            confs.append(c)
    return "\n\n".join(parts), "ocr", (sum(confs) / len(confs) if confs else None)


def extract_docx(path: Path) -> tuple[str, str, float | None]:
    import docx  # python-docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return clean_text("\n".join(parts)), "docx", None


class Unsupported(Exception):
    pass


def extract_file(path: Path, ocr=None) -> tuple[str, str, float | None]:
    """ocr: an engine from engines.get_engine(); defaults to Tesseract."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path, ocr)
    if ext in IMAGE_EXTS:
        with Image.open(path) as img:
            text, conf = (ocr or ocr_image)(img)
        return text, "ocr", conf
    if ext == ".docx":
        return extract_docx(path)
    raise Unsupported(ext)


def clean_text(text: str) -> str:
    text = text.replace("\u200c", "").replace("\u200d", "")  # zero-width joiners
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------- DB runner
def ensure_local(local_path: str | None, file_url: str, http=None) -> Path:
    """Return a local copy of an attachment. On the Nitro worker the server's
    file paths don't exist, so the file is fetched (politely) from KMC."""
    if local_path and Path(local_path).exists():
        return Path(local_path)
    from .scraper import PoliteClient, download

    path, _ = download(http or PoliteClient(), file_url)
    return path


def process_attachment(conn, att_id: int, notice_id: int, local_path: str | None, file_url: str,
                       engine: str, redo: bool = False, http=None) -> str:
    """Extract one attachment and write the result back (commits)."""
    from .engines import get_engine

    try:
        path = ensure_local(local_path, file_url, http)
        text, method, conf = extract_file(path, get_engine(engine))
    except Unsupported as e:
        text, method, conf = None, "unsupported", None
        log.info("skip %s (unsupported type %s)", file_url, e)
    except Exception as e:
        text, method, conf = None, f"failed: {type(e).__name__}", None
        log.error("extract %s: %s", file_url, e)
    conn.execute(
        """UPDATE attachments SET text = %s, text_method = %s, ocr_conf = %s,
               ocr_engine = %s, extracted_at = now(), claimed_by = NULL, claimed_at = NULL
           WHERE id = %s""",
        (text, method, conf, engine if method == "ocr" else None, att_id),
    )
    if redo:
        conn.execute("DELETE FROM chunks WHERE notice_id = %s", (notice_id,))
    conn.commit()
    log.info("extracted %s (%s/%s, conf=%s, %d chars)", file_url.rsplit("/", 1)[-1], method, engine,
             None if conf is None else round(conf, 1), len(text or ""))
    return method


def run(limit: int | None = None, redo: bool = False, only_method: str | None = None,
        below_conf: float | None = None, engine: str | None = None) -> int:
    """Extract text for attachments in one batch (see worker.py for the loop).

    Failures and unsupported types (.doc, .xls ...) are recorded with
    extracted_at set, so they never block embedding of their notice.
    With redo=True already-processed files are done again and the chunks of
    their notices are deleted so `embed` re-embeds them.
    """
    engine = engine or settings.ocr_engine
    where = ["(local_path IS NOT NULL OR file_url IS NOT NULL)"]
    params: list = []
    if redo:
        if only_method == "failed":
            where.append("text_method LIKE 'failed%%'")
        elif only_method:
            where.append("text_method = %s")
            params.append(only_method)
        if below_conf is not None:
            where.append("ocr_conf < %s")
            params.append(below_conf)
    else:
        where.append("extracted_at IS NULL")
        # leave files a worker is busy with alone (claims expire after 30 min)
        where.append("(claimed_at IS NULL OR claimed_at < now() - interval '30 minutes')")
    sql = (f"SELECT id, notice_id, local_path, file_url FROM attachments "
           f"WHERE {' AND '.join(where)} ORDER BY id")
    if limit:
        sql += f" LIMIT {int(limit)}"

    done = 0
    with connect() as conn:
        rows = conn.execute(sql, params).fetchall()
        log.info("%d files to extract with %s", len(rows), engine)
        for att_id, notice_id, local_path, file_url in rows:
            process_attachment(conn, att_id, notice_id, local_path, file_url, engine, redo=redo)
            done += 1
    return done
