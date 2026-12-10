"""Text extraction: PDF text layer when present, otherwise Nepali OCR.

Most KMC notices are scanned JPG/PNG letters, so OCR is the main path.
Tesseract with the `nep` traineddata gives Unicode Devanagari directly, so
legacy-font (Preeti) conversion is only needed for PDFs whose text layer is
in a legacy font (see looks_like_preeti).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pymupdf as fitz
import pytesseract
from PIL import Image, ImageOps

from .config import settings
from .db import connect

log = logging.getLogger(__name__)

if settings.tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def preprocess(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("L")
    # Upscale small scans; tesseract likes ~300 DPI text height.
    if img.width < 1800:
        scale = 1800 / img.width
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    return ImageOps.autocontrast(img)


def ocr_image(img: Image.Image) -> tuple[str, float]:
    """One tesseract pass; rebuild lines from word boxes and average confidence."""
    img = preprocess(img)
    data = pytesseract.image_to_data(
        img, lang=settings.ocr_langs, config="--psm 3", output_type=pytesseract.Output.DICT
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
    return clean_text("\n".join(text)), (sum(confs) / len(confs) if confs else 0.0)


def looks_like_preeti(text: str) -> bool:
    """Legacy-font text shows up as Latin gibberish with no Devanagari."""
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and not DEVANAGARI.search(text) and sum(c in "{}|]\\[" for c in text) > 5


def extract_pdf(path: Path) -> tuple[str, str, float | None]:
    doc = fitz.open(path)
    text = "\n".join(page.get_text() for page in doc).strip()
    if len(text) > 100 and not looks_like_preeti(text):
        return clean_text(text), "pdf-text", None
    # Scanned PDF (or legacy font): rasterise and OCR every page.
    parts, confs = [], []
    for page in doc:
        pix = page.get_pixmap(dpi=300)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        t, c = ocr_image(img)
        parts.append(t)
        confs.append(c)
    return "\n\n".join(parts), "ocr", (sum(confs) / len(confs) if confs else None)


def extract_file(path: Path) -> tuple[str, str, float | None]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path)
    if ext in {".jpg", ".jpeg", ".png", ".webp"}:
        with Image.open(path) as img:
            text, conf = ocr_image(img)
        return text, "ocr", conf
    raise ValueError(f"unsupported file type: {ext}")


def clean_text(text: str) -> str:
    text = text.replace("‌", "").replace("‍", "")  # zero-width joiners
    # Tesseract often reads the danda (।) as a pipe after Devanagari text.
    text = re.sub(r"(?<=[ऀ-ॿ])\s*\|", "।", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def run(limit: int | None = None) -> int:
    done = 0
    with connect() as conn:
        rows = conn.execute(
            """SELECT id, local_path FROM attachments
               WHERE local_path IS NOT NULL AND extracted_at IS NULL
               ORDER BY id""" + (" LIMIT %s" % int(limit) if limit else "")
        ).fetchall()
        for att_id, local_path in rows:
            try:
                text, method, conf = extract_file(Path(local_path))
            except Exception as e:
                log.error("extract %s: %s", local_path, e)
                continue
            conn.execute(
                """UPDATE attachments SET text = %s, text_method = %s, ocr_conf = %s,
                       extracted_at = now() WHERE id = %s""",
                (text, method, conf, att_id),
            )
            conn.commit()
            done += 1
            log.info("extracted %s (%s, conf=%s, %d chars)", local_path, method, conf, len(text))
    return done
