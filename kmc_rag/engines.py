"""Pluggable OCR engines.  Each engine is a callable: PIL.Image -> (text, confidence 0-100).

* tesseract (default): CPU, light, fine for the 4 GB server.
* surya: Datalab's OCR VLM (689M params). Meant for the Nitro's GPU. Install
  with `pip install -e .[surya]`. Surya starts its own inference server on
  first use (vLLM in Docker on an NVIDIA GPU, or llama.cpp's llama-server);
  set SURYA_INFERENCE_URL to reuse one you started yourself.
"""
from __future__ import annotations

import html
import logging
import re
from functools import lru_cache
from typing import Callable

from PIL import Image

log = logging.getLogger(__name__)

OCRFn = Callable[[Image.Image], "tuple[str, float]"]
ENGINES = ("tesseract", "surya")


@lru_cache(maxsize=None)
def get_engine(name: str) -> OCRFn:
    if name == "tesseract":
        from .extract import ocr_image

        return ocr_image
    if name == "surya":
        return SuryaOCR()
    raise ValueError(f"unknown OCR engine {name!r}; choose from {ENGINES}")


_TAG_BREAK = re.compile(r"<\s*(br|/p|/div|/li|/tr|/h\d|/td|/th)\b[^>]*>", re.I)
_TAG = re.compile(r"<[^>]+>")


def html_to_text(s: str) -> str:
    s = _TAG_BREAK.sub(lambda m: " | " if m.group(1).lower() in ("/td", "/th") else "\n", s or "")
    return html.unescape(_TAG.sub("", s))


class SuryaOCR:
    def __init__(self) -> None:
        try:
            from surya import RecognitionPredictor, SuryaInferenceManager
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise RuntimeError("Surya is not installed: pip install -e .[surya]") from e
        log.info("starting Surya (first run downloads the model and starts its inference server)")
        self.manager = SuryaInferenceManager()
        self.predict = RecognitionPredictor(self.manager)

    def __call__(self, img: Image.Image) -> tuple[str, float]:
        from .extract import clean_ocr

        page = self.predict([img.convert("RGB")])[0]
        return blocks_to_text(getattr(page, "blocks", []) or [], clean_ocr)


def blocks_to_text(blocks, clean=lambda t: t) -> tuple[str, float]:
    texts, confs = [], []
    for b in blocks:
        raw = getattr(b, "html", None) or getattr(b, "text", "") or ""
        t = html_to_text(raw).strip()
        if t:
            texts.append(t)
        c = getattr(b, "confidence", None)
        if c is not None:
            confs.append(float(c) * (100 if float(c) <= 1 else 1))
    return clean("\n\n".join(texts)), (sum(confs) / len(confs) if confs else 0.0)
