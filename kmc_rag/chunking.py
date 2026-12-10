"""Sentence-aware chunking that works for Nepali (danda ।) and English."""
from __future__ import annotations

import re

SENT_SPLIT = re.compile(r"(?<=[।?!.])\s+|\n{2,}")


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    sents = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    chunks: list[str] = []
    cur = ""
    for s in sents:
        while len(s) > max_chars:  # very long OCR line without punctuation
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(s[:max_chars])
            s = s[max_chars - overlap:]
        if len(cur) + len(s) + 1 > max_chars and cur:
            chunks.append(cur)
            cur = cur[-overlap:] + " " + s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks
