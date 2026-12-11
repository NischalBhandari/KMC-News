"""OCR evaluation: character error rate (CER) + date recall vs hand-typed truth.

Workflow
  1. kmc-rag eval sample --n 15     picks scans across the confidence range and
                                    writes eval/samples/<id>.gt.txt (+ .json)
  2. open each image (eval/samples/<id>.jpg) next to its .gt.txt, correct the
     text so it matches the notice exactly, then delete the "# TODO" first line
  3. kmc-rag eval run --engine tesseract   (or surya / db)
     -> per-sample CER, date recall, overall scores; CSV in eval/results/

Pre-filled ground truth is much faster to make, but if you only skim it the
score will be biased toward Tesseract. Use --blank to type from scratch.
"""
from __future__ import annotations

import csv
import difflib
import json
import re
import time
import unicodedata
from pathlib import Path

from rapidfuzz.distance import Levenshtein

EVAL_DIR = Path("eval")
SAMPLES = EVAL_DIR / "samples"
RESULTS = EVAL_DIR / "results"
TODO = "# TODO"
NEP_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
DATE_RE = re.compile(r"(\d{4})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{1,2})")


# ---------------------------------------------------------------- metrics
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("‌", "").replace("‍", "")
    return re.sub(r"\s+", " ", text).strip()


def cer(ref: str, hyp: str) -> float:
    ref, hyp = normalize(ref), normalize(hyp)
    if not ref:
        return 0.0 if not hyp else 1.0
    return Levenshtein.distance(ref, hyp) / len(ref)


def dates(text: str) -> set[str]:
    """Dates like २०८३/०८/२०, 2083-8-20, २०८३.०८.२० normalised to 2083-08-20."""
    t = normalize(text).translate(NEP_DIGITS)
    return {f"{y}-{int(m):02d}-{int(d):02d}" for y, m, d in DATE_RE.findall(t)}


def date_recall(ref: str, hyp: str) -> tuple[int, int]:
    want = dates(ref)
    return len(want & dates(hyp)), len(want)


# ---------------------------------------------------------------- sample
def sample(n: int = 15, blank: bool = False) -> None:
    from .db import connect
    from .extract import IMAGE_EXTS, ensure_local

    SAMPLES.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        rows = conn.execute(
            """SELECT a.id, a.file_url, a.local_path, a.text, a.ocr_conf, n.url, n.title_ne
               FROM attachments a JOIN notices n ON n.id = a.notice_id
               WHERE a.text_method = 'ocr' AND a.ocr_conf IS NOT NULL
               ORDER BY a.ocr_conf"""
        ).fetchall()
    rows = [r for r in rows if Path(r[1]).suffix.lower() in IMAGE_EXTS]
    if not rows:
        print("no OCR'd images in the database yet")
        return
    # spread across the confidence range: worst, best and everything between
    step = max(1, len(rows) / n)
    picked = [rows[min(len(rows) - 1, int(i * step))] for i in range(min(n, len(rows)))]
    new = 0
    for att_id, file_url, local_path, text, conf, notice_url, title in picked:
        img = SAMPLES / f"{att_id}{Path(file_url).suffix.lower()}"
        gt = SAMPLES / f"{att_id}.gt.txt"
        if not img.exists():
            img.write_bytes(ensure_local(local_path, file_url).read_bytes())
        (SAMPLES / f"{att_id}.json").write_text(json.dumps(
            {"attachment_id": att_id, "file_url": file_url, "notice_url": notice_url,
             "title": title, "ocr_conf_at_sampling": conf}, ensure_ascii=False, indent=2), encoding="utf-8")
        if gt.exists():
            continue  # never overwrite your corrections
        body = "" if blank else (text or "")
        gt.write_text(f"{TODO} correct this text to match {img.name} exactly, then delete this line\n{body}",
                      encoding="utf-8")
        new += 1
    print(f"{len(picked)} samples in {SAMPLES}/ ({new} new ground-truth files to correct)")


# ---------------------------------------------------------------- run
def load_truth() -> list[tuple[int, Path, str, dict]]:
    out = []
    for gt in sorted(SAMPLES.glob("*.gt.txt")):
        text = gt.read_text(encoding="utf-8")
        if text.startswith(TODO) or not text.strip():
            continue
        att_id = int(gt.name.split(".")[0])
        meta = json.loads((SAMPLES / f"{att_id}.json").read_text(encoding="utf-8"))
        img = next((p for p in SAMPLES.glob(f"{att_id}.*") if p.suffix not in (".txt", ".json")), None)
        if img is None:  # images are not in git: fetch again from KMC
            from .extract import ensure_local

            img = SAMPLES / f"{att_id}{Path(meta['file_url']).suffix.lower()}"
            img.write_bytes(ensure_local(None, meta["file_url"]).read_bytes())
        out.append((att_id, img, text, meta))
    return out


def run(engine: str = "tesseract", show: bool = False) -> dict:
    truth = load_truth()
    pending = sum(1 for p in SAMPLES.glob("*.gt.txt") if p.read_text(encoding="utf-8").startswith(TODO))
    if not truth:
        print(f"no corrected ground truth yet ({pending} files still start with '{TODO}')")
        return {}
    if engine == "db":
        from .db import connect

        with connect() as conn:
            stored = dict(conn.execute("SELECT id, text FROM attachments WHERE id = ANY(%s)",
                                       ([t[0] for t in truth],)).fetchall())
        hyp_of = lambda att_id, img: (stored.get(att_id) or "", None)  # noqa: E731
    else:
        from .engines import get_engine
        from .extract import extract_file

        ocr = get_engine(engine)
        hyp_of = lambda att_id, img: extract_file(img, ocr)[0::2]  # noqa: E731

    RESULTS.mkdir(parents=True, exist_ok=True)
    rows, tot_err, tot_len, d_hit, d_all = [], 0, 0, 0, 0
    print(f"{'id':>6} {'CER':>6} {'dates':>6} {'conf':>5} {'sec':>5}  title")
    for att_id, img, ref, meta in truth:
        t0 = time.time()
        hyp, conf = hyp_of(att_id, img)
        secs = time.time() - t0
        c = cer(ref, hyp)
        hit, want = date_recall(ref, hyp)
        n_ref = len(normalize(ref))
        tot_err += c * n_ref
        tot_len += n_ref
        d_hit += hit
        d_all += want
        rows.append({"attachment_id": att_id, "engine": engine, "cer": round(c, 4),
                     "dates_found": hit, "dates_total": want,
                     "conf": None if conf is None else round(conf, 1), "seconds": round(secs, 1),
                     "title": meta.get("title", "")})
        print(f"{att_id:>6} {c:>6.1%} {hit:>3}/{want:<2} {'' if conf is None else round(conf):>5} "
              f"{secs:>5.1f}  {meta.get('title', '')[:50]}")
        if show:
            for line in difflib.unified_diff(ref.splitlines(), hyp.splitlines(), "truth", engine, lineterm="", n=0):
                print("      " + line)
    summary = {"engine": engine, "samples": len(rows), "cer": round(tot_err / tot_len, 4) if tot_len else None,
               "date_recall": round(d_hit / d_all, 3) if d_all else None, "pending_ground_truth": pending}
    out = RESULTS / f"{engine}-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{engine}: CER {summary['cer']:.1%} over {len(rows)} samples (length-weighted), "
          f"dates {d_hit}/{d_all} found. Saved {out}")
    return summary
