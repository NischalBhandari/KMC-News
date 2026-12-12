"""Second-stage reranking of search candidates.

Two layers, chosen by RERANKER:

  heuristic (default)  No model, ~0 ms. Scores each candidate by text quality and
                       by how much of the question it actually contains, so
                       broken OCR table fragments (one or two words per line, split
                       words) that only matched on the vector side sink.
  onnx                 Heuristic + the bge-reranker-v2-m3 cross-encoder (int8 ONNX,
                       ~570 MB) on the top RERANK_TOP candidates. Export it on the
                       Nitro (`kmc-rag reranker export`) and copy it to the server.
                       If it is missing, fails to load, or is slower than
                       RERANK_BUDGET_MS, search falls back to the heuristic.
  off                  Plain fusion order.
"""
from __future__ import annotations

import logging
import math
import os
import re
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
DEVA = re.compile(r"[ऀ-ॿ]")
# a token starting with a vowel sign / virama / nukta is the tail of a word OCR split apart
BROKEN_TOKEN = re.compile(r"^[़ा-्ॢॣँ-ः]")
SUFFIXES = ("हरूलाई", "हरूको", "हरूमा", "हरू", "लाई", "बाट", "देखि", "सम्म", "को", "का", "की", "मा", "ले", "ना")
OCR_FACTOR = 0.9


def mode() -> str:
    return os.getenv("RERANKER", "heuristic")


def model_dir() -> Path:
    return Path(os.getenv("RERANK_ONNX_DIR", "models/bge-reranker-onnx"))


# ------------------------------------------------------------------ heuristic
def body(content: str) -> str:
    """Chunk text without the 'title | issuer' header and provision label."""
    return content.split("\n\n", 1)[1] if "\n\n" in content else content


def quality(text: str) -> float:
    """1.0 = running prose; low = OCR'd table/form debris.

    Fee schedules are tables too, so this only lowers the score; the
    query-coverage term below keeps relevant tables on top."""
    lines = [l.split() for l in text.splitlines() if l.strip()]
    if not lines:
        return 0.0
    short = sum(1 for l in lines if len(l) <= 2) / len(lines)
    toks = [t for l in lines for t in l if DEVA.search(t)]
    broken = sum(1 for t in toks if BROKEN_TOKEN.match(t)) / len(toks) if toks else 0.0
    q = 1.0 - 0.6 * max(0.0, short - 0.3) / 0.7 - 0.4 * min(1.0, broken * 8)
    return round(max(0.2, min(1.0, q)), 3)


def stem(tok: str) -> str:
    for s in SUFFIXES:
        if tok.endswith(s) and len(tok) - len(s) >= 2:
            return tok[: -len(s)]
    return tok


def coverage(query_tokens: list[str], text: str) -> float:
    """Share of the question's words (or their stems) found in the text."""
    if not query_tokens:
        return 0.0
    low = text.lower()
    flat = re.sub(r"\s+", "", low)  # OCR often breaks words across lines
    words = {f(w) for w in re.findall(r"[\w\u0900-\u097F]+", low) for f in (str, stem)}
    # short words ('कर') must match a whole word, longer ones may match inside (साइनबोर्डको)
    hits = sum(1 for t in query_tokens if (stem(t) in flat if len(stem(t)) > 2 else stem(t) in words))
    return hits / len(query_tokens)


def heuristic_score(fused: float, query_tokens: list[str], content: str, extract_method: str | None) -> tuple[float, dict]:
    b = body(content)
    q, cov = quality(b), coverage(query_tokens, b)
    score = fused * (0.4 + 0.6 * q) * (0.6 + 0.8 * cov)
    if extract_method and "ocr" in extract_method:
        score *= OCR_FACTOR
    return score, {"quality": q, "coverage": round(cov, 2)}


# ------------------------------------------------------------------ cross-encoder (optional)
class OnnxCrossEncoder:
    def __init__(self, d: Path, max_length: int = 384) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.getenv("QUERY_THREADS", "2"))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(d / "model_int8.onnx"), so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length=max_length, strategy="only_second")
        self.tok.no_padding()

    def __call__(self, query: str, docs: list[str]) -> list[float]:
        out = []
        for doc in docs:  # one pair at a time: flat memory on a 4 GB box
            enc = self.tok.encode(query, doc)
            feed = {"input_ids": np.array([enc.ids], dtype=np.int64),
                    "attention_mask": np.array([enc.attention_mask], dtype=np.int64)}
            logit = float(np.ravel(self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0])[0])
            out.append(1 / (1 + math.exp(-logit)))
        return out


_disabled = False


@lru_cache(maxsize=1)
def _cross_encoder():
    d = model_dir()
    if not (d / "model_int8.onnx").exists():
        log.warning("RERANKER=onnx but no model in %s (run `kmc-rag reranker export` on the Nitro and copy it); "
                    "using the heuristic reranker", d)
        return None
    code = ("import sys; sys.path.insert(0, %r); from kmc_rag.rerank import OnnxCrossEncoder;"
            "from pathlib import Path; OnnxCrossEncoder(Path(%r))('q', ['d'])") % (
        str(Path(__file__).resolve().parent.parent), str(d.resolve()))
    try:  # load once in a child first: a SIGILL must not take the MCP service down
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=600)
        if r.returncode != 0:
            log.error("reranker failed to load (exit %s): %s", r.returncode, r.stderr.decode(errors="replace")[-400:])
            return None
    except subprocess.TimeoutExpired:
        log.error("reranker probe timed out")
        return None
    return OnnxCrossEncoder(d)


def rerank(query: str, query_tokens: list[str], cands: list[dict]) -> list[dict]:
    """cands: dicts with 'fused', 'content', 'extract_method'. Adds 'score' and
    'rerank' details and returns them best first."""
    global _disabled
    m = mode()
    for c in cands:
        if m == "off":
            c["score"], c["rerank"] = c["fused"], None
        else:
            c["score"], c["rerank"] = heuristic_score(c["fused"], query_tokens, c["content"], c.get("extract_method"))
    cands.sort(key=lambda c: -c["score"])
    if m != "onnx" or _disabled:
        return cands
    ce = _cross_encoder()
    if ce is None:
        return cands
    top_n = int(os.getenv("RERANK_TOP", "8"))
    budget = float(os.getenv("RERANK_BUDGET_MS", "4000"))
    head, tail = cands[:top_n], cands[top_n:]
    t0 = time.time()
    try:
        probs = ce(query, [body(c["content"])[:2000] for c in head])
    except Exception as e:
        log.error("reranker failed: %s; heuristic order kept", e)
        return cands
    ms = (time.time() - t0) * 1000
    if ms > budget:
        # too slow for this machine: keep this answer, use the heuristic from now on
        _disabled = True
        log.warning("cross-encoder took %.0f ms for %d pairs (budget %.0f ms); disabled until restart", ms, len(head), budget)
    for c, p in zip(head, probs):
        c["rerank"] = {**(c["rerank"] or {}), "cross_encoder": round(p, 4)}
        q = (c["rerank"] or {}).get("quality", 1.0)
        c["score"] = p * (0.7 + 0.3 * q)
    head.sort(key=lambda c: -c["score"])
    floor = min((c["score"] for c in head), default=0)
    for c in tail:  # keep the un-reranked tail below the reranked head
        c["score"] = min(c["score"], floor * 0.99)
    return head + tail


# ------------------------------------------------------------------ setup helpers
def export(model: str = RERANK_MODEL) -> Path:
    """Export the cross-encoder to int8 ONNX. Run on the Nitro (needs torch +
    transformers from the `embed` extra and onnxruntime), then copy the folder
    to the server's RERANK_ONNX_DIR."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    d = model_dir()
    tmp = d / "fp32"
    tmp.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model)
    net = AutoModelForSequenceClassification.from_pretrained(model).eval()
    x = tok(["साइनबोर्ड"], ["परिचयपाटी राख्न अनुमति लिनुपर्नेछ"], return_tensors="pt")
    with torch.no_grad():
        torch.onnx.export(net, (x["input_ids"], x["attention_mask"]), str(tmp / "model.onnx"),
                          input_names=["input_ids", "attention_mask"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                                        "logits": {0: "b"}},
                          opset_version=17, dynamo=False)
    quantize_dynamic(str(tmp / "model.onnx"), str(d / "model_int8.onnx"), weight_type=QuantType.QInt8)
    tok.backend_tokenizer.save(str(d / "tokenizer.json"))
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    log.info("exported %s to %s", model, d)
    return d


def bench() -> dict:
    import resource

    qs = "साइनबोर्डको अधिकतम आकार कति हो?"
    docs = ["परिचयपाटी (Sign Board) ६ (छ) वर्ग फुटसम्म ५००"] * int(os.getenv("RERANK_TOP", "8"))
    t0 = time.time()
    ce = _cross_encoder()
    if ce is None:
        return {"loaded": False, "fallback": "heuristic"}
    load = time.time() - t0
    t = time.time()
    ce(qs, docs)
    ms = (time.time() - t) * 1000
    budget = float(os.getenv("RERANK_BUDGET_MS", "4000"))
    return {"loaded": True, "load_seconds": round(load, 1), "pairs": len(docs), "rerank_ms": round(ms),
            "budget_ms": budget, "verdict": "ok" if ms <= budget else "too slow: keep RERANKER=heuristic",
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
