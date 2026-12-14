"""Query embeddings on the always-on server.

Documents are embedded on the Nitro with bge-m3 (sentence-transformers).
Questions must be embedded with the *same* model when they are asked, and the
Nitro isn't always on, so the server does it. To fit a 4 GB Celeron it uses
the int8 ONNX export of bge-m3 (Xenova/bge-m3, ~570 MB) with onnxruntime and
tokenizers: no PyTorch. Dense bge-m3 = CLS token, L2-normalised.

QUERY_EMBEDDER:
  onnx  (default on the server)  int8 ONNX model from QUERY_ONNX_DIR
  st                              sentence-transformers EMBED_MODEL (Nitro / dev)
  off                             no vectors; search is keyword-only
If the model can't load, search falls back to keyword-only and says so.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import settings

log = logging.getLogger(__name__)

ONNX_REPO = "Xenova/bge-m3"
ONNX_FILES = ["onnx/model_int8.onnx", "tokenizer.json"]


def mode() -> str:
    return os.getenv("QUERY_EMBEDDER", "onnx")


def onnx_dir() -> Path:
    return Path(os.getenv("QUERY_ONNX_DIR", "models/bge-m3-onnx"))


def download_onnx() -> Path:
    from huggingface_hub import hf_hub_download

    d = onnx_dir()
    for f in ONNX_FILES:
        hf_hub_download(ONNX_REPO, f, local_dir=d)
    log.info("downloaded %s to %s", ONNX_REPO, d)
    return d


class OnnxQueryEncoder:
    def __init__(self, model_dir: Path) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.getenv("QUERY_THREADS", "2"))  # Celeron N3350: 2 cores
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_dir / "onnx" / "model_int8.onnx"), so,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=512)

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:  # queries are short; one at a time keeps memory flat
            enc = self.tok.encode(t)
            feed = {"input_ids": np.array([enc.ids], dtype=np.int64),
                    "attention_mask": np.array([enc.attention_mask], dtype=np.int64)}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
            hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            v = hidden[0, 0, :].astype(np.float32)
            out.append(v / (np.linalg.norm(v) or 1.0))
        return np.stack(out)


@lru_cache(maxsize=1)
def _encoder():
    m = mode()
    if m == "off":
        return None
    if m == "st":
        from .embed import encode

        return encode
    if m == "onnx":
        d = onnx_dir()
        if not (d / "onnx" / "model_int8.onnx").exists():
            log.warning("no ONNX query model in %s (run `kmc-rag query-model download`); keyword search only", d)
            return None
        if not _probe_ok():
            return None
        return OnnxQueryEncoder(d)
    raise ValueError(f"QUERY_EMBEDDER={m!r}: use onnx, st or off")


def _probe_ok() -> bool:
    """Load the model once in a child process first: on CPUs without the
    instructions a wheel was built for, onnxruntime can die with SIGILL, which
    would take the MCP service down with it."""
    code = ("import sys; sys.path.insert(0, %r); from kmc_rag.query_embed import OnnxQueryEncoder;"
            "from pathlib import Path; OnnxQueryEncoder(Path(%r))(['test'])") % (
        str(Path(__file__).resolve().parent.parent), str(onnx_dir().resolve()))
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=600)
    except subprocess.TimeoutExpired:
        log.error("ONNX query model probe timed out; keyword search only")
        return False
    if r.returncode != 0:
        log.error("ONNX query model failed to load (exit %s): %s; keyword search only",
                  r.returncode, r.stderr.decode(errors="replace")[-500:])
        return False
    return True


def encode_query(text: str) -> np.ndarray | None:
    """Vector for a question, or None if vectors are unavailable (keyword-only search)."""
    try:
        enc = _encoder()
    except Exception as e:  # never let search die because of the embedder
        log.error("query embedder unavailable: %s", e)
        return None
    return None if enc is None else _vector(text)


@lru_cache(maxsize=256)
def _vector(text: str) -> np.ndarray:
    """Cached: /ask runs an in-force and a superseded search for the same question, and callers
    repeat questions. On the Celeron one embedding costs about a second."""
    v = _encoder()([text])[0]
    v.setflags(write=False)
    return v


def bench(n: int = 5) -> dict:
    """RAM and latency of the query embedder on this machine."""
    import resource

    t0 = time.time()
    enc = _encoder()
    load = time.time() - t0
    if enc is None:
        return {"mode": mode(), "loaded": False}
    qs = ["साइनबोर्डको अधिकतम आकार कति हो?", "business tax renewal deadline",
          "पसल दर्ता गर्न के के कागजात चाहिन्छ", "footpath use rules for shops", "घरबहाल कर"]
    times = []
    for q in (qs * n)[:n]:
        t = time.time()
        enc([q])
        times.append(time.time() - t)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return {"mode": mode(), "load_seconds": round(load, 1), "query_seconds_median": round(sorted(times)[len(times) // 2], 2),
            "peak_rss_mb": round(rss_mb)}


def check_against_st(texts: list[str] | None = None) -> list[float]:
    """Cosine between the server's int8 ONNX query vectors and the fp32
    sentence-transformers vectors used for documents (run on the Nitro)."""
    from .embed import encode

    texts = texts or ["काठमाडौँ महानगरपालिका व्यवसाय कर उपनियम", "signboard size limit in Kathmandu",
                      "घरबहाल कर कति प्रतिशत लाग्छ?"]
    a = OnnxQueryEncoder(onnx_dir())(texts)
    b = encode(texts)
    return [round(float(x @ y), 4) for x, y in zip(a, b)]
