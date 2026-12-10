from __future__ import annotations

import argparse
import json
import logging


def main() -> None:
    p = argparse.ArgumentParser(prog="kmc-rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db", help="create tables and the HNSW index")
    sp = sub.add_parser("scrape", help="fetch new notices and their files")
    sp.add_argument("--max-pages", type=int)
    sp.add_argument("--full", action="store_true", help="don't stop at the first fully-known page")
    ep = sub.add_parser("extract", help="PDF text / OCR for downloaded files")
    ep.add_argument("--limit", type=int)
    ep.add_argument("--redo", action="store_true",
                    help="re-extract files that were already processed (their notices get re-embedded)")
    ep.add_argument("--only-method", choices=["pdf-text", "ocr", "docx", "failed", "unsupported"],
                    help="with --redo: only re-extract files previously handled this way")
    ep.add_argument("--below-conf", type=float,
                    help="with --redo: only re-extract OCR results below this confidence")
    mp = sub.add_parser("embed", help="chunk + embed notices into pgvector")
    mp.add_argument("--min-conf", type=float, default=0.0, help="skip OCR text below this confidence")
    rp = sub.add_parser("run", help="scrape + extract + embed (for the daily schedule)")
    rp.add_argument("--max-pages", type=int)
    qp = sub.add_parser("search", help="semantic search")
    qp.add_argument("query")
    qp.add_argument("-k", type=int, default=5)
    qp.add_argument("--since-days", type=int)
    lp = sub.add_parser("latest", help="notices from the last N days")
    lp.add_argument("--days", type=int, default=1)
    a = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if a.cmd == "init-db":
        from .db import init_schema
        init_schema()
        print("schema ready")
    elif a.cmd == "scrape":
        from .scraper import scrape
        print(scrape(max_pages=a.max_pages, full=a.full))
    elif a.cmd == "extract":
        from .extract import run
        n = run(limit=a.limit, redo=a.redo, only_method=a.only_method, below_conf=a.below_conf)
        print(f"extracted {n} files")
    elif a.cmd == "embed":
        from .embed import run
        print(f"embedded {run(min_conf=a.min_conf)} notices")
    elif a.cmd == "run":
        from . import embed, extract
        from .scraper import scrape
        print(scrape(max_pages=a.max_pages))
        print(f"extracted {extract.run()} files")
        print(f"embedded {embed.run()} notices")
    elif a.cmd == "search":
        from .search import search
        print(json.dumps(search(a.query, k=a.k, since_days=a.since_days), ensure_ascii=False, indent=2))
    elif a.cmd == "latest":
        from .search import latest
        print(json.dumps(latest(days=a.days), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
