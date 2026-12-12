from __future__ import annotations

import argparse
import json
import sys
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
    ep.add_argument("--only-method", choices=["pdf-text", "pdf-preeti", "ocr", "docx", "failed", "unsupported"],
                    help="with --redo: only re-extract files previously handled this way")
    ep.add_argument("--below-conf", type=float,
                    help="with --redo: only re-extract OCR results below this confidence")
    ep.add_argument("--engine", choices=["tesseract", "surya"], help="OCR engine (default: OCR_ENGINE)")
    wp = sub.add_parser("worker", help="GPU worker: OCR + embed pending files in a (remote) DB")
    wp.add_argument("--engine", choices=["tesseract", "surya"])
    wp.add_argument("--batch", type=int, default=8)
    wp.add_argument("--poll", type=int, default=300, help="seconds to wait when the queue is empty")
    wp.add_argument("--once", action="store_true", help="drain the queue and exit (for Task Scheduler)")
    wp.add_argument("--redo-below-conf", type=float,
                    help="instead of new files, re-OCR results below this confidence from another engine")
    wp.add_argument("--no-embed", action="store_true")
    vp = sub.add_parser("eval", help="measure OCR accuracy against hand-corrected text")
    vsub = vp.add_subparsers(dest="eval_cmd", required=True)
    vs = vsub.add_parser("sample", help="pick scans and write ground-truth files to correct")
    vs.add_argument("--n", type=int, default=15)
    vs.add_argument("--blank", action="store_true", help="empty ground truth instead of pre-filled OCR text")
    vr = vsub.add_parser("run", help="score an engine against the ground truth")
    vr.add_argument("--engine", choices=["tesseract", "surya", "db"], default="tesseract",
                    help="db = score the text already stored in the database")
    vr.add_argument("--show", action="store_true", help="print a diff for each sample")
    lw = sub.add_parser("law", help="Kathmandu law knowledge base")
    lsub = lw.add_subparsers(dest="law_cmd", required=True)
    ls_ = lsub.add_parser("scrape", help="walk KMC's law library (all 10 categories)")
    ls_.add_argument("--category", action="append", help="only these categories (repeatable)")
    lp_ = lsub.add_parser("parse", help="split extracted laws into provisions + numeric rules, link versions")
    lp_.add_argument("--redo", action="store_true")
    lsub.add_parser("embed", help="embed parsed law provisions")
    lsub.add_parser("refresh", help="apply config/precedence.yaml: re-classify, find duplicates, rebuild "
                                    "relations and statuses (no OCR or embedding; run on the server)")
    lc_ = lsub.add_parser("config", help="check config/precedence.yaml and print a summary (no DB changes)")
    lc_.add_argument("--classify", metavar="TITLE", help="show how a title would be classified")
    lc_.add_argument("--category", help="category for --classify")
    ll_ = lsub.add_parser("list", help="list laws with status")
    ll_.add_argument("--status")
    lex = lsub.add_parser("explain", help="why a law has its status: override, relations, rules applied")
    lex.add_argument("law_id", type=int)
    lst = lsub.add_parser("status", help="manual status override (always wins; refresh never changes it)")
    lst.add_argument("law_id", type=int)
    lst.add_argument("status", nargs="?", help="a status defined in the YAML (in_force, repealed ...)")
    lst.add_argument("--clear", action="store_true", help="remove the override")
    lst.add_argument("--note")
    lrl = lsub.add_parser("relate", help="manual relation: FROM <relation> TO, e.g. 41 repeals 17")
    lrl.add_argument("from_id", type=int)
    lrl.add_argument("relation", help="a relation defined in the YAML (repeals, supersedes, amends ...)")
    lrl.add_argument("to_id", type=int)
    lrl.add_argument("--note")
    lur = lsub.add_parser("unrelate", help="delete a manual relation by its id (see `law explain`)")
    lur.add_argument("relation_id", type=int)
    lrv = lsub.add_parser("review", help="list heuristic suggestions waiting for approve/reject")
    lrv.add_argument("--rule", help="only suggestions from this rule")
    for name, hlp in (("approve", "apply suggestions"), ("reject", "reject suggestions (never suggested again)")):
        x = lsub.add_parser(name, help=hlp)
        x.add_argument("ids", type=int, nargs="*")
        x.add_argument("--rule", help="every pending suggestion from this rule")
        x.add_argument("--note")
    lr_ = lsub.add_parser("rules", help="show extracted numeric rules")
    lr_.add_argument("--topic")
    lr_.add_argument("--keyword")
    qm = sub.add_parser("query-model", help="int8 ONNX bge-m3 for embedding questions on the server")
    qsub = qm.add_subparsers(dest="qm_cmd", required=True)
    qsub.add_parser("download", help="fetch Xenova/bge-m3 int8 ONNX (~570 MB) into QUERY_ONNX_DIR")
    qsub.add_parser("bench", help="measure load time, query latency and peak RAM here")
    qsub.add_parser("check", help="(Nitro) compare ONNX query vectors with the document model")
    rr = sub.add_parser("reranker", help="optional cross-encoder reranker (RERANKER=onnx)")
    rrsub = rr.add_subparsers(dest="rr_cmd", required=True)
    rrsub.add_parser("export", help="(Nitro) export BAAI/bge-reranker-v2-m3 to int8 ONNX in RERANK_ONNX_DIR")
    rrsub.add_parser("bench", help="(server) time the reranker on RERANK_TOP pairs and say if it fits")
    mp = sub.add_parser("embed", help="chunk + embed notices into pgvector")
    mp.add_argument("--min-conf", type=float, default=0.0, help="skip OCR text below this confidence")
    rp = sub.add_parser("run", help="scrape + extract + embed (for the daily schedule)")
    rp.add_argument("--max-pages", type=int)
    rp.add_argument("--scrape-only", action="store_true",
                    help="server mode: only scrape; OCR + embedding are left to `kmc-rag worker`")
    qp = sub.add_parser("search", help="semantic search")
    qp.add_argument("query")
    qp.add_argument("-k", type=int, default=5)
    qp.add_argument("--since-days", type=int)
    qp.add_argument("--scope", choices=["all", "notices", "laws"], default="all")
    qp.add_argument("--include-superseded", action="store_true")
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
        n = run(limit=a.limit, redo=a.redo, only_method=a.only_method, below_conf=a.below_conf,
                engine=a.engine)
        print(f"extracted {n} files")
    elif a.cmd == "embed":
        from .embed import run
        print(f"embedded {run(min_conf=a.min_conf)} notices")
    elif a.cmd == "run":
        from . import embed, extract
        from .scraper import scrape
        print(scrape(max_pages=a.max_pages))
        if a.scrape_only:
            return
        print(f"extracted {extract.run()} files")
        print(f"embedded {embed.run()} notices")
    elif a.cmd == "worker":
        from .worker import run_worker
        print(run_worker(engine=a.engine, batch=a.batch, poll=a.poll, once=a.once,
                         redo_below=a.redo_below_conf, embed=not a.no_embed))
    elif a.cmd == "eval":
        from . import evaluate
        if a.eval_cmd == "sample":
            evaluate.sample(n=a.n, blank=a.blank)
        else:
            evaluate.run(engine=a.engine, show=a.show)
    elif a.cmd == "law":
        from . import laws
        if a.law_cmd == "scrape":
            from .law_scraper import scrape_laws
            print(scrape_laws(a.category))
        elif a.law_cmd == "parse":
            print(f"parsed {laws.parse_documents(redo=a.redo)} laws")
        elif a.law_cmd == "embed":
            from .embed import run_laws
            print(f"embedded {run_laws()} laws")
        elif a.law_cmd == "refresh":
            print(json.dumps(laws.refresh(), ensure_ascii=False, indent=2, default=str))
        elif a.law_cmd == "config":
            from .precedence_config import load
            cfg = load()
            if a.classify:
                c = cfg.classify(a.classify, a.category)
                print(json.dumps({k: v for k, v in c.items() if k != "title_norm"}, ensure_ascii=False, indent=2))
            else:
                print(json.dumps({"ok": True, **cfg.summary()}, ensure_ascii=False, indent=2))
        elif a.law_cmd == "explain":
            from .precedence import explain
            print(json.dumps(explain(a.law_id), ensure_ascii=False, indent=2, default=str))
        elif a.law_cmd == "review":
            from .precedence import review_queue
            rows = review_queue(a.rule)
            for r in rows:
                print(f"{r['id']:>6}  [{r['rule']}] {r['suggestion']}\n        why: {r['why']}"
                      + (f"  (confidence {r['confidence']})" if r["confidence"] is not None else ""))
            print(f"{len(rows)} pending. Apply with `kmc-rag law approve ID ...`, "
                  "dismiss with `kmc-rag law reject ID ...`.")
        elif a.law_cmd in ("approve", "reject"):
            from .precedence import decide
            if not a.ids and not a.rule:
                sys.exit("give suggestion ids or --rule")
            print(json.dumps(decide(a.ids, a.law_cmd == "approve", a.note, a.rule), ensure_ascii=False,
                             indent=2, default=str))
        elif a.law_cmd == "unrelate":
            from .precedence import remove_manual_relation
            print(json.dumps(remove_manual_relation(a.relation_id), ensure_ascii=False, indent=2, default=str))
        elif a.law_cmd == "list":
            from .db import connect
            with connect() as conn:
                rows = conn.execute(
                    """SELECT id, status, issuer, doc_type, year_bs, title_ne,
                              (SELECT count(*) FROM legal_provision p WHERE p.doc_id = d.id), status_source
                       FROM legal_document d WHERE %s::text IS NULL OR status = %s
                       ORDER BY level_rank, year_bs DESC NULLS LAST""", (a.status, a.status)).fetchall()
            for r in rows:
                print(f"{r[0]:>5} {r[1]:<11} {(r[7] or ''):<13} {r[2]:<8} {r[3]:<10} {r[4] or '':<5} {r[6]:>4} prov  "
                      f"{r[5][:70]}")
        elif a.law_cmd == "status":
            from .precedence import set_override
            if not a.clear and not a.status:
                sys.exit("give a status, or --clear")
            set_override(a.law_id, None if a.clear else a.status, a.note)
            print("ok")
        elif a.law_cmd == "relate":
            from .precedence import add_manual_relation
            add_manual_relation(a.from_id, a.to_id, a.relation, a.note)
            print("ok")
        elif a.law_cmd == "rules":
            from .search import rules
            print(json.dumps(rules(topic=a.topic, keyword=a.keyword), ensure_ascii=False, indent=2))
    elif a.cmd == "query-model":
        from . import query_embed as q
        if a.qm_cmd == "download":
            print(q.download_onnx())
        elif a.qm_cmd == "bench":
            print(json.dumps(q.bench(), indent=2))
        else:
            print("cosine(onnx int8, document model):", q.check_against_st())
    elif a.cmd == "reranker":
        from . import rerank as rr
        if a.rr_cmd == "export":
            print(rr.export())
        else:
            print(json.dumps(rr.bench(), indent=2))
    elif a.cmd == "search":
        from .search import search
        print(json.dumps(search(a.query, k=a.k, since_days=a.since_days, scope=a.scope,
                                include_superseded=a.include_superseded), ensure_ascii=False, indent=2))
    elif a.cmd == "latest":
        from .search import latest
        print(json.dumps(latest(days=a.days), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
