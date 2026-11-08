"""Search quality and latency of the M2a index, against the model server.

usage (from backend/, with the model server settings exported, see docs/model-server.md):
  uv run python tools/eval_search.py [--size N] [--pages N] [--json OUT]
  uv run python tools/eval_search.py --doc FILE --queries FILE [--size N] [--pages N]

Quality: parses the document (default: the generated handbook fixture), indexes it at --size into the
docintel_eval database (scripts/dev_db.sh creates it; its tables are recreated each run and dropped at the end),
then runs the queries (default: tests/fixtures/search_golden.json) in each search mode. A hit is relevant when
its content contains one of the query's expected strings, whitespace collapsed. Reports recall@10 (a relevant
hit in the top 10) and MRR (1/rank of the first relevant hit, 0 past 10), overall and by query type.

Latency: the index is repeated until it covers --pages pages (default 200; vectors reused, so nothing more is
embedded: search cost depends on the number of entries, not on their text), and each query runs in full mode.
Reports p50/p95 of the whole search, of its model calls (query embedding and rerank) and of the rest (the
database). Model calls include the round trip to the model server; through an SSH tunnel to a distant pod that
dominates, so measure near the GPU for the SPEC target.

--doc and --queries measure your own document with the same query format. Nothing is written to the repo, and
only scores are printed.
"""

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
EVAL_DB = "postgresql+psycopg://postgres@localhost:5433/docintel_eval"
MODES = ("keyword", "vector", "fused", "full")
TOP = 10


def _norm(text: str) -> str:
    return " ".join(text.split())


def parse(path: Path):
    from docintel.parse import ingest
    from docintel.parse.pipeline import parse_document

    data = path.read_bytes()
    with tempfile.TemporaryDirectory() as work:
        return parse_document(data, ingest.sniff(data[:2048]), Path(work), document_id="eval", job_id="eval")


def index(session, out, vectors, size: int, pages: int, copies: int):
    """A chunk set of the entries, repeated `copies` times with their pages shifted, under a fresh org and
    document (the rows a chunk set references)."""
    from docintel.db import ChunkRow, ChunkSet, Document, Job, Organization, ParseResult, new_id
    from docintel.retrieval.indexing import embedding_model

    org = Organization(id=new_id("org"), name="eval")
    doc = Document(id=new_id("doc"), org_id=org.id, filename="eval", content_type="application/pdf", size_bytes=0,
                   sha256="")
    job = Job(id=new_id("job"), org_id=org.id, document_id=doc.id, kind="parse", status="succeeded")
    result = ParseResult(id=new_id("pr"), org_id=org.id, document_id=doc.id, job_id=job.id, attempt=1,
                         status="succeeded", storage_prefix="eval")
    rows = [(k, e, v) for k in range(copies) for e, v in zip(out, vectors, strict=True)]
    chunk_set = ChunkSet(
        id=new_id("cs"), org_id=org.id, document_id=doc.id, parse_result_id=result.id, mode="variable",
        chunk_size=size, embedding_model=embedding_model(),
        chunks=[
            ChunkRow(
                id=new_id("ch"), org_id=org.id, ordinal=i, kind=e.kind, content=e.content, embed=e.embed,
                block_ids=e.block_ids, pages=[p + k * pages for p in e.pages],
                cites=[c.model_dump(exclude_none=True) for c in e.cites], embedding=v,
            )
            for i, (k, e, v) in enumerate(rows)
        ],
    )
    for row in (org, doc, job, result, chunk_set):  # no relationships between these: insert in FK order
        session.add(row)
        session.flush()
    session.commit()
    return chunk_set


def quality(session, chunk_set, queries, show_misses: bool) -> dict:
    from docintel.retrieval import search

    ranks = {mode: [] for mode in MODES}
    for q in queries:
        expect = [_norm(x) for x in q["expect"]]
        for mode in MODES:
            hits = search.run(session, chunk_set, q["query"], mode=mode, limit=TOP)
            rank = next((i for i, h in enumerate(hits, 1) if any(x in _norm(h.content) for x in expect)), None)
            ranks[mode].append(rank)
            if show_misses and mode == "full" and rank is None:
                print(f"  full mode missed: {q['query']!r}")

    def scores(rs):
        return {"recall@10": round(sum(r is not None for r in rs) / len(rs), 3),
                "mrr": round(sum(1 / r for r in rs if r) / len(rs), 3)}

    out = {}
    for mode, rs in ranks.items():
        by_type = defaultdict(list)
        for q, r in zip(queries, rs, strict=True):
            by_type[q.get("type", "other")].append(r)
        out[mode] = {**scores(rs), "mrr_by_type": {t: scores(v)["mrr"] for t, v in by_type.items()}}
    return out


def latency(session, chunk_set, queries) -> dict:
    """Seconds per full-mode search: total, in model calls, and the rest."""
    from docintel import models
    from docintel.retrieval import search

    spent = [0.0]

    def timed(fn):
        def call(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                spent[0] += time.perf_counter() - start
        return call

    embed, rerank = models.embed, models.rerank
    models.embed, models.rerank = timed(embed), timed(rerank)
    try:
        search.run(session, chunk_set, queries[0]["query"])  # warm: connections, plans
        total, model = [], []
        for q in queries:
            spent[0] = 0.0
            start = time.perf_counter()
            search.run(session, chunk_set, q["query"])
            total.append(time.perf_counter() - start)
            model.append(spent[0])
    finally:
        models.embed, models.rerank = embed, rerank

    def pcts(xs):
        return {"p50": round(statistics.median(xs), 3), "p95": round(statistics.quantiles(xs, n=20)[18], 3)}

    return {"search": pcts(total), "models": pcts(model), "database": pcts([t - m for t, m in zip(total, model)])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--doc", type=Path, help="a document of your own (needs --queries)")
    parser.add_argument("--queries", type=Path, help="its queries, in search_golden.json's format")
    parser.add_argument("--size", type=int, default=1000, help="chunk size in characters (default 1000)")
    parser.add_argument("--pages", type=int, default=200, help="pages the latency index covers; 0 skips it")
    parser.add_argument("--database-url", default=EVAL_DB, help="must name a database ending in _eval")
    parser.add_argument("--json", type=Path, help="also write the scores here")
    args = parser.parse_args()

    if (args.doc is None) != (args.queries is None):
        sys.exit("--doc and --queries go together.")
    if not args.database_url.rsplit("/", 1)[-1].endswith("_eval"):
        sys.exit("--database-url must name a database ending in _eval: its tables are dropped.")
    os.environ["DOCINTEL_DATABASE_URL"] = args.database_url  # before docintel reads its settings

    from docintel import models
    from docintel.config import settings
    from docintel.db import Base, SessionLocal, engine, init_db
    from docintel.retrieval.chunking import entries

    if not (settings.embedding_url and settings.reranker_url):
        sys.exit("Set DOCINTEL_EMBEDDING_URL and DOCINTEL_RERANKER_URL first (docs/model-server.md).")
    own = args.doc is not None
    golden = json.loads((args.queries or FIXTURES / "search_golden.json").read_text())
    doc_path = args.doc or FIXTURES / "generated" / golden["fixture"]
    if not doc_path.exists():
        sys.exit(f"{doc_path} is missing: run `uv run python -m tests.fixtures.make_fixtures` from backend/.")
    queries = golden["queries"]

    response = parse(doc_path)
    pages = response.usage.num_pages
    out = entries(response, args.size)
    start = time.perf_counter()
    vectors = []
    for i in range(0, len(out), models.BATCH):
        vectors += models.embed([e.embed for e in out[i : i + models.BATCH]]).vectors
    embed_s = time.perf_counter() - start
    rows = sum(e.kind == "table_row" for e in out)
    name = "your document" if own else doc_path.name
    print(f"{name}: {pages} pages; {len(out)} entries ({len(out) - rows} chunks, {rows} table rows) at size "
          f"{args.size}, embedded in {embed_s:.1f}s; {len(queries)} queries")

    Base.metadata.drop_all(engine)
    init_db()
    report = {"pages": pages, "size": args.size, "entries": len(out), "queries": len(queries)}
    try:
        with SessionLocal() as session:
            report["quality"] = quality(session, index(session, out, vectors, args.size, pages, 1), queries,
                                        show_misses=not own)
            types = sorted({q.get("type", "other") for q in queries})
            print(f"\n{'mode':<8} {'recall@10':>9} {'MRR':>6}   MRR by type: " + " ".join(f"{t:>10}" for t in types))
            for mode, s in report["quality"].items():
                print(f"{mode:<8} {s['recall@10']:>9.3f} {s['mrr']:>6.3f}                " +
                      " ".join(f"{s['mrr_by_type'][t]:>10.3f}" for t in types))

            if args.pages:
                copies = math.ceil(args.pages / pages)
                chunk_set = index(session, out, vectors, args.size, pages, copies)
                report["latency"] = {"pages": copies * pages, "entries": copies * len(out),
                                     **latency(session, chunk_set, queries)}
                lat = report["latency"]
                print(f"\nlatency, full mode, {len(queries)} queries over {lat['entries']:,} entries "
                      f"({lat['pages']} pages):\n{'':<9} {'p50':>7} {'p95':>7}")
                for part, note in (("search", ""), ("models", "  query embedding + rerank, round trip included"),
                                   ("database", "")):
                    print(f"{part:<9} {lat[part]['p50']:>6.3f}s {lat[part]['p95']:>6.3f}s{note}")
    finally:
        Base.metadata.drop_all(engine)  # an own document's text stays no longer than the run
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
