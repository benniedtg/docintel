"""The database part of notebook search at N files (docs/notebook-plan.md N3: "p95 at 50 and 200 files").

usage (from backend/, with an _eval database, see scripts/dev_db.sh):
  uv run python tools/notebook_bench.py --files 50,200 [--rows 300] [--queries 20] [--repeats 3] [--result FILE]
                                        [--database-url postgresql+psycopg://.../docintel_eval]

For each N it makes N synthetic files, each a chunk set of --rows entries copied from a fixture's: the handbook's
paragraphs (tests/fixtures/make_fixtures.py), or the entries of a stored parse result (--result FILE, made by
eval_search.py --save-result), cycled to --rows. Their embeddings are random unit vectors. Then it times the two
candidate queries of `search.run` (50 nearest by exact cosine distance, 50 best full-text matches) over all N chunk
sets, for the questions of search_golden.json (random unit vectors stand in for their embeddings), --repeats times
each, and prints the rows they return and p50/p95/max in milliseconds. No model server. The tables are recreated each
run and dropped at the end; --database-url must name a database ending in _eval.

It measures the candidate queries only: the query embedding, the fusion join and the rerank are not in it. 200 files
of 300 entries are the 60,000 rows the plan asks about; the VPS number comes from running this on the VPS.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
FIXTURES = BACKEND / "tests" / "fixtures"
EVAL_DB = "postgresql+psycopg://postgres@localhost:5433/docintel_eval"
DIMENSIONS = 1024


def percentile(values: list[float], q: float) -> float:
    """Nearest rank: the smallest value with at least a fraction q of the values at or below it."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def unit_vector(rng: random.Random) -> list[float]:
    v = [rng.gauss(0, 1) for _ in range(DIMENSIONS)]
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def handbook_rows() -> list[dict]:
    """The handbook's paragraphs and bullet lists as entries (the generator's text, no PDF needed)."""
    sys.path.insert(0, str(BACKEND))
    from tests.fixtures.make_fixtures import HANDBOOK_SECTIONS

    texts = [t for _, paragraphs, items in HANDBOOK_SECTIONS for t in (*paragraphs, "; ".join(items)) if t]
    return [{"kind": "chunk", "content": t, "embed": t, "block_ids": [], "pages": [1], "cites": []} for t in texts]


def stored_rows(path: Path, size: int = 1000) -> list[dict]:
    from lexer_studio.retrieval.chunking import entries
    from lexer_studio.schema import ParseResponse

    out = entries(ParseResponse.model_validate_json(path.read_text()), size)
    return [
        {"kind": e.kind, "content": e.content, "embed": e.embed, "block_ids": e.block_ids, "pages": e.pages,
         "cites": [c.model_dump(exclude_none=True) for c in e.cites]}
        for e in out
    ]


def make_files(session, n: int, rows: int, source: list[dict], rng: random.Random) -> list:
    """An organization with `n` files of `rows` entries each: the chunk sets, in the order made."""
    from sqlalchemy import insert

    from lexer_studio.db import ChunkRow, ChunkSet, Document, Job, Organization, ParseResult, new_id
    from lexer_studio.retrieval import indexing

    org = Organization(id=new_id("org"), name="bench")
    session.add(org)
    session.flush()
    sets = []
    for i in range(n):
        doc = Document(id=new_id("doc"), org_id=org.id, filename=f"bench-{i}.pdf", content_type="application/pdf",
                       size_bytes=0, sha256=f"{i:064d}")
        job = Job(id=new_id("job"), org_id=org.id, document_id=doc.id, kind="parse", status="succeeded")
        result = ParseResult(id=new_id("pr"), org_id=org.id, document_id=doc.id, job_id=job.id, attempt=1,
                             status="succeeded", phase="final", storage_prefix=f"bench/{doc.id}")
        chunk_set = ChunkSet(id=new_id("cs"), org_id=org.id, document_id=doc.id, parse_result_id=result.id,
                             mode="variable", chunk_size=1000, embedding_model=indexing.embedding_model(), chunker=1)
        for row in (doc, job, result, chunk_set):  # no relationships between these: insert in FK order
            session.add(row)
            session.flush()
        session.execute(insert(ChunkRow), [
            {**source[(i + k) % len(source)], "id": new_id("ch"), "org_id": org.id, "chunk_set_id": chunk_set.id,
             "ordinal": k, "embedding": unit_vector(rng)}
            for k in range(rows)
        ])
        sets.append(chunk_set)
    session.commit()
    return sets


def time_queries(session, sets: list, queries: list[str], repeats: int, rng: random.Random) -> dict:
    """Seconds of each candidate query over all of `sets`, and the rows each returned."""
    from lexer_studio.retrieval import search

    in_sets = search._in_sets(sets)  # the filter search.run puts on both lists
    search.plan_with_values(session)  # as search.run
    out = {"vector": [], "keyword": [], "rows": {"vector": [], "keyword": []}}
    runs = [(q, unit_vector(rng)) for q in queries]
    session.execute(search.vector_candidates(in_sets, runs[0][1])).all()  # warm: plans, cache
    session.execute(search.keyword_candidates(in_sets, runs[0][0])).all()
    for _ in range(repeats):
        for query, vector in runs:
            for kind, statement in (("vector", search.vector_candidates(in_sets, vector)),
                                    ("keyword", search.keyword_candidates(in_sets, query))):
                start = time.perf_counter()
                found = session.execute(statement).all()
                out[kind].append(time.perf_counter() - start)
                out["rows"][kind].append(len(found))
    return out


def summarize(timings: dict) -> dict:
    """p50, p95 and max in milliseconds of each list and of the two together, and the rows returned."""

    def stats(xs):
        return {"p50": round(1000 * percentile(xs, 0.5), 1), "p95": round(1000 * percentile(xs, 0.95), 1),
                "max": round(1000 * max(xs), 1)}

    both = [v + k for v, k in zip(timings["vector"], timings["keyword"], strict=True)]
    return {"vector": stats(timings["vector"]), "keyword": stats(timings["keyword"]), "both": stats(both),
            "candidates": {k: [min(v), max(v)] for k, v in timings["rows"].items()}}


def bench(session, n: int, rows: int, source: list[dict], queries: list[str], repeats: int, seed: int = 1) -> dict:
    rng = random.Random(seed)
    sets = make_files(session, n, rows, source, rng)
    return {"files": n, "total_rows": n * rows, **summarize(time_queries(session, sets, queries, repeats, rng))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", default="50,200", help="file counts to measure, comma-separated (default 50,200)")
    parser.add_argument("--rows", type=int, default=300, help="entries per file (default 300)")
    parser.add_argument("--queries", type=int, default=20, help="questions from search_golden.json (default 20)")
    parser.add_argument("--repeats", type=int, default=3, help="times each question runs (default 3)")
    parser.add_argument("--result", type=Path, help="a stored parse result to copy entries from, not the handbook text")
    parser.add_argument("--database-url", default=EVAL_DB, help="must name a database ending in _eval")
    parser.add_argument("--json", type=Path, help="also write the numbers here")
    args = parser.parse_args()
    if not args.database_url.rsplit("/", 1)[-1].endswith("_eval"):
        sys.exit("--database-url must name a database ending in _eval: its tables are dropped.")
    try:
        counts = [int(n) for n in args.files.split(",")]
    except ValueError:
        sys.exit("--files takes whole numbers, comma-separated.")
    if min(counts) < 1 or args.rows < 1 or args.queries < 1 or args.repeats < 1:
        sys.exit("--files, --rows, --queries and --repeats must be 1 or more.")
    os.environ["LEXER_STUDIO_DATABASE_URL"] = args.database_url  # before lexer_studio reads its settings

    from lexer_studio.db import Base, SessionLocal, engine, init_db

    if not engine.url.database.endswith("_eval"):  # lexer_studio was imported (by a caller) before the line above
        sys.exit(f"The database engine names {engine.url.database!r}, not an _eval database: import nothing from "
                 f"lexer_studio before main() runs.")
    source = stored_rows(args.result) if args.result else handbook_rows()
    golden = json.loads((FIXTURES / "search_golden.json").read_text())["queries"]
    queries = [q["query"] for q in golden if q.get("answerable", True)][: args.queries]

    report = []
    Base.metadata.drop_all(engine)
    init_db()
    try:
        for n in counts:
            with SessionLocal() as session:
                made = time.perf_counter()
                out = bench(session, n, args.rows, source, queries, args.repeats)
                report.append(out)
            print(f"\n{n} files x {args.rows} entries = {out['total_rows']:,} rows (made in {time.perf_counter() - made:.0f}s); "
                  f"{len(queries)} questions x {args.repeats}")
            print(f"{'':<10} {'rows back':>10} {'p50 ms':>8} {'p95 ms':>8} {'max ms':>8}")
            for kind in ("vector", "keyword", "both"):
                s = out[kind]
                low, high = out["candidates"].get(kind, ("", ""))
                print(f"{kind:<10} {f'{low}-{high}' if kind != 'both' else '':>10} {s['p50']:>8.1f} {s['p95']:>8.1f} "
                      f"{s['max']:>8.1f}")
    finally:
        Base.metadata.drop_all(engine)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
