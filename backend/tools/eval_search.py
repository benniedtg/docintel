"""Search quality and latency of the M2a index, against the model server (eval v2: docs/m2c-plan.md, Phase 2).

usage (from backend/, with the model server settings exported, see docs/model-server.md):
  uv run python tools/eval_search.py [--queries GOLDEN] [--haystack] [--modes M,...] [--types T,...] [--size N]
                                     [--pages N] [--result FILE | --save-result FILE] [--table-summaries] [--json OUT]
  uv run python tools/eval_search.py --doc FILE --queries FILE [same options, no --haystack]
  uv run python tools/eval_search.py --notebook [--file-context on|off|both] [--size N] [--result DIR | --save-result DIR]
                                     [--types T,...] [--json OUT]

Documents: by default the generated handbook fixture with tests/fixtures/search_golden.json. --queries with another
golden file of tests/fixtures (ledger_golden.json) measures the fixture that file names. --haystack runs
search_golden.json over manual.pdf: the handbook, then 194 pages of filler. --doc and --queries measure your own
document. --result FILE reads a stored parse result instead of parsing (a 200-page parse takes minutes), and
--save-result FILE stores the one made: for your own document, never inside the repo.

--notebook measures search over a notebook of ten fixtures instead (tests/fixtures/notebook_golden.json, tools/
notebook_eval.py): the files are indexed as a notebook indexes them, with file context on, off or both (default both), and
the questions run through the notebook search path. --result and --save-result then name a directory with one parse
result per fixture. Needs the model server; the other options of this tool don't apply.

Quality: the parse is indexed at --size into the docintel_eval database (scripts/dev_db.sh creates it; its tables are
recreated each run and dropped at the end), then the answerable queries run in each of --modes (default all four).
Keyword alone needs no model server: its rows are stored without vectors. A hit is relevant when its content contains
one of the query's expected strings, whitespace collapsed; a needs_all query is found when each of its strings is in a
top-10 hit, at the rank of the hit that completes the set. Reports recall@10 (found in the top 10) and MRR (1/rank,
0 past 10), overall and by query type; --types keeps some types. Unanswerable queries are left out.
--table-summaries summarizes each table with the VLM (LEXER_STUDIO_VLM_URL) and puts the summaries in the embed text, as
the index job does with retrieval.table_summaries on (docs/m2c-plan.md, Phase 7). Compare two --json files' ranks.

Attribution (when full mode runs): each full-mode miss counts against the first stage that loses it, and a needs_all
query against the earliest stage that loses any of its strings:
  parse       no block's text holds the expected string;
  chunking    no index entry's content holds it;
  candidates  no relevant entry in the vector top 50 or the keyword top 50;
  fusion      a relevant candidate, but not in the fused top 30 that the reranker sees;
  rerank      in the fused top 30, but not in the final top 10.
Also counts the queries whose candidates hold every expected string in only one of the two lists.

Latency (when full mode runs): the index is repeated until it covers --pages pages (default 200; vectors reused, so
nothing more is embedded: search cost depends on the number of entries, not on their text), and each query runs in
full mode. Reports p50/p95 of the whole search, of its model calls (query embedding and rerank) and of the rest (the
database). Model calls include the round trip to the model server; through an SSH tunnel to a distant pod that
dominates, so measure near the GPU for the SPEC target.

Only numbers are printed for your own document, and nothing is written to the repo; fixture misses are printed with
their queries.
"""

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "backend" / "tests" / "fixtures"
EVAL_DB = "postgresql+psycopg://postgres@localhost:5433/docintel_eval"
MODES = ("keyword", "vector", "fused", "full")
STAGES = ("parse", "chunking", "candidates", "fusion", "rerank")
TOP = 10


def _norm(text: str) -> str:
    return " ".join(text.split())


def _parts(q: dict) -> list[list[str]]:
    """What must be found: each expected string on its own for needs_all, else any one of them."""
    expect = [_norm(x) for x in q["expect"]]
    return [[x] for x in expect] if q.get("needs_all") else [expect]


def _has(texts: list[str], part: list[str]) -> bool:
    return any(x in t for t in texts for x in part)


def _rank(texts: list[str], parts: list[list[str]]) -> int | None:
    """The rank of the hit that completes the parts, or None."""
    ranks = [next((i for i, t in enumerate(texts, 1) if _has([t], part)), None) for part in parts]
    return None if None in ranks else max(ranks)


def parse(path: Path, mode: str = "fast"):
    from lexer_studio.parse import ingest
    from lexer_studio.parse.pipeline import parse_document

    data = path.read_bytes()
    with tempfile.TemporaryDirectory() as work:
        return parse_document(data, ingest.sniff(data[:2048]), Path(work), document_id="eval", job_id="eval",
                              **({"mode": mode} if mode != "fast" else {}))


def index(session, out, vectors, size: int, pages: int, copies: int, summary_model: str | None = None):
    """A chunk set of the entries, repeated `copies` times with their pages shifted, under a fresh org and
    document (the rows a chunk set references)."""
    from lexer_studio.db import ChunkRow, ChunkSet, Document, Job, Organization, ParseResult, new_id
    from lexer_studio.retrieval.chunking import VERSION
    from lexer_studio.retrieval.indexing import embedding_model

    org = Organization(id=new_id("org"), name="eval")
    doc = Document(id=new_id("doc"), org_id=org.id, filename="eval", content_type="application/pdf", size_bytes=0,
                   sha256="")
    job = Job(id=new_id("job"), org_id=org.id, document_id=doc.id, kind="parse", status="succeeded")
    result = ParseResult(id=new_id("pr"), org_id=org.id, document_id=doc.id, job_id=job.id, attempt=1,
                         status="succeeded", storage_prefix="eval")
    rows = [(k, e, v) for k in range(copies) for e, v in zip(out, vectors, strict=True)]
    chunk_set = ChunkSet(
        id=new_id("cs"), org_id=org.id, document_id=doc.id, parse_result_id=result.id, mode="variable",
        chunk_size=size, embedding_model=embedding_model(), chunker=VERSION, summary_model=summary_model,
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


def quality(session, chunk_set, queries, modes) -> dict:
    """Each mode's top-10 hit contents per query, normalized."""
    from lexer_studio.retrieval import search

    return {mode: [[_norm(h.content) for h in search.run(session, chunk_set, q["query"], mode=mode, limit=TOP)]
                   for q in queries] for mode in modes}


def scores(queries, hits) -> dict:
    ranks = [_rank(h, _parts(q)) for q, h in zip(queries, hits, strict=True)]

    def score(rs):
        return {"n": len(rs), "recall@10": round(sum(r is not None for r in rs) / len(rs), 3),
                "mrr": round(sum(1 / r for r in rs if r) / len(rs), 3)}

    by_type = defaultdict(list)
    for q, r in zip(queries, ranks, strict=True):
        by_type[q.get("type", "other")].append(r)
    # ranks: per answerable query, in the golden file's order (None: missed), to compare runs question by question
    return {**score(ranks), "ranks": ranks, "by_type": {t: score(rs) for t, rs in sorted(by_type.items())}}


def attribution(session, chunk_set, response, out, queries, full) -> tuple[list[str | None], dict]:
    """Each query's stage (None when full mode found it), and the counts by stage, by type, and of candidates from one
    list only."""
    from lexer_studio.retrieval import search

    blocks = [_norm(b.content) for c in response.result.chunks for b in c.blocks]
    contents = [_norm(e.content) for e in out]
    stages, one_list = [], Counter()
    for q, top in zip(queries, full, strict=True):
        parts = _parts(q)

        def hits(mode, limit, query=q["query"]):
            return [_norm(h.content) for h in search.run(session, chunk_set, query, mode=mode, limit=limit)]

        vector, keyword = hits("vector", search.CANDIDATES), hits("keyword", search.CANDIDATES)
        fused = hits("fused", search.RERANK)
        lost = []
        for part in parts:
            if _has(top, part):
                continue
            if not _has(blocks, part):
                lost.append(0)
            elif not _has(contents, part):
                lost.append(1)
            elif not (_has(vector, part) or _has(keyword, part)):
                lost.append(2)
            elif not _has(fused, part):
                lost.append(3)
            else:
                lost.append(4)
        stages.append(STAGES[min(lost)] if lost else None)
        by_vector, by_keyword = (all(_has(lst, p) for p in parts) for lst in (vector, keyword))
        if by_vector != by_keyword:
            one_list["vector" if by_vector else "keyword"] += 1

    def count(ss):
        c = Counter(s for s in ss if s)
        return {s: c[s] for s in STAGES}

    by_type = defaultdict(list)
    for q, s in zip(queries, stages, strict=True):
        by_type[q.get("type", "other")].append(s)
    return stages, {"stages": count(stages), "by_type": {t: count(ss) for t, ss in sorted(by_type.items())},
                    "one_list_only": {"vector": one_list["vector"], "keyword": one_list["keyword"]}}


def latency(session, chunk_set, queries) -> dict:
    """Seconds per full-mode search: total, in model calls, and the rest."""
    from lexer_studio.gpu import models
    from lexer_studio.retrieval import search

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
    parser.add_argument("--queries", type=Path, help="queries in search_golden.json's format (default: that file)")
    parser.add_argument("--haystack", action="store_true", help="search_golden.json over manual.pdf (200 pages)")
    parser.add_argument("--result", type=Path, help="a stored parse result to use instead of parsing")
    parser.add_argument("--save-result", type=Path, help="store the parse result made here")
    parser.add_argument("--modes", default=",".join(MODES), help="some of keyword,vector,fused,full (default all)")
    parser.add_argument("--types", help="only these query types, comma-separated")
    parser.add_argument("--size", type=int, default=1000, help="chunk size in characters (default 1000)")
    parser.add_argument("--pages", type=int, default=200, help="pages the latency index covers; 0 skips it")
    parser.add_argument("--database-url", default=EVAL_DB, help="must name a database ending in _eval")
    parser.add_argument("--table-summaries", action="store_true", help="summarize tables with the VLM, as indexing does")
    parser.add_argument("--json", type=Path, help="also write the scores here")
    parser.add_argument("--notebook", action="store_true", help="the notebook golden set, through notebook search")
    parser.add_argument("--file-context", choices=("on", "off", "both"), default="both",
                        help="with --notebook: index with the file's title and path in each entry's text (default both)")
    args = parser.parse_args()
    if args.notebook and (args.doc or args.queries or args.haystack or args.table_summaries):
        sys.exit("--notebook runs its own golden set: no --doc, --queries, --haystack or --table-summaries.")

    modes = [m for m in MODES if m in args.modes.split(",")]
    if not modes or set(args.modes.split(",")) - set(MODES):
        sys.exit(f"--modes takes some of {','.join(MODES)}.")
    if args.haystack and (args.doc or args.queries):
        sys.exit("--haystack runs the golden set: no --doc or --queries.")
    if args.doc and not args.queries:
        sys.exit("--doc needs --queries.")
    if args.result and args.save_result:
        sys.exit("--result and --save-result don't go together.")
    golden_path = (args.queries or FIXTURES / "search_golden.json").resolve()
    own = args.doc is not None or FIXTURES not in golden_path.parents
    if own and args.save_result and REPO in args.save_result.resolve().parents:
        sys.exit("--save-result must be outside the repo for your own document.")
    if not args.database_url.rsplit("/", 1)[-1].endswith("_eval"):
        sys.exit("--database-url must name a database ending in _eval: its tables are dropped.")
    os.environ["LEXER_STUDIO_DATABASE_URL"] = args.database_url  # before lexer_studio reads its settings

    from lexer_studio.gpu import models
    from lexer_studio.config import settings
    from lexer_studio.db import Base, SessionLocal, engine, init_db
    from lexer_studio.retrieval import indexing
    from lexer_studio.retrieval.chunking import entries
    from lexer_studio.schema import ParseResponse, RetrievalConfig

    if not engine.url.database.endswith("_eval"):  # lexer_studio was imported (by a caller) before the line above
        sys.exit(f"The database engine names {engine.url.database!r}, not an _eval database: import nothing from "
                 f"lexer_studio before main() runs.")
    if args.notebook:
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # for notebook_eval, however this file was started
        import notebook_eval

        return notebook_eval.run(args, parse)
    served = modes != ["keyword"]
    if served and not (settings.embedding_url and settings.reranker_url):
        sys.exit("Set LEXER_STUDIO_EMBEDDING_URL and LEXER_STUDIO_RERANKER_URL first (docs/model-server.md), or use "
                 "--modes keyword.")
    if args.table_summaries and not settings.vlm_url:
        sys.exit("--table-summaries needs LEXER_STUDIO_VLM_URL.")
    summarizer = indexing.summary_model(RetrievalConfig(enabled=True, table_summaries=args.table_summaries))
    golden = json.loads(golden_path.read_text())
    queries = golden["queries"]
    if args.types:
        queries = [q for q in queries if q.get("type", "other") in args.types.split(",")]
    answerable = [q for q in queries if q.get("answerable", True)]
    if not answerable:
        sys.exit("No answerable queries to run.")

    if args.result:
        response = ParseResponse.model_validate_json(args.result.read_text())
    else:
        doc_path = args.doc or FIXTURES / "generated" / ("manual.pdf" if args.haystack else golden.get("fixture", ""))
        if not doc_path.is_file():
            sys.exit(f"{doc_path} is missing: run `uv run python -m tests.fixtures.make_fixtures` from backend/, or "
                     f"pass --doc or --result.")
        response = parse(doc_path)
        if args.save_result:
            args.save_result.write_text(response.model_dump_json())
    pages = response.usage.num_pages
    summaries, summarized = {}, ""
    if summarizer:
        start = time.perf_counter()
        summaries = indexing.summarize(response)
        summarized = f", {len(summaries)} tables summarized in {time.perf_counter() - start:.1f}s"
    out = entries(response, args.size, summaries)
    vectors, embedded = [None] * len(out), ""
    if served:
        start = time.perf_counter()
        vectors = []
        for i in range(0, len(out), models.BATCH):
            vectors += models.embed([e.embed for e in out[i : i + models.BATCH]]).vectors
        embedded = f", embedded in {time.perf_counter() - start:.1f}s"
    rows = sum(e.kind == "table_row" for e in out)
    name = "your document" if own else ("manual.pdf (haystack)" if args.haystack else golden["fixture"])
    print(f"{name}: {pages} pages; {len(out)} entries ({len(out) - rows} chunks, {rows} table rows) at size "
          f"{args.size}{summarized}{embedded}; {len(answerable)} queries ({len(queries) - len(answerable)} unanswerable "
          f"left out)")

    Base.metadata.drop_all(engine)
    init_db()
    report = {"document": name, "pages": pages, "size": args.size, "entries": len(out), "chunks": len(out) - rows,
              "table_rows": rows, "queries": len(answerable), "unanswerable": len(queries) - len(answerable),
              "modes": modes, "types": args.types.split(",") if args.types else None,
              "summary_model": summarizer, "table_summaries": len(summaries)}
    try:
        with SessionLocal() as session:
            chunk_set = index(session, out, vectors, args.size, pages, 1, summarizer)
            hits = quality(session, chunk_set, answerable, modes)
            report["quality"] = {mode: scores(answerable, hits[mode]) for mode in modes}
            print(f"\n{'mode':<8} {'recall@10':>9} {'MRR':>6}")
            for mode, s in report["quality"].items():
                print(f"{mode:<8} {s['recall@10']:>9.3f} {s['mrr']:>6.3f}")
            types = list(report["quality"][modes[0]]["by_type"])
            print(f"\nby type, recall@10 / MRR:\n{'type':<13} {'n':>3} " + " ".join(f"{m:>13}" for m in modes))
            for t in types:
                cells = [report["quality"][m]["by_type"][t] for m in modes]
                print(f"{t:<13} {cells[0]['n']:>3} " + " ".join(f"{c['recall@10']:>6.3f}/{c['mrr']:.3f}" for c in cells))

            if "full" in modes:
                stages, report["attribution"] = attribution(session, chunk_set, response, out, answerable, hits["full"])
                a = report["attribution"]
                print(f"\nfull-mode misses by stage:\n{'type':<13} {'n':>3} " + " ".join(f"{s:>10}" for s in STAGES))
                for t, counts in [("all", a["stages"]), *a["by_type"].items()]:
                    n = len(answerable) if t == "all" else report["quality"]["full"]["by_type"][t]["n"]
                    print(f"{t:<13} {n:>3} " + " ".join(f"{counts[s]:>10}" for s in STAGES))
                print(f"candidates holding every expected string in one list only: vector {a['one_list_only']['vector']}, "
                      f"keyword {a['one_list_only']['keyword']}")
                if not own:
                    for q, stage in zip(answerable, stages, strict=True):
                        if stage:
                            print(f"  full mode missed ({stage}): {q['query']!r}")

            if args.pages and "full" in modes:
                copies = math.ceil(args.pages / pages)
                chunk_set = index(session, out, vectors, args.size, pages, copies, summarizer)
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
