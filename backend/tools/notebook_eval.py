"""Notebook search quality (docs/notebook-plan.md N3), run through `tools/eval_search.py --notebook`.

The golden set (tests/fixtures/notebook_golden.json) is a notebook of ten generated fixtures under folders, with tags
and upload times, and questions of five types: single (one file among many), which_file (the answer is a file),
named_file (names a file by its heading), two_files (evidence from two files, each part scored) and filtered (comes
with filters or ticked files). Its labels come from the fixture generators and the existing golden files, never from
our parser.

The files are parsed (or read from --result DIR, one `<fixture name>.json` each), indexed into the _eval database as a
notebook indexes them, with file context on, off or both, and the questions run through the notebook search path
(`notebooks.scope`, then `notebooks.run_search`). Reported per type and overall: recall@10 (a part of the evidence is
found in the top 10) and MRR (1/rank of the hit that completes the evidence, 0 past 10); a single question is also
searched over its own file alone (the per-document baseline, always without file context). A filtered question must have exactly its expected
files in scope and every hit from them.

Everything above `run` is pure: no docintel, no model server.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
GOLDEN = FIXTURES / "notebook_golden.json"
TYPES = ("single", "which_file", "named_file", "two_files", "filtered")
SETTINGS = ("on", "off")
TOP = 10


# --- the golden set --------------------------------------------------------------------------------------------


def load_golden(path: Path = GOLDEN) -> dict:
    golden = json.loads(path.read_text())
    check_golden(golden)
    return golden


def answerable(queries: list[dict]) -> list[dict]:
    """The questions whose evidence is in the files: search is scored on these."""
    return [q for q in queries if q.get("answerable", True)]


def check_golden(golden: dict) -> None:
    """Raises ValueError naming the first thing wrong."""
    files = {f["path"]: f for f in golden["files"]}
    if len(files) != len(golden["files"]):
        raise ValueError("a path appears twice in files")
    for f in files.values():
        if not (isinstance(f["pages"], int) and f["pages"] > 0 and isinstance(f["tags"], dict) and f["fixture"]):
            raise ValueError(f"{f['path']}: needs fixture, pages and tags")
    for i, q in enumerate(golden["queries"]):
        where = f"queries[{i}]"
        if q.get("answerable") is False:  # N4: asked of the chat only; it says what no file says, so nothing to find
            if q["type"] != "unanswerable" or not q["query"].strip() or set(q) - {"type", "query", "answerable"}:
                raise ValueError(f"{where}: an unanswerable question has a query and nothing else")
            continue
        if q["type"] not in TYPES or not q["query"].strip():
            raise ValueError(f"{where}: a known type and a query are needed")
        want = 2 if q["type"] == "two_files" else 1
        if len(q["expect"]) != want or (want == 2 and q["expect"][0]["path"] == q["expect"][1]["path"]):
            raise ValueError(f"{where}: {q['type']} needs {want} expected part(s)" + (", of two files" if want == 2 else ""))
        for part in q["expect"]:
            if part["path"] not in files or not part["pages"] or not part["texts"]:
                raise ValueError(f"{where}: a part needs a known path, pages and texts")
            if not all(1 <= p <= files[part["path"]]["pages"] for p in part["pages"]):
                raise ValueError(f"{where}: a page is past the end of {part['path']}")
        scoped = "filters" in q or "document_paths" in q
        if (q["type"] == "filtered") != scoped or (scoped and not q.get("scope")):
            raise ValueError(f"{where}: only a filtered question has filters or document_paths, and it needs a scope")
        if not (set(q.get("scope", [])) | set(q.get("document_paths", []))) <= set(files):
            raise ValueError(f"{where}: scope and document_paths name files of the notebook")
        if q["type"] == "filtered" and not all(p["path"] in q["scope"] for p in q["expect"]):
            raise ValueError(f"{where}: the evidence of a filtered question is inside its scope")


# --- scoring ---------------------------------------------------------------------------------------------------


def norm(text: str) -> str:
    return " ".join(text.split())


def holds(hit: dict, part: dict) -> bool:
    """A hit is evidence for a part when it is of that file, on one of its pages, and holds one of its texts."""
    return (
        hit["path"] == part["path"] and bool(set(hit["pages"]) & set(part["pages"]))
        and any(norm(t) in norm(hit["content"]) for t in part["texts"])
    )


def part_ranks(hits: list[dict], expect: list[dict]) -> list[int | None]:
    """For each part, the rank (1 = best) of the first of the top 10 hits that is its evidence, or None."""
    return [next((i for i, h in enumerate(hits[:TOP], 1) if holds(h, part)), None) for part in expect]


def question_rank(ranks: list[int | None]) -> int | None:
    """The rank of the hit that completes the evidence: the worst of the parts, None if one is missing."""
    return None if None in ranks else max(ranks)


def score(ranks: list[int | None]) -> dict:
    n = len(ranks)
    return {
        "n": n, "recall@10": round(sum(r is not None for r in ranks) / n, 3) if n else 0.0,
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3) if n else 0.0,
    }


def summarize(queries: list[dict], ranks: list[int | None], parts: list[list[int | None]]) -> dict:
    """Overall and by type; two_files also by part (each part counts on its own)."""
    by_type = defaultdict(list)
    for q, r in zip(queries, ranks, strict=True):
        by_type[q["type"]].append(r)
    out = {"overall": score(ranks), "by_type": {t: score(by_type[t]) for t in TYPES if t in by_type}}
    two = [r for q, p in zip(queries, parts, strict=True) if q["type"] == "two_files" for r in p]
    if two:
        out["two_files_parts"] = score(two)
    return out


def scope_problems(query: dict, scope_paths: list[str], hit_paths: list[str]) -> list[str]:
    """What is wrong with a filtered question's scope: not the expected files, or a hit from outside them."""
    expected = set(query["scope"])
    problems = []
    if set(scope_paths) != expected or len(scope_paths) != len(expected):
        problems.append(f"scope is not the expected files ({len(scope_paths)} found, {len(expected)} expected)")
    if outside := sorted(set(hit_paths) - expected):
        problems.append(f"{len(outside)} file(s) outside the scope gave hits")
    return problems


# --- the run ---------------------------------------------------------------------------------------------------


def run(args, parse) -> None:
    """Called by eval_search.main once the _eval database is set and docintel imported. `parse` is eval_search.parse."""
    import sys

    from docintel.config import settings
    from docintel.db import Base, SessionLocal, engine, init_db

    if not (settings.embedding_url and settings.reranker_url):
        sys.exit("Set DOCINTEL_EMBEDDING_URL and DOCINTEL_RERANKER_URL first (docs/model-server.md).")
    golden = load_golden()
    files, queries = golden["files"], answerable(golden["queries"])
    if args.types:
        queries = [q for q in queries if q["type"] in args.types.split(",")]
    if not queries:
        sys.exit("No questions to run.")

    responses = read_responses(files, args, parse)

    Base.metadata.drop_all(engine)
    init_db()
    try:
        with SessionLocal() as session:
            runs = SETTINGS if args.file_context == "both" else (args.file_context,)
            report = evaluate(session, files, queries, responses, runs, args.size)
    finally:
        Base.metadata.drop_all(engine)  # nothing of the run stays in the database
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))


def read_responses(files: list[dict], args, parse) -> dict:
    """Each file's ParseResponse by path: read from `args.result` (a directory) or parsed from its generated fixture
    (and written to `args.save_result` when given)."""
    import sys

    from docintel.schema import ParseResponse

    responses = {}
    for f in files:
        stored = Path(f["fixture"]).stem + ".json"
        if args.result:
            responses[f["path"]] = ParseResponse.model_validate_json((args.result / stored).read_text())
            continue
        source = FIXTURES / "generated" / f["fixture"]
        if not source.is_file():
            sys.exit(f"{source} is missing: run `uv run python -m tests.fixtures.make_fixtures` and "
                     f"`make_extract_fixtures` from backend/, or pass --result DIR.")
        responses[f["path"]] = parse(source)
        if args.save_result:
            args.save_result.mkdir(parents=True, exist_ok=True)
            (args.save_result / stored).write_text(responses[f["path"]].model_dump_json())
    return responses


def evaluate(session, files: list[dict], queries: list[dict], responses: dict, runs: tuple[str, ...], size: int) -> dict:
    """Index the files for each file-context setting in `runs` ("on", "off"), run the questions, print and return the
    scores. `responses`: file path -> its ParseResponse. Needs the model server. The per-document baseline is always
    today's per-document search: built once, over sets without file context."""
    plain = _index(session, files, responses, False, size)
    baseline = _baseline(session, queries, plain)
    report = {"files": len(files), "questions": len(queries), "size": size, "runs": {}}
    for setting in runs:
        report["runs"][setting] = _measure(session, queries, plain if setting == "off" else _index(
            session, files, responses, True, size), setting, baseline)
    if len(runs) == 2:
        print("\nfile context on vs off, recall@10 / MRR (a drop with it on is marked <):")
        on, off = (report["runs"][s] for s in runs)
        for t in (*on["by_type"], "overall"):
            a, b = (x["overall"] if t == "overall" else x["by_type"][t] for x in (on, off))
            flag = "  <" if a["recall@10"] < b["recall@10"] or a["mrr"] < b["mrr"] else ""
            print(f"{t:<14} on {a['recall@10']:.3f}/{a['mrr']:.3f}   off {b['recall@10']:.3f}/{b['mrr']:.3f}{flag}")
    return report


def _add_file(session, org_id, notebook_id, f, response, built, vectors, prefix, size):
    """One notebook file with its chunk set, as the parse and index jobs leave them."""
    from datetime import datetime

    from docintel.db import ChunkRow, ChunkSet, Document, Job, ParseResult, new_id
    from docintel.retrieval import indexing
    from docintel.retrieval.chunking import VERSION

    filename = f["path"].rsplit("/", 1)[-1]
    doc = Document(
        id=new_id("doc"), org_id=org_id, filename=filename, content_type="application/pdf", size_bytes=0,
        sha256=hashlib.sha256(f["path"].encode()).hexdigest(), page_count=response.usage.num_pages,
        notebook_id=notebook_id, notebook_path=f["path"], tags=f["tags"], title=indexing.document_title(response, filename),
        retrieval={"enabled": True, "file_context": prefix is not None},
        created_at=datetime.fromisoformat(f["uploaded_at"]),
    )
    job = Job(id=new_id("job"), org_id=org_id, document_id=doc.id, kind="parse", status="succeeded")
    result = ParseResult(id=new_id("pr"), org_id=org_id, document_id=doc.id, job_id=job.id, attempt=1,
                         status="succeeded", phase="final", storage_prefix=f"eval/{doc.id}")
    chunk_set = ChunkSet(
        id=new_id("cs"), org_id=org_id, document_id=doc.id, parse_result_id=result.id, mode="variable",
        chunk_size=size, embedding_model=indexing.embedding_model(), chunker=VERSION, file_context=prefix,
        chunks=[
            ChunkRow(
                id=new_id("ch"), org_id=org_id, ordinal=e.ordinal, kind=e.kind, content=e.content, embed=e.embed,
                block_ids=e.block_ids, pages=e.pages, cites=[c.model_dump(exclude_none=True) for c in e.cites],
                embedding=v,
            )
            for e, v in zip(built, vectors, strict=True)
        ],
    )
    for row in (doc, job, result):  # no relationships between these: insert in FK order
        session.add(row)
        session.flush()
    doc.latest_parse_result_id = result.id
    session.add(chunk_set)
    session.flush()
    return doc


def _index(session, files, responses, on: bool, size: int) -> dict:
    """The files as a notebook with or without file context: {org, notebook, ids (path -> document id), sets,
    entries, seconds}."""
    import time

    from docintel import notebooks
    from docintel.db import Organization, new_id
    from docintel.gpu import models
    from docintel.retrieval import indexing
    from docintel.retrieval.chunking import entries

    org = Organization(id=new_id("org"), name="eval")
    session.add(org)
    session.flush()
    notebook = notebooks.create(session, org.id, "eval", notebooks.valid_config(None))
    started, entry_count, ids = time.perf_counter(), 0, {}
    for f in files:
        response, filename = responses[f["path"]], f["path"].rsplit("/", 1)[-1]
        prefix = indexing.file_prefix(response, filename, f["path"]) if on else None
        built = entries(response, size, None, prefix)
        vectors = []
        for i in range(0, len(built), models.BATCH):
            vectors += models.embed([e.embed for e in built[i : i + models.BATCH]]).vectors
        ids[f["path"]] = _add_file(session, org.id, notebook.id, f, response, built, vectors, prefix, size).id
        entry_count += len(built)
    session.commit()
    print(f"\nfile context {'on' if on else 'off'}: {len(files)} files, {entry_count} entries indexed in "
          f"{time.perf_counter() - started:.1f}s")
    return {"org": org, "notebook": notebook, "ids": ids,
            "sets": notebooks.serving_sets(session, org.id, list(ids.values()))}


def _baseline(session, queries: list[dict], plain: dict) -> list[int | None]:
    """Each single question searched over its own file's set alone (no file context): its rank, or None."""
    from docintel.retrieval import search

    out = []
    for q in queries:
        if q["type"] == "single":
            path = q["expect"][0]["path"]
            alone = [
                {"path": path, "pages": h.pages, "content": h.content}
                for h in search.run(session, [plain["sets"][plain["ids"][path]]], q["query"], limit=TOP)
            ]
            out.append(question_rank(part_ranks(alone, q["expect"])))
    return out


def _measure(session, queries, index: dict, setting: str, baseline: list) -> dict:
    from docintel import notebooks

    print(f"file context {setting}: {len(queries)} questions")
    ids, org, notebook = index["ids"], index["org"], index["notebook"]
    ranks, parts, problems = [], [], {}
    for q in queries:
        ticked = [ids[p] for p in q["document_paths"]] if "document_paths" in q else None
        in_scope = notebooks.scope(session, org.id, notebook.id, ticked, notebooks.valid_filters(q.get("filters")))
        hits = notebooks.run_search(session, in_scope, q["query"], TOP)
        found = part_ranks(hits, q["expect"])
        parts.append(found)
        ranks.append(question_rank(found))
        if q["type"] == "filtered" and (
            wrong := scope_problems(q, [d.notebook_path for d in in_scope.files], [h["path"] for h in hits])
        ):
            problems[q["query"]] = wrong
    out = summarize(queries, ranks, parts)
    out |= {"single_baseline": score(baseline), "ranks": ranks, "scope_problems": problems}
    _print(out, queries, ranks)
    return out


def _print(out: dict, queries: list[dict], ranks: list[int | None]) -> None:
    print(f"{'type':<14} {'n':>3} {'recall@10':>9} {'MRR':>6}")
    for t, s in out["by_type"].items():
        print(f"{t:<14} {s['n']:>3} {s['recall@10']:>9.3f} {s['mrr']:>6.3f}")
    if "two_files_parts" in out:
        s = out["two_files_parts"]
        print(f"{'two_files parts':<14} {s['n']:>3} {s['recall@10']:>9.3f} {s['mrr']:>6.3f}")
    s = out["overall"]
    print(f"{'overall':<14} {s['n']:>3} {s['recall@10']:>9.3f} {s['mrr']:>6.3f}")
    if "single" in out["by_type"]:
        b, s = out["single_baseline"], out["by_type"]["single"]
        print(f"per-document (no file context), single questions over their own file: recall@10 {b['recall@10']:.3f}, "
              f"MRR {b['mrr']:.3f} (notebook: {s['recall@10']:.3f}, {s['mrr']:.3f})")
    print(f"filtered questions with a scope problem: {len(out['scope_problems'])}")
    for query, found in out["scope_problems"].items():
        print(f"  {query!r}: {'; '.join(found)}")
    for q, r in zip(queries, ranks, strict=True):
        if r is None:
            print(f"  missed ({q['type']}): {q['query']!r}")
