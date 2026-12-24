"""Grounded answers in one document (M2c, SPEC §5): accuracy, grounding, abstention and speed of the ask route's
`answer.run`, against the model server (docs/m2c-plan.md, Phase 9).

usage (from backend/, with the model server settings exported, see docs/model-server.md):
  uv run python tools/eval_ask.py [--queries GOLDEN] [--haystack] [--context auto|document|search]
                                  [--context-chars N] [--result FILE | --save-result FILE] [--json OUT]
  uv run python tools/eval_ask.py --doc FILE --queries FILE [same options, no --haystack]
  uv run python tools/eval_ask.py --notebook [--chat] [--queries SET] [--result DIR | --save-result DIR] [--json OUT]

--notebook asks the questions of tests/fixtures/notebook_golden.json of a notebook of ten fixtures through the notebook
chat path (tools/notebook_ask_eval.py); with --chat it runs the scripted conversations of notebook_chat_golden.json
instead, scoring each last answer. --result and --save-result then name a directory with one parse result per file.

Documents, stored parse results and the docintel_eval database as in eval_search.py; the parse is indexed at size
1,000 and every question, answerable or not, goes through answer.run. --context picks the context mode (default
auto: the whole document up to answer.WHOLE_DOC_CHARS, else reranked hits); --context-chars overrides
answer.CONTEXT_CHARS for this run.

Measures:
  accuracy     answerable questions whose answer holds an acceptable `answer` string (each of them for needs_all),
               normalized as quotes are, with a status other than not_found;
  grounding    answers whose citations all verify, and verified citations whose passage holds an `expect` string;
  abstention   not_found on unanswerable questions, and on answerable ones (wrong);
  attribution  each answerable question not answered right with verified citations, at its first failing stage:
                 retrieval   no passage holds the expected strings (then by eval_search.py's stages),
                 context     the reranked hits hold them, but the budget cut them,
                 generation  the passages hold them, but the answer is wrong or not_found,
                 grounding   the answer is right, but its citations don't all verify;
  MIN_SCORE    in search context, for thresholds at the best reranker scores: the answerable questions that would
               become not_found without calling the model, and the unanswerable ones caught;
  speed        p50/p95 of search and generation seconds (after one warm-up question), prompt tokens per character,
               and reply tokens per second.
Fixture runs also print each quote that isn't an exact match, with its score and the passage text it aligns with
(synthetic text, to check QUOTE_MIN by hand), and the questions not answered right. For your own document only
numbers are printed, the JSON holds numbers only, and nothing is written to the repo.
"""

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from eval_search import (
    EVAL_DB,
    FIXTURES,
    REPO,
    _has,
    _norm,
    _parts,
    attribution,
    index,
    parse,
)

SIZE = 1000
ATTRIBUTION = ("retrieval", "context", "generation", "grounding")


def acceptable(q: dict, text: str, normalize) -> bool:
    found = [normalize(a) in normalize(text) for a in q["answer"]]
    return all(found) if q.get("needs_all") else any(found)


def pcts(xs: list[float]) -> dict:
    if len(xs) < 2:
        return {"p50": round(xs[0], 3) if xs else None, "p95": round(xs[0], 3) if xs else None}
    return {"p50": round(statistics.median(xs), 3), "p95": round(statistics.quantiles(xs, n=20)[18], 3)}


def ask(session, chunk_set, response, q: dict, context: str, answer, show: list[str] | None) -> tuple[dict, list]:
    """One question's record (numbers only) and its passages' normalized contents."""
    from rapidfuzz import fuzz

    try:
        a = answer.run(session, chunk_set, q["query"], lambda: response, context)
    except answer.AnswerFailed as e:  # its message holds no text
        return {"type": q.get("type", "other"), "answerable": q.get("answerable", True), "status": "failed",
                "reason": str(e)}, []
    contents = [_norm(p.content) for p in a.passages]
    reply = a.reply
    rec = {
        "type": q.get("type", "other"), "answerable": q.get("answerable", True), "status": a.status,
        "confidence": a.confidence, "context": a.context, "passages": len(a.passages),
        "best": round(a.passages[0].score, 4) if a.context == "search" and a.passages else None,
        "search_s": round(a.search_s, 3), "generate_s": round(a.generate_s, 3) if reply else None,
        "prompt_chars": len(answer.prompt(a.passages, q["query"])) if reply else None,
        "prompt_tokens": reply.prompt_tokens if reply else None,
        "completion_tokens": reply.completion_tokens if reply else None,
        "citations": len(a.citations), "verified": sum(c.match is not None for c in a.citations), "fuzzy": [],
    }
    for c in a.citations:
        if c.match == "exact" or not 1 <= c.passage <= len(a.passages):
            continue
        quote, passage = answer.normalize(c.quote), answer.normalize(a.passages[c.passage - 1].content)
        aligned = fuzz.partial_ratio_alignment(quote, passage)
        score = round(aligned.score, 1) if aligned else 0.0
        rec["fuzzy"].append({"score": score, "match": c.match})
        if show is not None and aligned:
            show.append(f"  {c.match or 'unverified'} {score:.1f}: quote {c.quote[:200]!r}\n"
                        f"{'':>8}passage {passage[aligned.dest_start:aligned.dest_end][:200]!r}")
    if rec["answerable"]:
        parts = _parts(q)
        expect = [x for p in parts for x in p]
        rec["held"] = all(_has(contents, p) for p in parts)
        rec["right"] = a.status != "not_found" and acceptable(q, a.answer or "", answer.normalize)
        rec["relevant"] = sum(c.match is not None and _has([contents[c.passage - 1]], expect) for c in a.citations)
    return rec, contents


def stage(rec: dict) -> str | None:
    """The attribution of an answerable question, before retrieval and context are told apart."""
    if not rec["answerable"] or rec["status"] == "failed" or (rec["right"] and rec["status"] == "verified"):
        return None
    if rec["right"]:
        return "grounding"
    return "generation" if rec["held"] else "retrieval"


def summary(records: list[dict], context: str) -> dict:
    ans = [r for r in records if r["answerable"]]
    un = [r for r in records if not r["answerable"]]
    answered = [r for r in records if r["status"] in ("verified", "unverified")]
    verified = sum(r.get("verified", 0) for r in ans)
    replies = [r for r in records if r.get("prompt_tokens")]
    out = {
        "accuracy": round(sum(r.get("right", False) for r in ans) / len(ans), 3) if ans else None,
        "right": sum(r.get("right", False) for r in ans), "answerable": len(ans), "unanswerable": len(un),
        "failed": sum(r["status"] == "failed" for r in records),
        "grounded": round(sum(r["status"] == "verified" for r in answered) / len(answered), 3) if answered else None,
        "verified_relevant": round(sum(r.get("relevant", 0) for r in ans) / verified, 3) if verified else None,
        "low_confidence": sum(r.get("confidence") == "low" and r["status"] == "verified" for r in records),
        "abstain_unanswerable": round(sum(r["status"] == "not_found" for r in un) / len(un), 3) if un else None,
        "not_found_answerable": round(sum(r["status"] == "not_found" for r in ans) / len(ans), 3) if ans else None,
        "attribution": dict(Counter(r["stage"] for r in ans if r.get("stage"))),
        "by_type": {},
        "search_s": pcts([r["search_s"] for r in records if "search_s" in r]),
        "generate_s": pcts([r["generate_s"] for r in replies]),
    }
    for t in sorted({r["type"] for r in records}):
        rs = [r for r in records if r["type"] == t]
        right = sum(r.get("right", False) for r in rs) if rs[0]["answerable"] else None
        out["by_type"][t] = {"n": len(rs), "right": right, "not_found": sum(r["status"] == "not_found" for r in rs),
                             "verified": sum(r["status"] == "verified" for r in rs),
                             "stages": dict(Counter(r["stage"] for r in rs if r.get("stage")))}
    if replies:
        chars, tokens = [r["prompt_chars"] for r in replies], [r["prompt_tokens"] for r in replies]
        out["tokens_per_char"] = round(sum(tokens) / sum(chars), 4)
        if len(set(chars)) > 1:
            fit = statistics.linear_regression(chars, tokens)
            out["tokens_fit"] = {"per_char": round(fit.slope, 4), "fixed": round(fit.intercept, 1)}
        out["prompt_tokens"] = {"max": max(tokens), **pcts([float(t) for t in tokens])}
        rates = [r["completion_tokens"] / r["generate_s"] for r in replies if r["generate_s"]]
        out["reply_tokens_per_s"] = {"p50": round(statistics.median(rates), 1), "min": round(min(rates), 1)}
        out["seconds_for_1024_tokens_at_min"] = round(1024 / min(rates), 1)
    if context == "search":
        best = [r for r in records if r.get("best") is not None]
        rows = []
        for t in sorted({r["best"] for r in best if not r["answerable"]}):
            t += 0.0001  # just above an unanswerable question's best score: it is caught
            lost = [r for r in best if r["answerable"] and r["best"] < t]
            rows.append({"threshold": round(t, 4), "unanswerable_caught": sum(not r["answerable"] for r in best
                                                                                if r["best"] < t),
                         "answerable_lost": len(lost), "right_lost": sum(r.get("right", False) for r in lost),
                         "not_found_answerable": round(sum(r["best"] < t or r["status"] == "not_found"
                                                           for r in best if r["answerable"]) / len(ans), 3)})
        out["min_score"] = rows
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--doc", type=Path, help="a document of your own (needs --queries)")
    parser.add_argument("--queries", type=Path, help="questions in search_golden.json's format (default: that file)")
    parser.add_argument("--haystack", action="store_true", help="search_golden.json over manual.pdf (200 pages)")
    parser.add_argument("--result", type=Path, help="a stored parse result to use instead of parsing")
    parser.add_argument("--save-result", type=Path, help="store the parse result made here")
    parser.add_argument("--context", choices=("auto", "document", "search"), help="the context mode (default auto); not with --notebook")
    parser.add_argument("--context-chars", type=int, help="override answer.CONTEXT_CHARS for this run")
    parser.add_argument("--notebook", action="store_true", help="the notebook golden set, through the notebook chat path")
    parser.add_argument("--chat", action="store_true", help="with --notebook: the scripted conversations, last turn scored")
    parser.add_argument("--database-url", default=EVAL_DB, help="must name a database ending in _eval")
    parser.add_argument("--json", type=Path, help="also write the scores here")
    args = parser.parse_args()

    if args.chat and not args.notebook:
        sys.exit("--chat goes with --notebook.")
    if args.notebook and args.context:
        parser.error("--context does not go with --notebook: the notebook path always reads reranked hits.")
    args.context = args.context or "auto"
    if args.notebook and (args.doc or args.haystack):
        sys.exit("--notebook runs its own golden set: no --doc or --haystack.")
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
    from lexer_studio.retrieval import answer
    from lexer_studio.retrieval.chunking import entries
    from lexer_studio.schema import ParseResponse

    if not engine.url.database.endswith("_eval"):  # lexer_studio was imported (by a caller) before the line above
        sys.exit(f"The database engine names {engine.url.database!r}, not an _eval database: import nothing from "
                 f"lexer_studio before main() runs.")
    if not (settings.embedding_url and settings.reranker_url and settings.vlm_url):
        sys.exit("Set LEXER_STUDIO_EMBEDDING_URL, LEXER_STUDIO_RERANKER_URL and LEXER_STUDIO_VLM_URL first (docs/model-server.md).")
    if args.context_chars:
        answer.CONTEXT_CHARS = args.context_chars
    if args.notebook:
        import notebook_ask_eval  # next to this file: its directory leads sys.path when this is run as a script

        return notebook_ask_eval.run(args, parse)
    golden = json.loads(golden_path.read_text())
    queries = golden["queries"]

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
    out = entries(response, SIZE)
    vectors = []
    for i in range(0, len(out), models.BATCH):
        vectors += models.embed([e.embed for e in out[i : i + models.BATCH]]).vectors
    chars = sum(len(e.content) for e in out if e.kind == "chunk")
    name = "your document" if own else ("manual.pdf (haystack)" if args.haystack else golden["fixture"])
    n_ans = sum(q.get("answerable", True) for q in queries)
    print(f"{name}: {pages} pages; {len(out)} entries, {chars:,} characters of chunks; context {args.context}, "
          f"budget {answer.CONTEXT_CHARS:,}; {n_ans} answerable and {len(queries) - n_ans} unanswerable questions")

    Base.metadata.drop_all(engine)
    init_db()
    show = None if own else []
    records = []
    try:
        with SessionLocal() as session:
            chunk_set = index(session, out, vectors, SIZE, pages, 1)
            try:  # warm-up: connections and plans
                answer.run(session, chunk_set, queries[0]["query"], lambda: response, args.context)
            except answer.AnswerFailed:
                pass
            started = time.perf_counter()
            for q in queries:
                rec, contents = ask(session, chunk_set, response, q, args.context, answer, show)
                if rec["status"] != "failed":
                    rec["stage"] = stage(rec)
                    if rec["stage"] == "retrieval":
                        found = attribution(session, chunk_set, response, out, [q], [contents])[0][0]
                        # the reranker keeps all it sees: a relevant entry in the fused list is in the reranked
                        # hits, so if it isn't among the passages, the budget cut it
                        cut = found == "rerank" and rec["context"] == "search"
                        rec["stage"], rec["retrieval"] = ("context", None) if cut else ("retrieval", found)
                records.append(rec)
            took = time.perf_counter() - started
    finally:
        Base.metadata.drop_all(engine)  # an own document's text stays no longer than the run

    context = next((r["context"] for r in records if "context" in r), args.context)
    report = {"document": name, "pages": pages, "entries": len(out), "chunk_chars": chars, "context": context,
              "context_chars": answer.CONTEXT_CHARS, "seconds": round(took, 1), **summary(records, context),
              "records": records}
    s = report
    print(f"context {context}; {len(records)} questions in {took:.0f}s ({s['failed']} failed replies)\n")
    print(f"accuracy        {s['accuracy']:.3f}  ({s['right']} of {s['answerable']} answerable)")
    if s["grounded"] is not None:
        print(f"grounded        {s['grounded']:.3f}  (answers whose citations all verify)")
    if s["verified_relevant"] is not None:
        print(f"relevant quotes {s['verified_relevant']:.3f}  (verified citations whose passage holds an expect string)")
    print(f"low confidence  {s['low_confidence']} verified answers")
    if s["abstain_unanswerable"] is not None:
        print(f"abstains        {s['abstain_unanswerable']:.3f}  (not_found on {s['unanswerable']} unanswerable)")
    print(f"wrong not_found {s['not_found_answerable']:.3f}  (on answerable)")
    print("attribution     " + ", ".join(f"{k} {s['attribution'].get(k, 0)}" for k in ATTRIBUTION))
    retrieval = Counter(r["retrieval"] for r in records if r.get("retrieval"))
    if retrieval:
        print("retrieval by stage: " + ", ".join(f"{k} {v}" for k, v in sorted(retrieval.items())))
    print(f"\n{'type':<13} {'n':>3} {'right':>5} {'n/f':>4} {'verif':>5}  stages")
    for t, c in s["by_type"].items():
        right = "-" if c["right"] is None else c["right"]
        stages = ", ".join(f"{k} {v}" for k, v in sorted(c["stages"].items()))
        print(f"{t:<13} {c['n']:>3} {right:>5} {c['not_found']:>4} {c['verified']:>5}  {stages}")
    print(f"\nsearch     p50 {s['search_s']['p50']}s  p95 {s['search_s']['p95']}s")
    print(f"generation p50 {s['generate_s']['p50']}s  p95 {s['generate_s']['p95']}s")
    if "tokens_per_char" in s:
        fit = s.get("tokens_fit")
        print(f"prompt tokens per character {s['tokens_per_char']}"
              + (f" (fit: {fit['per_char']} per character + {fit['fixed']})" if fit else "")
              + f"; prompt tokens max {s['prompt_tokens']['max']}, p95 {s['prompt_tokens']['p95']}")
        print(f"reply tokens per second p50 {s['reply_tokens_per_s']['p50']}, min {s['reply_tokens_per_s']['min']}: "
              f"a 1,024-token reply takes {s['seconds_for_1024_tokens_at_min']}s at the slowest")
    if s.get("min_score"):
        print(f"\nMIN_SCORE {'threshold':>9} {'caught':>6} {'lost':>5} {'right lost':>10} {'not_found':>9}")
        for row in s["min_score"]:
            print(f"{'':<9} {row['threshold']:>9.4f} {row['unanswerable_caught']:>6} {row['answerable_lost']:>5} "
                  f"{row['right_lost']:>10} {row['not_found_answerable']:>9.3f}")
    if show is not None:
        fuzzy = [r for r in records for _ in r.get("fuzzy", [])]
        print(f"\nquotes not matched exactly: {len(fuzzy)}" + ("\n" + "\n".join(show) if show else ""))
        for q, r in zip(queries, records, strict=True):
            if r.get("stage") or (not r["answerable"] and r["status"] != "not_found") or r["status"] == "failed":
                what = r.get("stage") or ("answered" if r["status"] != "failed" else f"failed: {r['reason']}")
                print(f"  {what} ({r['status']}): {q['query']!r}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
