"""Broad questions over a notebook of real documents: summaries, key terms, explanations, comparisons
(docs/notebook-plan.md, N7). The golden sets of notebook_ask_eval.py look for one string, so a one-line answer gets
full marks there; here an answer is scored by how many of a question's key points it states.

usage (from backend/; `run` needs the model server settings exported, see docs/model-server.md):
  uv run python tools/notebook_broad_eval.py check DIR [LABELS.json ...]
  uv run python tools/notebook_broad_eval.py run DIR --split dev|check --answers OUT.jsonl [--workers N] [--ids ID,...]
  uv run python tools/notebook_broad_eval.py score DIR --answers OUT.jsonl [--json OUT]

DIR is outside the repo, since the documents are real and so are the answers:
  docs.json          id, split (dev or check), path in the notebook, name, pages, licence
  text/<id>.txt      the PDF's own text layer by page ("=== PAGE n"): labels come from it, never from our parser
  parsed/<id>.json   the stored parse result that `run` indexes
  labels/*.json      {"questions": [...]}, each with:
    id, type (TYPES), files (ids of the documents that answer it), question, ticked (only those files are in scope)
    points           the facts a good answer states, each with `point` (one sentence in our own words), `accept` (groups
                     of alternatives: the answer holds the point when it has one string of every group), `file` (for
                     a question over several files), `pages`, and `evidence` (words copied from those pages)
    answerable       false for what the files do not cover; such a question has no points

Tune on the dev split only. The check split is other documents, for a last look at a change.

Measures: coverage (the mean share of a question's points that its answer states), abstention (not_found where the
files do not cover the question, and wrongly where they do), the share of an answer's numbers that are in none of the
question's files, answer length, quotes that were verified, and seconds. `score` needs no model server: an answer file
can be scored again after a label is fixed.
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for notebook_eval, however this file was started

EVAL_DB = "postgresql+psycopg://postgres@localhost:5433/docintel_eval"
TYPES = ("summary", "terms", "explain", "steps", "compare", "results", "reasons", "cross_file", "unanswerable")
POINTS = range(3, 15)  # how many an answerable question has
SIZE = 1000


# --- matching --------------------------------------------------------------------------------------------------

_WRAPPING = re.compile(r"\\(?:text|mathrm|mathbf|mathit|mathcal|operatorname)(?![a-z])")
_COMMAND = re.compile(r"\\(?:left|right|cdot|times)(?![a-z])")
_DASHES = str.maketrans({c: "-" for c in "‐‑‒–—―−"})


def norm(text: str) -> str:
    """For comparing an answer with a point: case, Markdown, LaTeX wrapping, hyphens and digit grouping removed."""
    text = unicodedata.normalize("NFKC", text.translate(_DASHES)).casefold().translate(_DASHES)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", _COMMAND.sub(" ", _WRAPPING.sub("", text)))
    text = re.sub(r"[*_`{}\\$^()|]", "", text).replace("-", " ")
    return " ".join(text.split())


def has(needle: str, normed: str) -> bool:
    """The normalized text holds the string at the start of a word. A word may go on (so a stem matches its
    inflections), a number may not: 8 is neither in 28.8 nor in 8.5."""
    n = norm(needle)
    end = r"(?![0-9]|[.][0-9])" if n[-1:].isdigit() else ""
    return bool(n) and re.search(r"(?<![a-z0-9])(?<![0-9][.])" + re.escape(n) + end, normed) is not None


def holds(point: dict, normed: str) -> bool:
    return all(any(has(a, normed) for a in group) for group in point["accept"])


def numbers(text: str) -> list[str]:
    """The numbers of two digits or more in a text, as norm leaves them."""
    return [n for n in re.findall(r"\d+(?:\.\d+)?", norm(text)) if len(n.replace(".", "")) > 1]


# --- the labels ------------------------------------------------------------------------------------------------


def load_docs(root: Path) -> dict[str, dict]:
    return {d["id"]: d for d in json.loads((root / "docs.json").read_text())}


def load_labels(root: Path, files: list[Path] | None = None) -> list[dict]:
    return [q for f in files or sorted((root / "labels").glob("*.json")) for q in json.loads(f.read_text())["questions"]]


def load_pages(root: Path, doc_id: str) -> list[str]:
    return re.split(r"\n=== PAGE \d+\n", (root / "text" / f"{doc_id}.txt").read_text())[1:]


def _squash(text: str) -> str:
    """For finding evidence in a text layer, whose line breaks and hyphens are not the reader's."""
    return re.sub(r"[\s\-]", "", unicodedata.normalize("NFKC", text.translate(_DASHES)).casefold().translate(_DASHES))


def problems(questions: list[dict], docs: dict[str, dict], pages: dict[str, list[str]]) -> list[str]:
    """What is wrong with the labels. Each point's evidence must be on its pages, its own sentence must match its
    `accept` strings, and the question alone must not."""
    out, ids, asked = [], set(), set()
    for q in questions:
        where = q.get("id") or repr(q.get("question", ""))[:60]
        bad = lambda what, at=where: out.append(f"{at}: {what}")
        if where in ids:
            bad("another question has this id")
        ids.add(where)
        text = norm(q.get("question") or "")
        if not text or text in asked:
            bad("a question that no other has is needed")
        asked.add(text)
        if q.get("type") not in TYPES:
            bad(f"type is one of {', '.join(TYPES)}")
        files = q.get("files") or []
        if not files or not set(files) <= set(docs):
            bad("files are ids of docs.json")
            continue
        if len({docs[f]["split"] for f in files}) > 1:
            bad("files are of one split")
        if (q.get("type") == "cross_file") != (len(files) > 1):
            bad("a cross_file question, and no other, has several files")
        points = q.get("points") or []
        if (q.get("type") == "unanswerable") != (q.get("answerable") is False) or (q.get("answerable") is False and points):
            bad("an unanswerable question has answerable: false and no points")
        if q.get("answerable") is False:
            continue
        if len(points) not in POINTS:
            bad(f"{len(points)} points, not {POINTS.start} to {POINTS.stop - 1}")
        for i, p in enumerate(points, 1):
            at = f"{where} point {i}"
            accept = p.get("accept")
            if not (p.get("point") and accept and all(g and all(isinstance(a, str) and norm(a) for a in g) for g in accept)):
                bad("needs a point and accept groups of strings", at)
                continue
            doc_id = p.get("file", files[0])
            if doc_id not in files or (len(files) > 1 and "file" not in p):
                bad("file is one of the question's files", at)
                continue
            if not p.get("pages") or not all(1 <= n <= docs[doc_id]["pages"] for n in p["pages"]):
                bad("pages are pages of the file", at)
                continue
            evidence = _squash(p.get("evidence") or "")
            if len(evidence) < 12 or evidence not in _squash("".join(pages[doc_id][n - 1] for n in sorted(p["pages"]))):
                bad(f"evidence is not on page {p['pages']}", at)
            if not holds(p, norm(p["point"])):
                bad("the point's own sentence does not match accept", at)
            if holds(p, text):
                bad("the question itself matches accept", at)
    return out


# --- scoring ---------------------------------------------------------------------------------------------------


def score(q: dict, rec: dict, file_text: str) -> dict:
    """One answer's numbers. `rec` is a line of the answers file, `file_text` the text of the question's files."""
    answer = rec["answer"] or ""
    out = {
        "id": q["id"], "type": q["type"], "answerable": q.get("answerable", True), "status": rec["status"],
        "chars": len(answer), "seconds": rec["seconds"], "quotes": rec["quotes"], "quotes_verified": rec["quotes_verified"],
    }
    held = norm(answer)
    if out["answerable"]:
        missed = [i for i, p in enumerate(q["points"], 1) if not holds(p, held)]
        out |= {"points": len(q["points"]), "missed": missed, "coverage": 1 - len(missed) / len(q["points"])}
    given = numbers(answer)
    body = norm(file_text)
    out |= {"numbers": len(given), "numbers_unknown": [n for n in given if not has(n, body) and n not in body.replace(" ", "")]}
    return out


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _at(values: list[float], share: float) -> float | None:
    return round(sorted(values)[min(len(values) - 1, int(len(values) * share))], 1) if values else None


def summarize(scores: list[dict]) -> dict:
    ans = [s for s in scores if s["answerable"]]
    un = [s for s in scores if not s["answerable"]]
    answered = [s for s in scores if s["status"] in ("verified", "unverified")]
    given, quotes = sum(s["numbers"] for s in answered), sum(s["quotes"] for s in answered)
    by_type = defaultdict(list)
    for s in ans:
        by_type[s["type"]].append(s["coverage"])
    return {
        "questions": len(scores), "answerable": len(ans), "unanswerable": len(un),
        "coverage": _mean([s["coverage"] for s in ans]),
        "coverage_by_type": {t: [len(by_type[t]), _mean(by_type[t])] for t in TYPES if t in by_type},
        "half_or_more": _mean([s["coverage"] >= 0.5 for s in ans]),
        "abstains": _mean([s["status"] == "not_found" for s in un]),
        "wrong_not_found": _mean([s["status"] == "not_found" for s in ans]),
        "failed": sum(s["status"] == "failed" for s in scores),
        "numbers_unknown": round(sum(len(s["numbers_unknown"]) for s in answered) / given, 3) if given else None,
        "quotes_verified": round(sum(s["quotes_verified"] for s in answered) / quotes, 3) if quotes else None,
        "chars_p50": _at([s["chars"] for s in answered], 0.5),
        "seconds_p50": _at([s["seconds"] for s in scores], 0.5), "seconds_p95": _at([s["seconds"] for s in scores], 0.95),
    }


# --- the run ---------------------------------------------------------------------------------------------------


def run(root: Path, split: str, answers: Path, workers: int, only: set[str] | None) -> None:
    """Ask the split's questions of a notebook of its files, one conversation each, and append each answer to
    `answers` as it comes. A question the file already answers is skipped, so a run that was cut off resumes."""
    import httpx
    import notebook_eval

    from lexer_studio.config import settings
    from lexer_studio.db import Base, SessionLocal, engine, init_db
    from lexer_studio.gpu.models import ModelServerUnavailable
    from lexer_studio.schema import ParseResponse

    docs = {i: d for i, d in load_docs(root).items() if d["split"] == split}
    questions = [q for q in load_labels(root) if q["files"][0] in docs and (only is None or q["id"] in only)]
    done = {json.loads(line)["id"] for line in answers.read_text().splitlines()} if answers.is_file() else set()
    questions = [q for q in questions if q["id"] not in done]
    if not questions:
        return print("nothing left to ask")
    responses = {d["path"]: ParseResponse.model_validate_json((root / "parsed" / f"{i}.json").read_text())
                 for i, d in docs.items()}
    stop = threading.Event()

    def keep_alive():  # Modal stops a container whose last new request is a minute old, even with one running
        while not stop.wait(15):
            try:
                httpx.get(f"{settings.vlm_url.rstrip('/')}/health", timeout=10,
                          headers={"Authorization": f"Bearer {settings.model_api_key}"})
            except httpx.HTTPError:
                pass

    threading.Thread(target=keep_alive, daemon=True).start()
    Base.metadata.drop_all(engine)
    init_db()
    try:
        with SessionLocal() as session:
            built = notebook_eval._index(session, list(docs.values()), responses, True, SIZE)
            built = {"org": built["org"].id, "notebook": built["notebook"].id, "ids": built["ids"]}
        lock = threading.Lock()

        def one(q: dict) -> None:
            for wait in (5, 20, 60, None):  # a container that Modal replaced takes about a minute to come back
                try:
                    rec = _ask(q, built, docs, responses)
                    break
                except ModelServerUnavailable:
                    if wait is None:
                        raise
                    time.sleep(wait)
            with lock, answers.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, questions))
    finally:
        stop.set()
        Base.metadata.drop_all(engine)  # nothing of the run stays in the database
    print(f"{len(questions)} answers written to {answers}")


def _ask(q: dict, built: dict, docs: dict, responses: dict) -> dict:
    """The question in a conversation of its own, as the message route posts it."""
    from lexer_studio import chat, notebooks
    from lexer_studio.db import SessionLocal
    from lexer_studio.retrieval.answer import AnswerFailed

    path_of = {doc_id: path for path, doc_id in built["ids"].items()}
    ticked = [built["ids"][docs[f]["path"]] for f in q["files"]] if q.get("ticked") else None
    rec = {"id": q["id"], "question": q["question"], "status": "failed", "answer": None, "quotes": 0, "quotes_verified": 0}
    with SessionLocal() as session:
        conversation_id = chat.create(session, built["org"], built["notebook"]).id
        started = time.perf_counter()
        conversation, history = chat.begin(session, built["org"], built["notebook"], conversation_id)
        in_scope = notebooks.scope(session, built["org"], built["notebook"], ticked, [])
        try:
            sent = chat.post(session, conversation, history, in_scope, chat.Posted(q["question"], ticked, None, []),
                             lambda chunk_set: responses[path_of[chunk_set.document_id]])
        except AnswerFailed as e:
            return rec | {"error": str(e), "seconds": round(time.perf_counter() - started, 2)}
        citations = sent.out.citations
        return rec | {
            "status": sent.out.status, "answer": sent.out.answer, "seconds": round(time.perf_counter() - started, 2),
            "quotes": len(citations), "quotes_verified": sum(c.match is not None for c in citations),
            "passages": len(sent.out.passages),
            "citations": [{"quote": c.quote, "match": c.match, "passage": sent.out.passages[c.passage - 1].content}
                          for c in citations if 1 <= c.passage <= len(sent.out.passages)],
            "reply_tokens": sent.out.reply.completion_tokens if sent.out.reply else 0,
            "prompt_tokens": sent.out.reply.prompt_tokens if sent.out.reply else 0,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "run", "score"))
    parser.add_argument("root", type=Path, metavar="DIR")
    parser.add_argument("labels", type=Path, nargs="*", help="with check: these label files only")
    parser.add_argument("--split", choices=("dev", "check"))
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="questions asked at a time (1 to measure seconds)")
    parser.add_argument("--ids", help="only these questions, separated by commas")
    parser.add_argument("--json", type=Path, help="with score: also write the scores here")
    parser.add_argument("--database-url", default=EVAL_DB, help="must name a database ending in _eval")
    args = parser.parse_args()
    docs = load_docs(args.root)

    if args.command == "check":
        questions = load_labels(args.root, args.labels or None)
        found = problems(questions, docs, {i: load_pages(args.root, i) for q in questions for i in q.get("files", []) if i in docs})
        print("\n".join(found))
        counts = defaultdict(int)
        for q in questions:
            counts[q.get("type")] += 1
        print(f"{len(questions)} questions, {sum(len(q.get('points') or []) for q in questions)} points, {dict(counts)}; "
              f"{len(found)} problems")
        sys.exit(bool(found))

    if not args.answers:
        parser.error("--answers is needed")
    if args.command == "run":
        if not args.split:
            parser.error("--split is needed")
        if not args.database_url.rsplit("/", 1)[-1].endswith("_eval"):
            sys.exit("--database-url must name a database ending in _eval: its tables are dropped.")
        os.environ["LEXER_STUDIO_DATABASE_URL"] = args.database_url  # before lexer_studio reads its settings
        from lexer_studio.db import engine

        if not engine.url.database.endswith("_eval"):
            sys.exit("lexer_studio was imported before main() ran: its engine is not on the _eval database.")
        return run(args.root, args.split, args.answers, args.workers, set(args.ids.split(",")) if args.ids else None)

    labels = {q["id"]: q for q in load_labels(args.root)}
    texts = {i: "\n".join(load_pages(args.root, i)) for i in docs}
    records = [json.loads(line) for line in args.answers.read_text().splitlines()]
    if stale := [r["id"] for r in records if r["id"] not in labels or labels[r["id"]]["question"] != r["question"]]:
        sys.exit(f"The labels no longer ask what was answered; delete these lines and run again: {', '.join(stale)}")
    scores = [score(labels[r["id"]], r, "\n".join(texts[f] for f in labels[r["id"]]["files"])) for r in records]
    report = summarize(scores)
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report | {"scores": scores}, indent=2))


if __name__ == "__main__":
    main()
