"""Answers over a notebook (docs/notebook-plan.md N4), run through `tools/eval_ask.py --notebook [--chat]`.

Without --chat every question of tests/fixtures/notebook_golden.json goes through the notebook chat path, one question
to a conversation of its own: `chat.post` (search over the files in scope, the M2c prompt, quote check and block
location, store). Scored: answer accuracy (an acceptable string from `answers` is in the answer text, normalized as
eval_ask normalizes quotes, and the status is not not_found), abstention (an unanswerable question is not_found;
an answerable one is not_found, which is wrong), and the share of answers that are verified, overall and per type.

With --chat each scripted conversation of tests/fixtures/notebook_chat_golden.json (2 or 3 messages, the last a
follow-up that needs the earlier ones) is posted message by message to one conversation, so the rewrite sees what the
model answered before. Only the last answer is scored: as above, and whether a verified citation is of the expected file.

--queries FILE takes another set with its own files, questions and `conversations`: tests/fixtures/notebook_check.json
checks a prompt change on files and questions it was not written against.

The notebook is built in the _eval database as N3's eval builds it (notebook_eval._index, file context on). Nothing
is written to the repo. Everything above `run` is pure: no lexer_studio, no model server.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for notebook_eval, however this file was started
import notebook_eval  # noqa: E402

CHAT_GOLDEN = notebook_eval.FIXTURES / "notebook_chat_golden.json"
SIZE = 1000


# --- the golden sets -------------------------------------------------------------------------------------------


def load_golden(path: Path = notebook_eval.GOLDEN) -> dict:
    """N3's golden set, checked, and each answerable question's `answers` as well."""
    golden = notebook_eval.load_golden(path)
    check_answers(golden)
    return golden


def check_answers(golden: dict) -> None:
    """Raises ValueError naming the first question without usable `answers`: a list of strings, any one of which is
    acceptable; for a two_files question one such list per part."""
    for i, q in enumerate(golden["queries"]):
        if q.get("answerable") is False:
            continue
        answers = q.get("answers")
        if q["type"] == "two_files":
            if not (isinstance(answers, list) and len(answers) == len(q["expect"]) and all(_strings(a) for a in answers)):
                raise ValueError(f"queries[{i}]: a two_files question has a nonempty list of strings per part")
        elif not _strings(answers):
            raise ValueError(f"queries[{i}]: answers is a nonempty list of strings")


def load_chat_golden(golden: dict, path: Path = CHAT_GOLDEN) -> dict:
    chat = json.loads(path.read_text())
    check_chat_golden(chat, golden)
    return chat


def check_chat_golden(chat: dict, golden: dict) -> None:
    """Raises ValueError naming the first conversation that is not 2 or 3 messages with acceptable answers and a
    file of the notebook."""
    paths = {f["path"] for f in golden["files"]}
    names = set()
    for i, c in enumerate(chat["conversations"]):
        where = f"conversations[{i}]"
        if not (isinstance(c.get("name"), str) and c["name"] and c["name"] not in names):
            raise ValueError(f"{where}: a name that no other conversation has")
        names.add(c["name"])
        if not (_strings(c.get("turns")) and 2 <= len(c["turns"]) <= 3):
            raise ValueError(f"{where}: turns are 2 or 3 messages")
        if not _strings(c.get("answers")):
            raise ValueError(f"{where}: answers is a nonempty list of strings")
        if c.get("expect_file") not in paths:
            raise ValueError(f"{where}: expect_file is a file of the notebook")


def _strings(value) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(x, str) and x.strip() for x in value)


# --- scoring ---------------------------------------------------------------------------------------------------


def acceptable(q: dict, text: str, normalize) -> bool:
    """The answer holds an acceptable string: any one of `answers`, or for a two_files question any one of each
    part's list. `normalize` is answer.normalize, as eval_ask uses it."""
    held = normalize(text)
    groups = q["answers"] if isinstance(q["answers"][0], list) else [q["answers"]]
    return all(any(normalize(a) in held for a in group) for group in groups)


def record(q: dict, status: str, text: str | None, normalize, cited: list[str] | None = None) -> dict:
    """One question's numbers. `status` is verified, unverified, not_found or failed (the model's reply was
    unusable); `cited` (chat only) the paths of the files its verified citations are of."""
    rec = {"type": q.get("type", "other"), "answerable": q.get("answerable", True), "status": status}
    if rec["answerable"]:
        rec["right"] = status not in ("not_found", "failed") and acceptable(q, text or "", normalize)
    if cited is not None:
        rec["file"] = q["expect_file"] in cited
    return rec


def _rate(n: int, of: int) -> float | None:
    return round(n / of, 3) if of else None


def summarize(records: list[dict]) -> dict:
    """Accuracy over the answerable questions; abstention on the unanswerable ones and the wrong abstention on the
    answerable ones; the share of answers (not not_found) that are verified; each also by type."""
    ans = [r for r in records if r["answerable"]]
    un = [r for r in records if not r["answerable"]]
    answered = [r for r in records if r["status"] in ("verified", "unverified")]
    out = {
        "n": len(records), "answerable": len(ans), "unanswerable": len(un),
        "accuracy": _rate(sum(r["right"] for r in ans), len(ans)),
        "abstain_unanswerable": _rate(sum(r["status"] == "not_found" for r in un), len(un)),
        "not_found_answerable": _rate(sum(r["status"] == "not_found" for r in ans), len(ans)),
        "verified": _rate(sum(r["status"] == "verified" for r in answered), len(answered)),
        "failed": sum(r["status"] == "failed" for r in records), "by_type": {},
    }
    if any("file" in r for r in records):
        out["file_cited"] = _rate(sum(r["file"] for r in records), len(records))
    by_type = defaultdict(list)
    for r in records:
        by_type[r["type"]].append(r)
    for t, rs in by_type.items():
        out["by_type"][t] = {
            "n": len(rs), "right": sum(r.get("right", False) for r in rs) if rs[0]["answerable"] else None,
            "not_found": sum(r["status"] == "not_found" for r in rs), "verified": sum(r["status"] == "verified" for r in rs),
        }
    return out


# --- the run ---------------------------------------------------------------------------------------------------


def run(args, parse) -> None:
    """Called by eval_ask.main once the _eval database is set and lexer_studio imported. `parse` is eval_search.parse."""
    from lexer_studio.config import settings
    from lexer_studio.db import Base, SessionLocal, engine, init_db

    if not (settings.embedding_url and settings.reranker_url and settings.vlm_url):
        sys.exit("Set LEXER_STUDIO_EMBEDDING_URL, LEXER_STUDIO_RERANKER_URL and LEXER_STUDIO_VLM_URL first (docs/model-server.md).")
    golden = load_golden(args.queries or notebook_eval.GOLDEN)
    chat = load_chat_golden(golden, args.queries or CHAT_GOLDEN) if args.chat else None
    responses = notebook_eval.read_responses(golden["files"], args, parse)

    Base.metadata.drop_all(engine)
    init_db()
    try:
        with SessionLocal() as session:
            report = evaluate(session, golden, responses, chat)
    finally:
        Base.metadata.drop_all(engine)  # nothing of the run stays in the database
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))


def evaluate(session, golden: dict, responses: dict, chat: dict | None = None, size: int = SIZE) -> dict:
    """Index the files as a notebook (file context on), run the questions, or with `chat` its conversations, print and
    return the scores. `responses`: file path -> its ParseResponse. Needs the model server."""
    from lexer_studio.retrieval import answer

    built = notebook_eval._index(session, golden["files"], responses, True, size)
    path_of = {doc_id: path for path, doc_id in built["ids"].items()}

    def read(chunk_set):  # the stored parse result of the file the set indexes
        return responses[path_of[chunk_set.document_id]]

    records, names = [], []
    if chat is None:
        for q in golden["queries"]:
            sent = _send(session, built, [q["query"]], read, q.get("document_paths"), q.get("filters"))
            records.append(_record(q, sent, path_of, answer.normalize, None))
            names.append(q["query"])
    else:
        for c in chat["conversations"]:
            sent = _send(session, built, c["turns"], read)
            records.append(_record({**c, "type": "chat"}, sent, path_of, answer.normalize, c))
            names.append(c["name"])
    report = summarize(records) | {"files": len(golden["files"]), "chat": chat is not None, "records": records}
    _print(report, records, names)
    return report


def _send(session, built, messages: list[str], read, document_paths=None, filters=None):
    """The messages posted in turn to a new conversation of the notebook; the last one's `chat.Sent`, or None when the
    model's reply to any of them was unusable (then nothing of that message is stored)."""
    from lexer_studio import chat, notebooks
    from lexer_studio.retrieval.answer import AnswerFailed

    org_id, notebook_id = built["org"].id, built["notebook"].id
    conversation_id = chat.create(session, org_id, notebook_id).id
    ids = [built["ids"][p] for p in document_paths] if document_paths else None
    valid = notebooks.valid_filters(filters)
    sent = None
    for content in messages:
        conversation, history = chat.begin(session, org_id, notebook_id, conversation_id)
        in_scope = notebooks.scope(session, org_id, notebook_id, ids, valid)
        try:
            sent = chat.post(session, conversation, history, in_scope, chat.Posted(content, ids, filters, valid), read)
        except AnswerFailed:  # its message holds no text
            session.rollback()
            return None
    return sent


def _record(q: dict, sent, path_of: dict, normalize, chat: dict | None) -> dict:
    if sent is None:
        return record(q, "failed", None, normalize, [] if chat else None)
    cited = [path_of[c["document_id"]] for c in sent.message.citations if c["match"]] if chat else None  # verified
    return record(q, sent.out.status, sent.out.answer, normalize, cited)


def _print(s: dict, records: list[dict], names: list[str]) -> None:
    def show(label: str, value) -> None:
        print(f"{label:<16}" + ("-" if value is None else f"{value:.3f}"))

    what = "conversations (last message scored)" if s["chat"] else "questions"
    print(f"\n{s['n']} {what} over {s['files']} files: {s['answerable']} answerable, {s['unanswerable']} unanswerable, "
          f"{s['failed']} failed replies\n")
    show("accuracy", s["accuracy"])
    show("abstains", s["abstain_unanswerable"])
    show("wrong not_found", s["not_found_answerable"])
    show("verified", s["verified"])
    if "file_cited" in s:
        show("file cited", s["file_cited"])
    print(f"\n{'type':<13} {'n':>3} {'right':>5} {'n/f':>4} {'verif':>5}")
    for t, c in s["by_type"].items():
        print(f"{t:<13} {c['n']:>3} {'-' if c['right'] is None else c['right']:>5} {c['not_found']:>4} {c['verified']:>5}")
    for r, name in zip(records, names, strict=True):
        wrong = r["status"] == "failed" or (r["answerable"] and not r["right"]) or (
            not r["answerable"] and r["status"] != "not_found") or r.get("file") is False
        if wrong:
            print(f"  {'failed' if r['status'] == 'failed' else 'wrong'} ({r['type']}, {r['status']}): {name!r}")
