"""The notebook answer eval (tools/notebook_ask_eval.py, run by tools/eval_ask.py --notebook): the golden sets, the
scoring and one whole run on tiny synthetic files with the fake model server. The real run needs the model server and
is not made here."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from tests.conftest import auth  # noqa: F401  (conftest sets the test database before docintel is imported)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))  # as when the tools are run as scripts
import eval_ask  # noqa: E402
import notebook_ask_eval as ask_eval  # noqa: E402
import notebook_eval  # noqa: E402
from docintel.retrieval import answer  # noqa: E402

GENERATED = Path(__file__).parent / "fixtures" / "generated"
norm = notebook_eval.norm
CHECK = notebook_eval.FIXTURES / "notebook_check.json"


@pytest.fixture(scope="module")
def golden() -> dict:
    return ask_eval.load_golden()


@pytest.fixture(scope="module")
def chat_golden(golden) -> dict:
    return ask_eval.load_chat_golden(golden)


@pytest.fixture(scope="module")
def texts(golden) -> dict[str, str]:
    return file_texts(golden)


def file_texts(golden) -> dict[str, str]:
    """Each file's own text layer, casefolded: what the labels are checked against, never our parser."""
    out = {}
    for f in golden["files"]:
        path = GENERATED / f["fixture"]
        if not path.is_file():
            pytest.skip(f"{path.name} is not generated: run tests.fixtures.make_fixtures and make_extract_fixtures")
        pdf = pdfium.PdfDocument(path)
        out[f["path"]] = norm(" ".join(pdf[i].get_textpage().get_text_range() for i in range(len(pdf)))).casefold()
    return out


# --- the golden sets -------------------------------------------------------------------------------------------


def test_every_answerable_question_has_answers_and_there_are_8_to_10_unanswerable_ones(golden):
    queries = golden["queries"]
    unanswerable = [q for q in queries if q.get("answerable") is False]
    answerable = notebook_eval.answerable(queries)
    assert 8 <= len(unanswerable) <= 10 and len(answerable) + len(unanswerable) == len(queries)
    assert all(q["type"] == "unanswerable" and set(q) == {"type", "query", "answerable"} for q in unanswerable)
    assert all(ask_eval._strings(q["answers"]) for q in answerable if q["type"] != "two_files")
    two = [q for q in answerable if q["type"] == "two_files"]
    assert two and all(len(q["answers"]) == 2 and all(ask_eval._strings(a) for a in q["answers"]) for q in two)
    assert not any("needs_all" in q for q in answerable)
    assert Counter(q["type"] for q in answerable).keys() == set(notebook_eval.TYPES)


def test_answers_come_from_the_text_of_the_expected_files(golden, texts):
    for q in notebook_eval.answerable(golden["queries"]):
        paths = [p["path"] for p in q["expect"]]
        if q["type"] == "which_file":  # the file is named, by its name or by what it says of itself
            assert any(a.casefold() in paths[0] or a.casefold() in texts[paths[0]] for a in q["answers"]), q["query"]
        elif q["type"] == "two_files":
            assert all(any(a.casefold() in texts[p] for a in group) for group, p in zip(q["answers"], paths, strict=True)), q["query"]
        else:
            assert any(a.casefold() in texts[paths[0]] for a in q["answers"]), q["query"]


def test_a_which_file_answer_names_the_file_by_its_name_or_its_title(golden, texts):
    for q in golden["queries"]:
        if q.get("type") == "which_file":
            (part,) = q["expect"]
            stem = part["path"].rsplit("/", 1)[-1].removesuffix(".pdf")
            assert any(a.casefold() in (stem, stem.replace("-", " ")) or a.casefold() in texts[part["path"]]
                       for a in q["answers"]), q["query"]
            assert not any(a.casefold() in ("annual report", "purchase order", "melbourne west") for a in q["answers"])


@pytest.mark.parametrize("word, in_file", [
    ("payload", None), ("speed limit", None), ("annual leave", None), ("late payment", None), ("due date", "invoices/2025/pemberly-stationers.pdf"),
    ("termination fee", None), ("petrol", None), ("revenue", None), ("phone", "orders/purchase-order-tarrant.pdf"),
])
def test_what_an_unanswerable_question_asks_for_is_in_none_of_the_files(golden, texts, word, in_file):
    asked = [q for q in golden["queries"] if q.get("answerable") is False and word in q["query"].casefold()]
    assert len(asked) == 1
    assert not any(word in t for p, t in texts.items() if in_file in (None, p))


def test_the_chat_golden_set_is_10_to_15_conversations_of_2_or_3_messages_with_answers_from_their_file(chat_golden, texts):
    conversations = chat_golden["conversations"]
    assert 10 <= len(conversations) <= 15
    assert {len(c["turns"]) for c in conversations} == {2, 3}
    for c in conversations:
        assert any(a.casefold() in texts[c["expect_file"]] for a in c["answers"]), c["name"]
        assert not any(a.casefold() in c["turns"][-1].casefold() for a in c["answers"])  # the question doesn't give it away


def test_the_check_set_shares_no_file_or_question_with_the_golden_set_and_its_labels_are_in_its_files(golden, chat_golden):
    check = ask_eval.load_golden(CHECK)
    chat = ask_eval.load_chat_golden(check, CHECK)
    texts = file_texts(check)

    assert not {f["fixture"] for f in check["files"]} & {f["fixture"] for f in golden["files"]}
    assert not {q["query"] for q in check["queries"]} & {q["query"] for q in golden["queries"]}
    assert not {t for c in chat["conversations"] for t in c["turns"]} & {t for c in chat_golden["conversations"] for t in c["turns"]}
    for q in notebook_eval.answerable(check["queries"]):
        assert all(any(t.casefold() in texts[p["path"]] for t in p["texts"]) for p in q["expect"]), q["query"]
        groups = q["answers"] if q["type"] == "two_files" else [q["answers"]]
        for group, part in zip(groups, q["expect"], strict=True):
            named = part["path"].casefold() if q["type"] == "which_file" else ""
            assert any(a.casefold() in named or a.casefold() in texts[part["path"]] for a in group), q["query"]
    for c in chat["conversations"]:
        assert any(a.casefold() in texts[c["expect_file"]] for a in c["answers"]), c["name"]


def _broken(golden, change) -> dict:
    copy = json.loads(json.dumps(golden))
    change(copy)
    return copy


@pytest.mark.parametrize("change, message", [
    (lambda g: g["queries"][0].pop("answers"), "nonempty list"),
    (lambda g: g["queries"][0].update(answers=[" "]), "nonempty list"),
    (lambda g: next(q for q in g["queries"] if q["type"] == "two_files").update(answers=["one", "two"]), "per part"),
    (lambda g: next(q for q in g["queries"] if q["type"] == "two_files").update(answers=[["one"]]), "per part"),
    (lambda g: next(q for q in g["queries"] if q["type"] == "two_files")["answers"].__setitem__(0, []), "per part"),
    (lambda g: g["queries"][-1].update(answers=["x"]), "nothing else"),
    (lambda g: g["queries"][-1].update(expect=[]), "nothing else"),
    (lambda g: g["queries"][-1].update(type="single"), "nothing else"),
])
def test_a_golden_set_without_usable_answers_is_refused(golden, change, message):
    with pytest.raises(ValueError, match=message):
        broken = _broken(golden, change)
        notebook_eval.check_golden(broken)
        ask_eval.check_answers(broken)


@pytest.mark.parametrize("change, message", [
    (lambda c: c["conversations"][0].update(turns=["only one"]), "2 or 3"),
    (lambda c: c["conversations"][0].update(turns=["a", "b", "c", "d"]), "2 or 3"),
    (lambda c: c["conversations"][0].update(turns=["a", " "]), "2 or 3"),
    (lambda c: c["conversations"][0].update(answers=[]), "nonempty list"),
    (lambda c: c["conversations"][0].update(expect_file="nope.pdf"), "file of the notebook"),
    (lambda c: c["conversations"][1].update(name=c["conversations"][0]["name"]), "name"),
])
def test_a_chat_golden_set_that_is_not_scripted_conversations_is_refused(golden, chat_golden, change, message):
    with pytest.raises(ValueError, match=message):
        ask_eval.check_chat_golden(_broken(chat_golden, change), golden)


# --- scoring ---------------------------------------------------------------------------------------------------


def _normalize(text: str) -> str:
    from docintel.retrieval import answer

    return answer.normalize(text)


def test_an_answer_is_acceptable_by_any_string_or_for_two_files_by_one_of_each_part():
    q = {"answers": ["1,246.83", "1246.83"]}
    assert ask_eval.acceptable(q, "The clutch repair cost $1246.83 in total.", _normalize)
    assert ask_eval.acceptable(q, "It cost 1,246.83 DOLLARS", _normalize)
    assert not ask_eval.acceptable(q, "It cost 450.58.", _normalize)
    both = {"answers": [["120 litres", "120 liters"], ["450.58", "450.580"]]}
    assert ask_eval.acceptable(both, "120 liters a day; the brake service cost 450.58.", _normalize)
    assert not ask_eval.acceptable(both, "120 litres a day.", _normalize)
    assert not ask_eval.acceptable(both, "The brake service cost 450.58.", _normalize)
    assert ask_eval.acceptable({"answers": ["pathology-report"]}, "The Pathology‑Report file.", _normalize)  # dashes


def test_a_record_is_right_only_when_answered_and_acceptable_and_failed_is_neither_right_nor_an_abstention():
    q = {"type": "single", "answers": ["450.58"]}
    right = ask_eval.record(q, "verified", "It cost 450.58.", _normalize)
    wrong = ask_eval.record(q, "unverified", "It cost 12.", _normalize)
    held_back = ask_eval.record(q, "not_found", None, _normalize)
    failed = ask_eval.record(q, "failed", None, _normalize)
    assert [r["right"] for r in (right, wrong, held_back, failed)] == [True, False, False, False]
    assert ask_eval.record({"type": "unanswerable", "answerable": False}, "not_found", None, _normalize) == {
        "type": "unanswerable", "answerable": False, "status": "not_found"}
    chat = {"type": "chat", "answers": ["x"], "expect_file": "a.pdf"}
    assert ask_eval.record(chat, "verified", "x", _normalize, ["b.pdf", "a.pdf"])["file"] is True
    assert ask_eval.record(chat, "verified", "x", _normalize, ["b.pdf"])["file"] is False


def test_the_summary_counts_accuracy_abstention_verified_answers_and_each_type():
    def rec(t, status, right=None):
        r = {"type": t, "answerable": right is not None, "status": status}
        return r | ({"right": right} if right is not None else {})

    records = [
        rec("single", "verified", True), rec("single", "verified", False), rec("single", "not_found", False),
        rec("single", "unverified", True), rec("two_files", "failed", False),
        rec("unanswerable", "not_found"), rec("unanswerable", "verified"),
    ]

    s = ask_eval.summarize(records)

    assert (s["n"], s["answerable"], s["unanswerable"], s["failed"]) == (7, 5, 2, 1)
    assert s["accuracy"] == 0.4  # 2 of 5; a failed reply is wrong
    assert s["abstain_unanswerable"] == 0.5 and s["not_found_answerable"] == 0.2
    assert s["verified"] == 0.75  # 3 of the 4 answers (verified or unverified), whatever the question
    assert s["by_type"]["single"] == {"n": 4, "right": 2, "not_found": 1, "verified": 2}
    assert s["by_type"]["unanswerable"] == {"n": 2, "right": None, "not_found": 1, "verified": 1}
    assert "file_cited" not in s
    chat = ask_eval.summarize([{**rec("chat", "verified", True), "file": True}, {**rec("chat", "verified", True), "file": False}])
    assert chat["file_cited"] == 0.5
    assert ask_eval.summarize([])["accuracy"] is None


# --- the tool --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("argv, message", [
    (["--chat"], "goes with --notebook"),
    (["--notebook", "--haystack"], "own golden set"),
    (["--notebook", "--doc", "x.pdf"], "own golden set"),
    (["--notebook", "--context", "search"], "--context"),
    (["--notebook", "--database-url", "postgresql+psycopg://x@h/docintel"], "_eval"),
])
def test_eval_ask_notebook_refuses_what_does_not_go_with_it(monkeypatch, capsys, argv, message):
    monkeypatch.setattr(sys, "argv", ["eval_ask.py", *argv])
    with pytest.raises(SystemExit) as stopped:
        eval_ask.main()
    assert message in str(stopped.value) or message in capsys.readouterr().err  # argparse says it on stderr


# --- a whole run, on tiny synthetic files and the fake model server --------------------------------------------


def _scripted(server):
    """Answers quote the sentence of the passages that shares most words with the question; a rewrite of a message
    that starts "And" makes the question the previous one with the van changed."""

    def reply(body):
        prompt = body["messages"][0]["content"]
        if prompt.startswith(answer.KIND_INSTRUCTION):
            return "A"
        if "Latest message:" in prompt:
            van = re.search(r"NW-\d+", prompt.split("Latest message:")[1]).group()
            return json.dumps({"question": f"What did the brake service on {van} cost?"})
        if "Question: " not in prompt:
            return "A guide"  # to the file being indexed
        question = prompt.split("Question: ")[1]
        words = set(re.findall(r"[\w.-]+", question.lower()))
        sentences = [x for x in re.split(r"\n+", prompt.split("Passages:")[1].split("Question:")[0]) if not x.startswith("[")]
        best = max(sentences, key=lambda s: len(words & set(re.findall(r"[\w.-]+", s.lower()))))
        passage = next(n for n, line in enumerate((x for x in prompt.split("\n") if x.startswith("[")), 1))
        return json.dumps({"found": True, "citations": [{"passage": passage, "quote": best.strip()}], "answer": best.strip()})

    server.reply = reply


def test_evaluate_asks_the_questions_and_the_conversations_through_the_chat_path(session, model_server, capsys):
    from tests.test_chunking import response, stack

    def doc(title, *sentences):
        return response(stack([("t", "Title", title), *((f"s{i}", "Text", s) for i, s in enumerate(sentences))]))

    golden = {
        "files": [
            {"path": "ops/handbook.pdf", "pages": 1, "uploaded_at": "2026-01-01T00:00:00Z", "tags": {"kind": "handbook"}},
            {"path": "fin/ledger.pdf", "pages": 1, "uploaded_at": "2026-02-01T00:00:00Z", "tags": {"kind": "ledger"}},
        ],
        "queries": [
            {"type": "single", "query": "diesel van fuel limit per day", "answers": ["120 litres"]},
            {"type": "filtered", "query": "brake service cost NW-305", "answers": ["450.58"],
             "filters": [{"field": "tags.kind", "op": "eq", "value": "ledger"}]},
            {"type": "single", "query": "brake service cost NW-305", "answers": ["999.99"]},  # wrong on purpose
            {"type": "unanswerable", "query": "zebra quartz violin", "answerable": False},
        ],
    }
    responses = {
        "ops/handbook.pdf": doc("Operations Handbook", "A diesel van is limited to 120 litres of fuel per day."),
        "fin/ledger.pdf": doc("Fleet Ledger", "The brake service on NW-305 cost 450.58 dollars.\n",
                              "The brake service on NW-117 cost 296.55 dollars."),
    }
    conversations = {"conversations": [
        {"name": "other van", "turns": ["What did the brake service on NW-305 cost?", "And on NW-117?"],
         "answers": ["296.55"], "expect_file": "fin/ledger.pdf"},
    ]}
    _scripted(model_server)

    report = ask_eval.evaluate(session, golden, responses)

    assert (report["n"], report["answerable"], report["unanswerable"], report["failed"]) == (4, 3, 1, 0)
    assert report["accuracy"] == pytest.approx(2 / 3, abs=0.001)
    assert (report["abstain_unanswerable"], report["not_found_answerable"], report["verified"]) == (1.0, 0.0, 1.0)
    assert report["by_type"]["single"]["right"] == 1 and report["by_type"]["unanswerable"]["not_found"] == 1
    prompts = [json.loads(r.content)["messages"][0]["content"] for r in model_server.requests if r.url.path == "/v1/chat/completions"]
    assert not any("Latest message:" in p for p in prompts)  # one question to a conversation: nothing to rewrite
    assert "wrong (single, verified): 'brake service cost NW-305'" in capsys.readouterr().out

    chat = ask_eval.evaluate(session, golden, responses, conversations)

    assert (chat["n"], chat["accuracy"], chat["file_cited"], chat["verified"]) == (1, 1.0, 1.0, 1.0)  # verified citation
    (record,) = chat["records"]
    assert (record["type"], record["status"], record["right"]) == ("chat", "verified", True)
    rewrites = [json.loads(r.content)["messages"][0]["content"] for r in model_server.requests
                if r.url.path == "/v1/chat/completions" and "Latest message:" in json.loads(r.content)["messages"][0]["content"]]
    assert len(rewrites) == 1 and "NW-305" in rewrites[0] and rewrites[0].endswith("Latest message: And on NW-117?")
    from sqlalchemy import func, select

    from docintel.db import Message

    assert session.scalar(select(func.count()).select_from(Message)) == 4 * 2 + 2 * 2  # a question and its answer each
