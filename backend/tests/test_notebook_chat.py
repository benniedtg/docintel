"""Notebooks, phase N4 (SPEC.md §5 "Notebooks", Chat): conversations, the rewrite of a follow-up, answers across files,
stored messages, deletion and the ledger. The model server is the fake of conftest.py."""

import json
import logging
import re

import pytest
from sqlalchemy import func, select, update

from docintel import api, chat, deletion, notebooks
from docintel.auth import SCOPE_DELETE, create_org
from docintel.config import settings
from docintel.db import ChunkRow, ChunkSet, Conversation, Document, Message, ModelServer, Notebook, SessionLocal, new_id
from docintel.gpu import model_server as managed
from docintel.retrieval import answer
from docintel.schema import BBox, Block, Chunk, FullResult, GranularConfidence, ParseResponse
from tests.conftest import auth
from tests.test_notebook_search import _file, f, world  # noqa: F401 (world is a fixture)

BRAKE = "The brake service on NW-305 cost 450.58 dollars."
FUEL = "The fuel card limit is 300 dollars per week."
QUESTION = "How much did the brake service cost?"


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(settings, "backup_retention", "none")


@pytest.fixture(autouse=True)
def _no_blocks(monkeypatch):
    """The test files have no result.json: reading one finds no blocks (_blocked gives some)."""
    monkeypatch.setattr(api, "_read_result", lambda result: ParseResponse.model_construct(result=FullResult(chunks=[])))


@pytest.fixture
def filed(client, session, model_server):
    """(key, org id, notebook id, brake file, fuel file): two ready files, in an organization that may delete."""
    org, key = create_org(session, "Org A", (SCOPE_DELETE,))
    org_id = org.id
    notebook_id = notebooks.create(session, org_id, "N", notebooks.valid_config(None)).id
    brake = _file(session, org_id, notebook_id, "x/brake.pdf", [BRAKE], title="Fleet ledger")
    fuel = _file(session, org_id, notebook_id, "y/fuel.pdf", [FUEL], title="Fuel policy")
    return key, org_id, notebook_id, brake, fuel


def _base(notebook_id):
    return f"/v1/notebooks/{notebook_id}/conversations"


def _new(client, key, notebook_id) -> str:
    r = client.post(_base(notebook_id), headers=auth(key), json={})
    assert r.status_code == 201
    return r.json()["id"]


def _post(client, key, notebook_id, cid, content=QUESTION, **body):
    return client.post(f"{_base(notebook_id)}/{cid}/messages", headers=auth(key), json={"content": content, **body})


def _get(client, key, notebook_id, cid):
    return client.get(f"{_base(notebook_id)}/{cid}", headers=auth(key))


def _chats(server) -> list[str]:
    """The prompt of every chat request, in order."""
    return [json.loads(r.content)["messages"][0]["content"] for r in server.requests if r.url.path == "/v1/chat/completions"]


def _is_rewrite(prompt: str) -> bool:
    return prompt.startswith(chat.REWRITE_INSTRUCTION)


def _passages(prompt: str) -> dict[int, tuple[str, str]]:
    """The numbered passages of a notebook answer prompt: number -> (label, text)."""
    body = prompt.split("\n\nQuestion: ")[0]
    parts = re.split(r"\n\n\[(\d+)\] \(([^)]*)\)\n", body)
    return {int(n): (label, text) for n, label, text in zip(parts[1::3], parts[2::3], parts[3::3], strict=True)}


def _reply(found=True, citations=(), answer_text="Answer."):
    return json.dumps({"found": found, "citations": [{"passage": n, "quote": q} for n, q in citations], "answer": answer_text})


def scripted(server, *, rewrite='{"question": "What did the brake service cost? REWRITTEN"}', quotes=(BRAKE,),
             answer_text="Answer."):
    """The model server's replies: `rewrite` to a rewrite prompt, else an answer quoting each of `quotes` from the
    passage that holds it."""

    def reply(body):
        prompt = body["messages"][0]["content"]
        if _is_rewrite(prompt):
            return rewrite(prompt) if callable(rewrite) else rewrite
        passages = _passages(prompt)
        picks = [(next(n for n, (_, t) in passages.items() if q in t), q) for q in quotes if any(q in t for _, t in passages.values())]
        return _reply(citations=picks, answer_text=answer_text() if callable(answer_text) else answer_text)

    server.reply = reply


def _stored(session, cid):
    return list(session.scalars(select(Message).where(Message.conversation_id == cid).order_by(Message.position)))


# --- conversations -----------------------------------------------------------------------------------------------


def test_a_conversation_is_made_listed_newest_first_read_and_deleted(client, world, session):
    key, org_id, notebook_id = world
    made = client.post(_base(notebook_id), headers=auth(key), json={})
    assert made.status_code == 201
    assert {k: made.json()[k] for k in ("title", "message_count")} == {"title": None, "message_count": 0}
    ids = [made.json()["id"]] + [_new(client, key, notebook_id) for _ in range(2)]
    session.execute(update(Conversation).where(Conversation.id == ids[0]).values(updated_at=func.now() + func.make_interval(0, 0, 0, 0, 0, 5)))
    session.commit()

    page = client.get(f"{_base(notebook_id)}?limit=2", headers=auth(key)).json()
    assert [c["id"] for c in page["conversations"]] == [ids[0], ids[2]] and page["next_cursor"] == ids[2]
    rest = client.get(f"{_base(notebook_id)}?limit=2&cursor={page['next_cursor']}", headers=auth(key)).json()
    assert [c["id"] for c in rest["conversations"]] == [ids[1]] and rest["next_cursor"] is None
    assert set(rest["conversations"][0]) == {"id", "notebook_id", "title", "message_count", "created_at", "updated_at"}

    empty = _get(client, key, notebook_id, ids[1])
    assert (empty.status_code, empty.json()["messages"]) == (200, [])
    gone = client.delete(f"{_base(notebook_id)}/{ids[1]}", headers=auth(key))
    assert (gone.status_code, gone.content) == (204, b"")
    assert _get(client, key, notebook_id, ids[1]).status_code == 404
    assert client.delete(f"{_base(notebook_id)}/{ids[1]}", headers=auth(key)).status_code == 404
    assert session.get(Conversation, ids[1]) is None


def test_another_orgs_or_a_deleting_notebooks_conversations_are_404(client, filed, session, model_server):
    key, org_id, notebook_id, *_ = filed
    scripted(model_server)
    cid = _new(client, key, notebook_id)
    assert _post(client, key, notebook_id, cid).status_code == 200
    other = create_org(session, "Org B")[1]
    other_nb = notebooks.create(session, org_id, "Another", notebooks.valid_config(None)).id

    def routes(k, nb, c):
        base = f"{_base(nb)}"
        return [
            client.post(base, headers=auth(k), json={}).status_code, client.get(base, headers=auth(k)).status_code,
            client.get(f"{base}/{c}", headers=auth(k)).status_code, client.delete(f"{base}/{c}", headers=auth(k)).status_code,
            _post(client, k, nb, c).status_code,
        ]

    assert routes(other, notebook_id, cid) == [404] * 5
    assert routes(key, other_nb, cid)[2:] == [404] * 3  # a conversation of another notebook is not found there

    session.execute(update(Notebook).where(Notebook.id == notebook_id).values(lifecycle="deleting"))
    session.commit()
    assert routes(key, notebook_id, cid) == [404] * 5


# --- a message ---------------------------------------------------------------------------------------------------


def test_a_first_message_is_answered_without_a_rewrite_and_both_messages_are_stored(client, filed, session, model_server):
    key, org_id, notebook_id, brake, fuel = filed
    scripted(model_server, answer_text="450.58 dollars.")
    cid = _new(client, key, notebook_id)

    r = _post(client, key, notebook_id, cid, f"  {QUESTION}\n  ", filters=[f("file.path", "prefix", "x/")])

    assert r.status_code == 200
    body = r.json()
    prompts = _chats(model_server)
    assert len(prompts) == 1 and not _is_rewrite(prompts[0])  # no earlier turns: no rewrite
    assert _passages(prompts[0])[1][0] == "x/brake.pdf: Fleet ledger, page 1"  # [n] (path: title, page p)
    assert (body["role"], body["status"], body["confidence"], body["content"]) == ("assistant", "verified", "high", "450.58 dollars.")
    assert body["question"] == f"  {QUESTION}\n  "
    assert body["scope"] == {"files": 1, "ready": 1}
    assert [(p["document_id"], p["path"], p["title"]) for p in body["passages"]] == [(brake.id, "x/brake.pdf", "Fleet ledger")]
    (citation,) = body["citations"]
    assert (citation["document_id"], citation["match"], citation["removed"]) == (brake.id, "exact", False)
    assert citation["parse_result_id"] == brake.latest_parse_result_id
    assert citation["chunk_set_id"] is not None and citation["quote"] == BRAKE

    user, assistant = _stored(session, cid)
    assert (user.position, user.role, user.content, user.filters) == (0, "user", f"  {QUESTION}\n  ", [f("file.path", "prefix", "x/")])
    assert (assistant.position, assistant.role, assistant.id) == (1, "assistant", body["id"])
    conversation = session.get(Conversation, cid)
    assert conversation.title == QUESTION  # whitespace collapsed

    stored = _get(client, key, notebook_id, cid).json()
    assert [m["role"] for m in stored["messages"]] == ["user", "assistant"] and stored["message_count"] == 2
    assert stored["messages"][0]["document_ids"] is None and stored["messages"][0]["citations"] is None
    assert stored["messages"][1]["citations"] == body["citations"]


def test_a_long_first_message_makes_an_80_character_title(client, filed, model_server):
    key, _, notebook_id, *_ = filed
    scripted(model_server)
    cid = _new(client, key, notebook_id)
    _post(client, key, notebook_id, cid, "brake  " * 100)
    assert client.get(_base(notebook_id), headers=auth(key)).json()["conversations"][0]["title"] == ("brake " * 100)[:80]


def test_a_follow_up_is_rewritten_from_the_last_six_messages_and_the_rewrite_is_what_is_searched(
    client, filed, session, model_server
):
    key, _, notebook_id, *_ = filed
    count = iter(range(1, 100))
    scripted(model_server, answer_text=lambda: f"ZA{next(count)}Z")
    cid = _new(client, key, notebook_id)
    for n in range(1, 5):
        assert _post(client, key, notebook_id, cid, f"{QUESTION} ZQ{n}Z").status_code == 200
    assert len([p for p in _chats(model_server) if _is_rewrite(p)]) == 3  # none for the first

    r = _post(client, key, notebook_id, cid, "And the other one? ZQ5Z")

    assert r.status_code == 200
    rewrite = [p for p in _chats(model_server) if _is_rewrite(p)][-1]
    sent = rewrite.split("Conversation:\n")[1]
    assert "ZQ1Z" not in sent and "ZA1Z" not in sent  # the first exchange is out of the last 6
    assert all(x in sent for x in ("ZQ2Z", "ZA2Z", "ZQ3Z", "ZA3Z", "ZQ4Z", "ZA4Z"))
    assert sent.endswith("Latest message: And the other one? ZQ5Z")
    assert sent.count("User: ") == 3 and sent.count("Assistant: ") == 3

    answering = _chats(model_server)[-1]
    assert not _is_rewrite(answering) and answering.endswith("Question: What did the brake service cost? REWRITTEN")
    queries = [json.loads(x.content)["input"][0] for x in model_server.requests if x.url.path == "/v1/embeddings"]
    assert "REWRITTEN" in queries[-1] and "other one" not in queries[-1]
    assert r.json()["question"] == "What did the brake service cost? REWRITTEN"
    rows = _stored(session, cid)
    assert rows[-2].content == "And the other one? ZQ5Z"
    assert "REWRITTEN" not in json.dumps([[m.content, m.citations] for m in rows])  # the rewrite is not stored


def test_a_message_the_passages_do_not_match_is_not_found_before_any_model_call(client, filed, session, model_server):
    key, _, notebook_id, *_ = filed
    scripted(model_server)
    cid = _new(client, key, notebook_id)

    body = _post(client, key, notebook_id, cid, "Zebra quartz violin?").json()

    assert (body["status"], body["content"], body["citations"], body["confidence"]) == ("not_found", None, [], "low")
    assert len(body["passages"]) >= 1 and all(p["score"] < answer.MIN_SCORE for p in body["passages"])
    assert _chats(model_server) == []
    assert [m.status for m in _stored(session, cid)] == [None, "not_found"]


def test_the_model_saying_not_found_is_stored_and_a_later_rewrite_sees_it(client, filed, session, model_server):
    key, _, notebook_id, *_ = filed
    model_server.reply = lambda body: _reply(found=False, answer_text="") if not _is_rewrite(body["messages"][0]["content"]) \
        else '{"question": "Standalone?"}'
    cid = _new(client, key, notebook_id)

    first = _post(client, key, notebook_id, cid).json()
    _post(client, key, notebook_id, cid, "And then? brake")

    assert (first["status"], first["content"]) == ("not_found", None)
    assert chat.NO_ANSWER in _chats(model_server)[1]


def _blocked(session, monkeypatch, *docs):
    """Give each file's chunk a block, and make the result reader return those blocks. Returns the list of document
    ids whose result was read."""
    results, reads = {}, []
    for doc in docs:
        box = BBox(left=0.1, top=0.2, width=0.5, height=0.05, page=1, original_page=1)
        chunk = session.scalars(select(ChunkRow).join(ChunkSet).where(ChunkSet.document_id == doc.id)).one()
        chunk.cites = [{"id": f"{doc.id}-b1", "type": "Text", "page": 1, "bbox": box.model_dump()}]
        block = Block(type="Text", content=chunk.content, bbox=box, confidence="high",
                      granular_confidence=GranularConfidence(parse_confidence=0.99), id=f"{doc.id}-b1")
        results[doc.latest_parse_result_id] = ParseResponse.model_construct(
            result=FullResult(chunks=[Chunk(content=chunk.content, embed=chunk.content, blocks=[block])])
        )
    session.commit()

    def read(result):
        reads.append(result.document_id)
        return results[result.id]

    monkeypatch.setattr(api, "_read_result", read)
    return reads


def test_citations_from_two_files_cite_their_blocks_and_each_file_is_read_once(client, filed, session, model_server, monkeypatch):
    key, _, notebook_id, brake, fuel = filed
    reads = _blocked(session, monkeypatch, brake, fuel)
    scripted(model_server, quotes=(BRAKE, FUEL, "450.58 dollars"), answer_text="450.58, and 300 a week.")
    cid = _new(client, key, notebook_id)

    body = _post(client, key, notebook_id, cid, "brake service cost and fuel card limit dollars").json()

    assert (body["status"], body["confidence"]) == ("verified", "high")
    docs = [c["document_id"] for c in body["citations"]]
    assert docs == [brake.id, fuel.id, brake.id]
    assert [[b["id"] for b in c["blocks"]] for c in body["citations"]] == [[f"{x}-b1"] for x in docs]
    assert body["citations"][0]["blocks"][0]["bbox"]["page"] == 1
    assert sorted(reads) == sorted([brake.id, fuel.id])  # once per document, though brake was cited twice


def test_a_comparison_gets_the_issuer_and_profit_from_both_reports(client, org, session, model_server):
    org_id, key = org
    notebook_id = notebooks.create(session, org_id, "Annual reports", notebooks.valid_config(None)).id
    alder_name, juniper_name = "Alder Glass Ltd.", "Juniper Motors Inc."
    alder_profit = "Annual profit of the company: USD 17 million for 2025."
    juniper_profit = "Annual profit: USD 8 million for 2024."
    filler = "Annual profit of the company is discussed below. " + "See the accompanying notes. " * 35
    alder = _file(
        session, org_id, notebook_id, "01.pdf",
        [alder_name, alder_profit] + [filler] * 55, title="Annual report",
    )
    juniper = _file(
        session, org_id, notebook_id, "02.pdf", [juniper_name, juniper_profit], title="Annual report",
    )

    def reply(request):
        passages = _passages(request["messages"][0]["content"])
        citations, lines = [], []
        for path, issuer, profit in [("01.pdf", alder_name, alder_profit), ("02.pdf", juniper_name, juniper_profit)]:
            same_file = {n: text for n, (label, text) in passages.items() if label.startswith(f"{path}: ")}
            number = next((n for n, text in same_file.items() if profit in text), None)
            if number is not None and any(issuer in text for text in same_file.values()):
                citations.append((number, profit))
                lines.append(f"{issuer} {profit}")
        return _reply(found=bool(lines), citations=citations, answer_text="\n".join(lines))

    model_server.reply = reply
    cid = _new(client, key, notebook_id)
    response = _post(client, key, notebook_id, cid, "What was the annual profit of each company?")
    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "verified"
    assert body["content"] == (
        "Alder Glass Ltd. Annual profit of the company: USD 17 million for 2025.\n"
        "Juniper Motors Inc. Annual profit: USD 8 million for 2024."
    )
    assert [c["document_id"] for c in body["citations"]] == [alder.id, juniper.id]


@pytest.mark.parametrize("quote", [FUEL, "The brake service on NW-305 cost 300.58 dollars."])
def test_a_misattributed_or_changed_quote_does_not_verify_a_notebook_answer(client, filed, model_server, quote):
    key, _, notebook_id, brake, _ = filed

    def reply(request):
        passages = _passages(request["messages"][0]["content"])
        brake_passage = next(n for n, (label, _) in passages.items() if label.startswith("x/brake.pdf: "))
        assert any(FUEL in text for _, text in passages.values())
        return _reply(citations=[(brake_passage, quote)], answer_text=quote)

    model_server.reply = reply
    cid = _new(client, key, notebook_id)
    body = _post(client, key, notebook_id, cid, "brake service cost and fuel card limit dollars").json()

    assert (body["status"], body["confidence"]) == ("unverified", "low")
    (citation,) = body["citations"]
    assert (citation["document_id"], citation["match"], citation["blocks"]) == (brake.id, None, [])


def test_a_quote_that_is_not_in_the_passages_is_unverified_and_cites_no_blocks(client, filed, session, model_server, monkeypatch):
    key, _, notebook_id, brake, _ = filed
    reads = _blocked(session, monkeypatch, brake)
    model_server.reply = lambda body: _reply(citations=[(1, "words nobody wrote anywhere")], answer_text="Maybe.")
    cid = _new(client, key, notebook_id)

    body = _post(client, key, notebook_id, cid, QUESTION).json()

    assert (body["status"], body["confidence"], body["content"]) == ("unverified", "low", "Maybe.")
    assert body["citations"][0]["match"] is None and body["citations"][0]["blocks"] == []
    assert reads == []  # nothing verified, nothing to locate


# --- scope -------------------------------------------------------------------------------------------------------


def test_document_ids_and_filters_scope_the_search_as_notebook_search_does(client, filed, model_server):
    key, _, notebook_id, brake, fuel = filed
    scripted(model_server, quotes=(FUEL,))
    cid = _new(client, key, notebook_id)

    ticked = _post(client, key, notebook_id, cid, "dollars", document_ids=[fuel.id]).json()
    filtered = _post(client, key, notebook_id, cid, "dollars", filters=[f("file.path", "prefix", "x/")]).json()
    both = _post(client, key, notebook_id, cid, "dollars", document_ids=[fuel.id], filters=[f("file.path", "prefix", "x/")]).json()

    assert ({p["document_id"] for p in ticked["passages"]}, ticked["scope"]) == ({fuel.id}, {"files": 1, "ready": 1})
    assert {p["document_id"] for p in filtered["passages"]} == {brake.id}
    assert (both["scope"], both["passages"], both["status"]) == ({"files": 0, "ready": 0}, [], "not_found")
    stored = _get(client, key, notebook_id, cid).json()["messages"]
    assert (stored[0]["document_ids"], stored[0]["filters"]) == ([fuel.id], None)
    assert stored[2]["filters"] == [f("file.path", "prefix", "x/")]


def test_no_file_in_scope_is_not_found_with_no_model_call_even_after_earlier_turns(client, filed, model_server):
    key, _, notebook_id, *_ = filed
    scripted(model_server)
    cid = _new(client, key, notebook_id)
    _post(client, key, notebook_id, cid)
    calls = len(_chats(model_server))

    body = _post(client, key, notebook_id, cid, "And the other one?", filters=[f("file.pages", "gt", 99)]).json()

    assert (body["status"], body["question"], body["scope"]) == ("not_found", "And the other one?", {"files": 0, "ready": 0})
    assert len(_chats(model_server)) == calls


@pytest.mark.parametrize("body, code", [
    ({"content": ""}, "invalid_request"), ({"content": "x" * 1001}, "invalid_request"), ({"content": 5}, "invalid_request"),
    ({}, "invalid_request"), ({"content": "ok", "extra": 1}, "invalid_request"),
    ({"content": "ok", "document_ids": []}, "invalid_request"), ({"content": "ok", "document_ids": ["doc_nope"]}, "invalid_request"),
    ({"content": "ok", "filters": [{"field": "nope", "op": "eq", "value": 1}]}, "invalid_filter"),
])
def test_a_bad_message_is_400_and_stores_nothing(client, filed, session, model_server, body, code):
    key, _, notebook_id, *_ = filed
    cid = _new(client, key, notebook_id)

    r = client.post(f"{_base(notebook_id)}/{cid}/messages", headers=auth(key), json=body)

    assert (r.status_code, r.json()["error"]["code"]) == (400, code)
    assert _stored(session, cid) == [] and _chats(model_server) == []


def test_a_message_of_1000_characters_is_accepted(client, filed, model_server):
    key, _, notebook_id, *_ = filed
    assert _post(client, key, notebook_id, _new(client, key, notebook_id), "x" * 1000).status_code == 200


def test_files_in_scope_with_none_ready_is_409_notebook_not_ready(client, world, session, model_server):
    key, org_id, notebook_id = world
    _file(session, org_id, notebook_id, "waiting.pdf", ready=False)
    cid = _new(client, key, notebook_id)

    r = _post(client, key, notebook_id, cid)

    assert (r.status_code, r.json()["error"]["code"]) == (409, "notebook_not_ready")
    assert _stored(session, cid) == []


# --- one at a time, and limits ----------------------------------------------------------------------------------


def test_a_message_while_another_is_in_progress_is_409_conversation_busy(client, filed, session, model_server):
    key, _, notebook_id, *_ = filed
    scripted(model_server)
    cid = _new(client, key, notebook_id)

    with SessionLocal() as other:  # the message in progress holds the row like this
        other.execute(select(Conversation).where(Conversation.id == cid).with_for_update())
        busy = _post(client, key, notebook_id, cid)
    after = _post(client, key, notebook_id, cid)

    assert (busy.status_code, busy.json()["error"]["code"]) == (409, "conversation_busy")
    assert after.status_code == 200
    assert len(_stored(session, cid)) == 2  # the refused one stored nothing


def test_a_conversation_holds_at_most_500_messages(client, filed, session, model_server, monkeypatch):
    key, _, notebook_id, *_ = filed
    scripted(model_server)
    monkeypatch.setattr(chat, "MAX_MESSAGES", 4)
    cid = _new(client, key, notebook_id)

    codes = [_post(client, key, notebook_id, cid).status_code for _ in range(2)]  # a message adds two
    r = _post(client, key, notebook_id, cid)

    assert codes == [200, 200] and (r.status_code, r.json()["error"]["code"]) == (409, "conversation_full")
    assert len(_stored(session, cid)) == 4


def test_the_limits_are_the_specified_ones():
    assert (chat.MAX_MESSAGES, chat.HISTORY, chat.TITLE_CHARS, chat.MAX_QUESTION) == (500, 6, 80, 1000)


# --- failures store nothing --------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["not_json", "cut_off", "empty_question", "too_long"])
def test_a_bad_rewrite_is_502_and_stores_nothing(client, filed, session, model_server, bad):
    key, _, notebook_id, *_ = filed
    scripted(model_server)
    cid = _new(client, key, notebook_id)
    assert _post(client, key, notebook_id, cid).status_code == 200
    before = session.get(Conversation, cid).updated_at
    model_server.reply = {
        "not_json": lambda b: "I cannot", "cut_off": lambda b: '{"question": "' + "word " * 1300,
        "empty_question": lambda b: '{"question": "  "}', "too_long": lambda b: json.dumps({"question": "q" * 1001}),
    }[bad]

    r = _post(client, key, notebook_id, cid, "And the other one?")

    assert (r.status_code, r.json()["error"]["code"]) == (502, "answer_failed")
    session.expire_all()
    assert len(_stored(session, cid)) == 2 and session.get(Conversation, cid).updated_at == before


@pytest.mark.parametrize("bad", ["not_json", "cut_off"])
def test_a_bad_answer_is_502_and_stores_nothing_not_even_the_title(client, filed, session, model_server, bad):
    key, _, notebook_id, *_ = filed
    model_server.reply = lambda b: "nope" if bad == "not_json" else '{"found": true, "citations": [], "answer": "' + "word " * 1100
    cid = _new(client, key, notebook_id)

    r = _post(client, key, notebook_id, cid)

    assert (r.status_code, r.json()["error"]["code"]) == (502, "answer_failed")
    session.expire_all()
    assert _stored(session, cid) == [] and session.get(Conversation, cid).title is None
    model_server.reply = lambda b: _reply(found=False, answer_text="")  # and the lock was let go
    assert _post(client, key, notebook_id, cid).status_code == 200


def test_the_model_server_down_or_not_configured_is_503_and_stores_nothing(client, filed, session, model_server, monkeypatch):
    key, _, notebook_id, *_ = filed
    cid = _new(client, key, notebook_id)

    model_server.down = True
    down = _post(client, key, notebook_id, cid)
    model_server.down = False
    monkeypatch.setattr(settings, "vlm_url", "")
    missing = _post(client, key, notebook_id, cid)

    for r in (down, missing):
        error = r.json()["error"]
        assert (r.status_code, error["code"]) == (503, "model_server_unavailable")
        assert error["message"].startswith("Answers are unavailable")
    assert _stored(session, cid) == []


def test_a_follow_up_with_the_model_down_at_the_rewrite_is_503(client, filed, session, model_server):
    key, _, notebook_id, *_ = filed
    scripted(model_server)
    cid = _new(client, key, notebook_id)
    _post(client, key, notebook_id, cid)

    model_server.down = True
    r = _post(client, key, notebook_id, cid, "And the other one?")

    assert (r.status_code, r.json()["error"]["code"]) == (503, "model_server_unavailable")
    assert len(_stored(session, cid)) == 2


def test_managed_chat_starts_the_server_and_says_when_to_retry(client, filed, session, model_server, monkeypatch):
    key, _, notebook_id, *_ = filed
    cid = _new(client, key, notebook_id)
    monkeypatch.setattr(settings, "models_managed", True)

    starting = _post(client, key, notebook_id, cid)
    assert (starting.status_code, starting.json()["error"]["code"]) == (503, "model_server_starting")
    assert starting.json()["error"]["eta_s"] > 0 and managed.get(session).demand_at is not None

    session.execute(update(ModelServer).values(state="failed", error="No GPU is free in EU-SE-1."))
    session.commit()
    assert _post(client, key, notebook_id, cid).json()["error"]["message"] == "Answers are unavailable: No GPU is free in EU-SE-1."
    assert _stored(session, cid) == []


# --- citations of removed files ----------------------------------------------------------------------------------


def test_a_citation_whose_file_was_removed_or_replaced_comes_back_removed(client, filed, session, model_server):
    key, org_id, notebook_id, brake, fuel = filed
    scripted(model_server, quotes=(BRAKE, FUEL))
    cid = _new(client, key, notebook_id)
    body = _post(client, key, notebook_id, cid, "brake service cost and fuel card limit dollars").json()
    assert [c["removed"] for c in body["citations"]] == [False, False]

    # The brake file is removed from the notebook; the fuel file is replaced (the swap deletes the old document).
    assert client.delete(f"/v1/notebooks/{notebook_id}/files/{brake.id}", headers=auth(key)).status_code == 202
    session.execute(update(Document).where(Document.id == fuel.id).values(lifecycle="deleting"))
    _file(session, org_id, notebook_id, "y/fuel.pdf", [FUEL], title="Fuel policy")
    session.commit()

    again = _get(client, key, notebook_id, cid).json()["messages"][1]["citations"]
    assert [(c["document_id"], c["removed"]) for c in again] == [(brake.id, True), (fuel.id, True)]
    assert again[0]["quote"] == BRAKE  # what was stored is still there


# --- deletion and the ledger -------------------------------------------------------------------------------------


def _ledger_lines() -> list[dict]:
    path = settings.deletion_ledger
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_the_janitor_purges_conversations_and_messages_before_the_notebook_row(client, filed, session, model_server):
    key, org_id, notebook_id, *_ = filed
    scripted(model_server)
    cid = _new(client, key, notebook_id)
    _post(client, key, notebook_id, cid)
    other_nb = notebooks.create(session, org_id, "Other", notebooks.valid_config(None)).id
    kept = _new(client, key, other_nb)
    _post(client, key, other_nb, kept)

    assert client.delete(f"/v1/notebooks/{notebook_id}", headers=auth(key)).status_code == 202
    assert _get(client, key, notebook_id, cid).status_code == 404  # at once
    assert session.get(Conversation, cid) is not None  # the rows wait for the janitor
    for _ in range(50):
        if not deletion.process_one():
            break
    assert notebooks.remove_deleted(session) == 1

    session.expire_all()
    assert session.get(Notebook, notebook_id) is None
    assert session.get(Conversation, cid) is None and _stored(session, cid) == []
    assert session.get(Conversation, kept) is not None and len(_stored(session, kept)) == 2


def test_deleting_a_conversation_removes_its_messages_and_writes_a_ledger_line(client, filed, session, model_server):
    key, org_id, notebook_id, *_ = filed
    scripted(model_server)
    cid = _new(client, key, notebook_id)
    _post(client, key, notebook_id, cid)

    client.delete(f"{_base(notebook_id)}/{cid}", headers=auth(key))

    assert session.scalar(select(func.count()).select_from(Message)) == 0
    (line,) = _ledger_lines()
    assert (line["kind"], line["conversation_id"], line["org_id"]) == ("conversation", cid, org_id)
    assert "requested_at" in line


def test_deleting_a_notebook_writes_one_ledger_line_however_often_it_is_asked(client, filed, session):
    key, org_id, notebook_id, *_ = filed

    for _ in range(2):
        assert client.delete(f"/v1/notebooks/{notebook_id}", headers=auth(key)).status_code == 202

    lines = [x for x in _ledger_lines() if x["kind"] == "notebook"]
    assert [(x["notebook_id"], x["org_id"]) for x in lines] == [(notebook_id, org_id)]
    assert {x["kind"] for x in _ledger_lines()} == {"notebook", "document"}  # and one per file


def test_ledger_lines_without_a_kind_are_documents(session):
    settings.deletion_ledger.write_text(json.dumps({"deletion_id": "del_1", "org_id": "o", "document_id": "d", "requested_at": "x"}) + "\n")
    assert [e["deletion_id"] for e in deletion._ledger()] == ["del_1"]
    assert deletion._ledger("notebook") == [] and deletion._ledger("conversation") == []


def test_a_restored_notebook_is_deleting_again_and_a_restored_conversation_is_deleted_again(
    client, filed, session, model_server, caplog
):
    key, org_id, notebook_id, *_ = filed
    scripted(model_server)
    gone = _new(client, key, notebook_id)
    _post(client, key, notebook_id, gone)
    kept = _new(client, key, notebook_id)
    _post(client, key, notebook_id, kept)
    client.delete(f"{_base(notebook_id)}/{gone}", headers=auth(key))
    deletion.ledger_item("notebook", org_id, notebook_id)  # as a deletion request would have written it
    deletion.ledger_item("notebook", org_id, "nb_never_existed")

    # A backup from before: the conversation and its messages are back, and the notebook is active.
    restored = Conversation(id=gone, org_id=org_id, notebook_id=notebook_id, title="back")
    session.add(restored)
    session.flush()
    session.add(Message(id=new_id("msg"), org_id=org_id, conversation_id=gone, position=0, role="user", content="back"))
    session.commit()

    with caplog.at_level(logging.WARNING):
        reopened = deletion.apply_ledger()

    session.expire_all()
    assert reopened == 0  # the number of documents reopened, as the CLI says
    assert "1 notebook(s) and 1 conversation(s) deleted again" in caplog.text and gone not in caplog.text
    assert session.get(Conversation, gone) is None and _stored(session, gone) == []
    assert session.get(Conversation, kept) is not None  # no line, no deletion
    notebook = session.get(Notebook, notebook_id)
    assert notebook.lifecycle == "deleting" and notebook.deletion_requested_at is not None
    assert _get(client, key, notebook_id, kept).status_code == 404
    assert deletion.apply_ledger() == 0  # nothing left to do: it is repeatable


def test_the_janitor_sweep_finishes_a_restored_notebook(client, filed, session, model_server):
    key, org_id, notebook_id, brake, fuel = filed
    brake_id = brake.id
    deletion.ledger_item("notebook", org_id, notebook_id)
    deletion.apply_ledger()
    for _ in range(3):  # the sweep asks for the files' deletion, the janitor purges them, the sweep removes the row
        deletion._sweep_notebooks()
        for _ in range(50):
            if not deletion.process_one():
                break
    session.expire_all()
    assert session.get(Notebook, notebook_id) is None and session.get(Document, brake_id) is None


# --- logs and the per-document prompt ---------------------------------------------------------------------------


def test_the_log_line_has_ids_and_counts_and_never_a_message_an_answer_a_quote_a_filter_a_path_or_a_title(
    client, filed, session, model_server, caplog
):
    key, org_id, notebook_id, *_ = filed
    scripted(model_server, answer_text="A very distinctive answer text.")
    cid = _new(client, key, notebook_id)
    first = f"{QUESTION} zebra-striped"
    filters = [f("file.path", "prefix", "x/")]

    with caplog.at_level(logging.DEBUG):
        _post(client, key, notebook_id, cid, first, filters=filters)
        second = _post(client, key, notebook_id, cid, "And the other one? giraffe", filters=filters).json()

    assert second["question"].endswith("REWRITTEN")
    for text in (first, "giraffe", "REWRITTEN", "distinctive answer", BRAKE, "x/", "brake.pdf", "Fleet ledger", "prefix"):
        assert text not in caplog.text, text
    lines = [r.getMessage() for r in caplog.records if r.name == "docintel.api" and cid in r.getMessage()]
    assert len(lines) == 2 and notebook_id in lines[0] and second["id"] in lines[1]
    assert "rewrite no" in lines[0] and "rewrite yes" in lines[1] and "1 passages" in lines[0] and "tokens" in lines[0]


def test_the_per_document_prompt_is_unchanged_and_a_notebook_prompt_names_each_file():
    from docintel.schema import SearchHit

    hits = [
        SearchHit(chunk_id="c1", kind="chunk", score=0.9, content="First text.", pages=[2], blocks=[]),
        SearchHit(chunk_id="c2", kind="chunk", score=0.8, content="Second text.", pages=[3, 5], blocks=[]),
    ]
    expected = (
        f"{answer.INSTRUCTION}\n\nPassages:\n\n[1] (page 2)\nFirst text.\n\n[2] (pages 3–5)\nSecond text.\n\nQuestion: Why?"
    )

    assert answer.prompt(hits, "Why?") == expected
    notebook = answer.prompt(hits, "Why?", ["a/x.pdf: Alpha", "b.pdf: Beta, gamma"])
    assert notebook == expected.replace(answer.INSTRUCTION, answer.NOTEBOOK_INSTRUCTION).replace(
        "(page 2)", "(a/x.pdf: Alpha, page 2)"
    ).replace("(pages 3–5)", "(b.pdf: Beta, gamma, pages 3–5)")


def test_a_notebook_reply_decides_found_after_the_answer(client, filed, model_server):
    key, _, notebook_id, *_ = filed
    scripted(model_server)

    assert _post(client, key, notebook_id, _new(client, key, notebook_id), QUESTION).status_code == 200

    (sent,) = [json.loads(r.content) for r in model_server.requests if r.url.path == "/v1/chat/completions"]
    assert list(sent["structured_outputs"]["json"]["properties"]) == ["citations", "answer", "found"]  # the reply's order
    assert list(answer.ANSWER_SCHEMA["properties"]) == ["found", "citations", "answer"]  # one document's, as M2c measured


def test_a_file_label_is_its_path_and_title_each_cut():
    doc = Document(filename="x.pdf", notebook_path="a/b/x.pdf", title="Alpha")
    assert notebooks.file_label(doc) == "a/b/x.pdf: Alpha"
    doc.title = None
    assert notebooks.file_label(doc) == "a/b/x.pdf: x"

    doc.notebook_path, doc.title = "d" * 300 + "/x.pdf", "T" * 300
    label = notebooks.file_label(doc)
    path, title = label.split(": ")
    assert path == "…" + doc.notebook_path[-notebooks.LABEL_PATH:] and path.endswith("/x.pdf")
    assert title == "T" * notebooks.LABEL_TITLE


# --- review fixes ------------------------------------------------------------------------------------------------


def _lock_attempt(cid: str) -> str:
    """Try to take the conversation's row from another session without waiting: "taken" or "held"."""
    from sqlalchemy.exc import OperationalError

    with SessionLocal() as other:
        try:
            other.execute(select(Conversation).where(Conversation.id == cid).with_for_update(nowait=True))
        except OperationalError:
            return "held"
        return "taken"


def test_managed_mode_holds_the_conversation_lock_through_the_model_calls(client, filed, session, model_server, monkeypatch):
    key, _, notebook_id, *_ = filed
    cid = _new(client, key, notebook_id)
    monkeypatch.setattr(settings, "models_managed", True)
    assert _post(client, key, notebook_id, cid).status_code == 503  # starts the server; commits are made here
    session.execute(update(ModelServer).values(state="ready", error=None))
    session.commit()
    seen = []
    scripted(model_server)
    inner = model_server.reply
    model_server.reply = lambda body: (seen.append(_lock_attempt(cid)), inner(body))[1]
    assert _post(client, key, notebook_id, cid).status_code == 200  # a first message: one answer call
    assert _post(client, key, notebook_id, cid, "And the other one?").status_code == 200  # a rewrite and an answer

    assert seen == ["held"] * 3
    assert _lock_attempt(cid) == "taken"  # and it is let go at the end


def test_two_overlapping_messages_give_one_answer_and_one_409(client, filed, session, model_server):
    import threading

    key, _, notebook_id, *_ = filed
    cid = _new(client, key, notebook_id)
    started, release, first = threading.Event(), threading.Event(), {}
    scripted(model_server)
    inner = model_server.reply

    def slow(body):
        started.set()
        release.wait(10)
        return inner(body)

    model_server.reply = slow
    worker = threading.Thread(target=lambda: first.update(r=_post(client, key, notebook_id, cid)))
    worker.start()
    assert started.wait(10)
    second = _post(client, key, notebook_id, cid)  # while the first is at the model
    release.set()
    worker.join(10)

    assert (second.status_code, second.json()["error"]["code"]) == (409, "conversation_busy")
    assert first["r"].status_code == 200
    assert [m.position for m in _stored(session, cid)] == [0, 1]


def test_messages_are_stamped_when_stored_not_when_the_transaction_began(client, filed, session, model_server):
    import time
    from datetime import UTC, datetime

    key, _, notebook_id, *_ = filed
    scripted(model_server)
    inner = model_server.reply
    model_server.reply = lambda body: (time.sleep(0.4), inner(body))[1]
    cid = _new(client, key, notebook_id)
    before = datetime.now(UTC)

    _post(client, key, notebook_id, cid)

    user, assistant = _stored(session, cid)
    assert (user.created_at - before).total_seconds() >= 0.35 and user.created_at <= assistant.created_at
    assert (session.get(Conversation, cid).updated_at - before).total_seconds() >= 0.35


def test_a_failed_message_logs_its_ids_the_error_and_seconds_only(client, filed, model_server, caplog):
    key, _, notebook_id, *_ = filed
    model_server.reply = lambda body: "zzz secret reply"
    cid = _new(client, key, notebook_id)

    with caplog.at_level(logging.DEBUG):
        r = _post(client, key, notebook_id, cid, "a very private question about brake")
        missing = _post(client, key, notebook_id, "conv_none", QUESTION)

    assert (r.status_code, missing.status_code) == (502, 404)
    lines = [x.getMessage() for x in caplog.records if x.name == "docintel.api" and "failed" in x.getMessage()]
    assert any(cid in x and "answer_failed" in x and " s" in x for x in lines) and any("not_found" in x for x in lines)
    assert "private question" not in caplog.text and "secret reply" not in caplog.text


def test_block_ids_repeat_from_file_to_file_so_budget_only_dedupes_within_a_chunk_set():
    from docintel.schema import Cite, SearchHit

    box = BBox(left=0, top=0, width=1, height=1, page=1, original_page=1)

    def hit(kind, set_id, rows=None, content="x"):
        return SearchHit(chunk_id=f"{kind}-{set_id}", kind=kind, score=1.0, content=content, pages=[1], chunk_set_id=set_id,
                         blocks=[Cite(id="p1-b2", type="Table", page=1, bbox=box, rows=rows)])

    chunk_a, row_a, row_b = hit("chunk", "A"), hit("table_row", "A", [3, 3]), hit("table_row", "B", [3, 3])
    assert answer.budget([chunk_a, row_b]) == [chunk_a, row_b]  # another file's p1-b2 is another block
    assert answer.budget([chunk_a, row_a]) == [chunk_a]  # the same file's is held by the chunk, as before
    figure = hit("figure", "B", content="line one\nline two")
    held = hit("chunk", "A", content="line one\nline two")
    assert answer.budget([held, figure])[1].content == "line one\nline two"  # not cut by another file's chunk


def test_a_passage_with_no_pages_below_the_threshold_abstains_without_building_the_prompt():
    from docintel.schema import SearchHit

    weak = SearchHit(chunk_id="c", kind="chunk", score=0.0, content="x", pages=[], blocks=[])
    out = answer.respond([weak], lambda: 1 / 0, lambda hit: None, "search", 0.0)  # the prompt would raise
    assert (out.status, out.reply) == ("not_found", None)
