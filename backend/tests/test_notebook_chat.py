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
from docintel.gpu import model_server as managed, models
from docintel.retrieval import answer, search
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
    """The prompt of every chat request, in order, without those that ask what kind of question it is."""
    prompts = [json.loads(r.content)["messages"][0]["content"] for r in server.requests if r.url.path == "/v1/chat/completions"]
    return [p for p in prompts if not p.startswith(answer.KIND_INSTRUCTION)]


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
        if prompt.startswith(answer.KIND_INSTRUCTION):
            return "A"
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
    assert _passages(prompts[0])[1][0] == "x/brake.pdf, page 1"  # [n] (path, page p)
    assert "\n\nFiles:\nx/brake.pdf: Fleet ledger\n\nPassages:\n\n[1]" in prompts[0]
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


def test_a_message_the_passages_do_not_match_is_not_found_before_an_answer_is_asked_for(client, filed, session, model_server):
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
    notebook = answer.prompt(hits, "Why?", [("a/x.pdf", "Alpha"), ("b.pdf", "Beta, gamma")])
    assert notebook == expected.replace(
        f"{answer.INSTRUCTION}\n\n", f"{answer.NOTEBOOK_INSTRUCTION}\n\nFiles:\na/x.pdf: Alpha\nb.pdf: Beta, gamma\n\n"
    ).replace("(page 2)", "(a/x.pdf, page 2)").replace("(pages 3–5)", "(b.pdf, pages 3–5)")
    twice = answer.prompt(hits, "Why?", [("a/x.pdf", "Alpha")] * 2)
    assert twice.count("Alpha") == 1 and twice.count("(a/x.pdf, page") == 2  # what a file is stands there once
    many = answer.prompt(hits * 15, "Why?", [(f"{n}.pdf", "é" * 200) for n in range(30)])
    assert many.count("é") == answer.ABOUT_CHARS  # with many files, less of each

def test_a_notebook_reply_decides_found_after_the_answer(client, filed, model_server):
    key, _, notebook_id, *_ = filed
    scripted(model_server)

    assert _post(client, key, notebook_id, _new(client, key, notebook_id), QUESTION).status_code == 200

    kind, sent = [json.loads(r.content) for r in model_server.requests if r.url.path == "/v1/chat/completions"]
    assert kind["structured_outputs"] == {"choice": ["A", "B"]}
    assert list(sent["structured_outputs"]["json"]["properties"]) == ["citations", "answer", "found"]  # the reply's order
    assert list(answer.ANSWER_SCHEMA["properties"]) == ["found", "citations", "answer"]  # one document's, as M2c measured


def test_the_prompt_says_what_a_file_is_with_the_guide_of_the_set_it_answers_from(client, filed, session, model_server):
    key, _, notebook_id, _, _ = filed
    session.execute(update(ChunkSet).values(guide="Ledger of the Northwind fleet, 2026"))
    session.commit()
    scripted(model_server)

    body = _post(client, key, notebook_id, _new(client, key, notebook_id), QUESTION).json()

    assert "\nx/brake.pdf: Ledger of the Northwind fleet, 2026\n" in _chats(model_server)[0]
    assert body["passages"][0]["title"] == "Fleet ledger"  # the response keeps the title


def test_a_file_label_is_its_path_and_guide_else_title_each_cut():
    doc = Document(filename="x.pdf", notebook_path="a/b/x.pdf", title="Alpha")
    assert notebooks.file_label(doc) == notebooks.file_label(doc, "") == ("a/b/x.pdf", "Alpha")
    assert notebooks.file_label(doc, "Annual report of Beta") == ("a/b/x.pdf", "Annual report of Beta")
    doc.title = None
    assert notebooks.file_label(doc) == ("a/b/x.pdf", "x")

    doc.notebook_path, doc.title = "d" * 300 + "/x.pdf", "T" * 300
    path, title = notebooks.file_label(doc)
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
    assert _post(client, key, notebook_id, cid).status_code == 200  # a first message: its kind and an answer
    assert _post(client, key, notebook_id, cid, "And the other one?").status_code == 200  # a rewrite, the kind, an answer

    assert seen == ["held"] * 5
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


# --- detailed answers -------------------------------------------------------------------------------------------


def _written(points, number=lambda quote: 1):
    """A reply in DETAIL_FORM with `points`: (heading, quote, point)."""
    lines, last = ["Topics: costs; fuel"], None
    for heading, quote, point in points:
        lines += [f"## {heading}"] * (heading != last) + [f'[{number(quote)}] "{quote}"', f"- {point}"]
        last = heading
    text = "\n".join(lines)
    assert re.fullmatch(answer.DETAIL_FORM, text)  # a reply the model server's constraint lets through
    return text


def _same_notes(prompt):
    """A reply to NOTES_INSTRUCTION that changes no point."""
    return prompt.partition("\n\nPoints:\n")[2]


def detailed(server, points, *, overview="Two costs are given."):
    """The model server's replies: every question wants detail, and the answer has `points`: (heading, quote, point)."""

    def reply(body):
        prompt = body["messages"][0]["content"]
        if prompt.startswith(answer.KIND_INSTRUCTION):
            return "B"
        if prompt.startswith(answer.TOPICS_INSTRUCTION):
            return "\n".join(["- fuel card limit"] * answer.TOPICS)
        if prompt.startswith(answer.HOLDS_INSTRUCTION):
            return "yes"
        if prompt.startswith(answer.OVERVIEW_INSTRUCTION):
            return overview
        if prompt.startswith(answer.NOTES_INSTRUCTION):
            return _same_notes(prompt)
        passages = _passages(prompt)
        return _written(points, lambda quote: next((n for n, (_, t) in passages.items() if quote in t), 1))

    server.reply = reply


def test_a_broad_question_gets_an_overview_and_cited_points_under_headings(client, filed, session, model_server):
    key, _, notebook_id, brake, fuel = filed
    detailed(model_server, [("Repairs", BRAKE, "The brake service cost $450.58 [12]."), ("Fuel", FUEL, "The card stops at $300 a week."),
                            ("repairs", BRAKE, "It was for NW-305.")])
    cid = _new(client, key, notebook_id)

    body = _post(client, key, notebook_id, cid, "Summarise the fuel and brake service costs").json()

    assert body["content"] == (
        "Two costs are given.\n\n**Repairs**\n- The brake service cost $450.58. [1]\n- It was for NW-305. [2]\n\n"
        "**Fuel**\n- The card stops at $300 a week. [3]"
    )
    assert [c["document_id"] for c in body["citations"]] == [brake.id, brake.id, fuel.id]
    assert (body["status"], [c["match"] for c in body["citations"]]) == ("verified", ["exact"] * 3)
    assert _stored(session, cid)[-1].content == body["content"]
    _, holds, points, *last = _chats(model_server)
    (overview,) = [p for p in last if p.startswith(answer.OVERVIEW_INSTRUCTION)]
    (notes,) = [p for p in last if p.startswith(answer.NOTES_INSTRUCTION)]  # sent side by side, in either order
    assert notes.endswith("\n\nPoints:\n1. The brake service cost $450.58 [12].\n2. It was for NW-305.\n3. The card stops at $300 a week.")
    assert BRAKE in holds and FUEL in holds
    assert points.startswith(answer.DETAIL_INSTRUCTION) and "(x/brake.pdf, page" in points
    assert overview.endswith("- The brake service cost $450.58 [12].\n- It was for NW-305.\n- The card stops at $300 a week.")


def test_a_detailed_answer_also_reads_what_its_topics_find(client, filed, model_server):
    key, _, notebook_id, *_ = filed
    detailed(model_server, [("Fuel", FUEL, "The card stops at $300 a week.")])

    body = _post(client, key, notebook_id, _new(client, key, notebook_id), "Summarise the brake service").json()

    topics, _, points, *_ = _chats(model_server)
    assert topics.endswith("\n\nQuestion: Summarise the brake service") and FUEL in points  # the question holds no word of it
    assert body["status"] == "verified"


def test_a_detailed_answer_also_reads_the_pages_the_model_picks_from_their_summaries(client, filed, session, model_server):
    key, org_id, notebook_id, *_ = filed
    said = "Tyres are turned twice a year."  # shares no word with the question or the topics
    tyres = _file(session, org_id, notebook_id, "z/tyres.pdf", [said, "The brake service comes first.", "Summary of costs."], title="Tyres")
    session.execute(update(ChunkRow).where(ChunkRow.content == "Summary of costs.").values(kind="page", pages=[1]))
    session.commit()
    detailed(model_server, [("Tyres", said, "They are turned twice a year.")])

    body = _post(client, key, notebook_id, _new(client, key, notebook_id), "Summarise the costs").json()

    (pick,) = [p for p in _chats(model_server) if p.startswith(answer.PAGES_INSTRUCTION)]
    assert pick.endswith("\n\n1. (z/tyres.pdf: Tyres, page 1) Summary of costs.\n\nQuestion: Summarise the costs")
    assert [(c["document_id"], c["match"]) for c in body["citations"]] == [(tyres.id, "exact")]
    assert not any("Summary of costs." in p for p in _chats(model_server) if p != pick)


def _summaries(*lengths):
    """Page summaries in score order: two files in turn, the later pages first."""
    return [ChunkRow(id=str(i), chunk_set_id=f"cs{i % 2}", kind="page", ordinal=99 - i, content="s" * n, pages=[99 - i])
            for i, n in enumerate(lengths)]


@pytest.mark.parametrize("reply, picked", [("2, 1", [97, 95]), ("5, 5, 9, 1", [96, 95]), ("7", [])])
def test_the_pages_are_picked_by_number_from_summaries_ordered_by_file_and_page(monkeypatch, reply, picked):
    told = []
    monkeypatch.setattr(models, "chat", lambda image, prompt, **options: told.append(prompt) or models.Reply(reply, None, "stop", 1, 1))

    out = answer.pick_pages("Q", _summaries(*[10] * 6), {"cs0": "a.pdf", "cs1": "b.pdf"})

    assert re.findall(r"^(\d+)\. \((\S+), page (\d+)\) s", told[0], re.M) == [
        ("1", "a.pdf", "95"), ("2", "a.pdf", "97"), ("3", "a.pdf", "99"), ("4", "b.pdf", "94"), ("5", "b.pdf", "96"), ("6", "b.pdf", "98"),
    ]
    assert [r.pages[0] for r in out] == picked


def test_the_summaries_the_model_picks_from_fit_its_context(monkeypatch):
    told = []
    monkeypatch.setattr(models, "chat", lambda image, prompt, **options: told.append(prompt) or models.Reply("1", None, "stop", 1, 1))
    answer.pick_pages("Q", _summaries(*[answer.PAGES_CHARS // 3] * 5), {"cs0": "a.pdf", "cs1": "b.pdf"})
    assert len(re.findall(r"^\d+\. ", told[0], re.M)) == 3
    assert answer.pick_pages("Q", [], {}) == [] and len(told) == 1  # files indexed before page summaries: nothing to pick


def test_a_point_whose_quote_is_not_in_the_files_makes_the_answer_unverified(client, filed, model_server):
    key, _, notebook_id, *_ = filed
    detailed(model_server, [("A", BRAKE, "One."), ("A", "Nobody wrote this sentence anywhere.", "Two.")])

    body = _post(client, key, notebook_id, _new(client, key, notebook_id), "Summarise the brake service costs").json()

    assert (body["status"], body["confidence"], [c["match"] for c in body["citations"]]) == ("unverified", "low", ["exact", None])


def test_a_detailed_reply_without_points_is_not_found(client, filed, model_server):
    key, _, notebook_id, *_ = filed
    detailed(model_server, [])

    body = _post(client, key, notebook_id, _new(client, key, notebook_id), "Summarise the brake service costs").json()

    assert (body["status"], body["content"], body["citations"]) == ("not_found", None, [])


@pytest.mark.parametrize("logprobs, calls", [((-0.01, -0.01), 2), ((-0.01, -0.5), 6)])  # 0.99 sure of both; 0.6 of one
def test_only_a_sure_no_of_every_part_stops_a_detailed_answer_before_it_is_written(monkeypatch, logprobs, calls):
    from docintel.gpu import models

    sent = []

    def chat_(image, prompt, **options):
        sent.append(prompt)
        if options.get("choice"):
            logprob = logprobs[prompt.startswith("second")]
            return models.Reply("no", logprob, "stop", 100, 1, ["no"], [logprob])
        if prompt.startswith(answer.NOTES_INSTRUCTION):
            return models.Reply(_same_notes(prompt), None, "stop", 1, 1)
        return models.Reply("All." if prompt.startswith(answer.OVERVIEW_INSTRUCTION) else _written([("H", "first", "It is so.")]), None, "stop", 1, 1)

    monkeypatch.setattr(models, "chat", chat_)
    monkeypatch.setattr(answer, "_locate", lambda *args: [])
    big = "x" * answer.DETAIL_PART_CHARS
    out = answer.respond_detail(_hits("first " + big, "second " + big), "Q", lambda passages, instruction: passages[0].content,
                                lambda hit: ParseResponse.model_construct(result=FullResult(chunks=[])), 0.0)

    assert (len(sent), out.status == "not_found", out.answer is None) == (calls, calls == 2, calls == 2)


def _hits(*texts):
    from docintel.schema import SearchHit

    return [SearchHit(chunk_id=f"c{i}", kind="chunk", score=0.9, content=t, pages=[1], blocks=[]) for i, t in enumerate(texts)]


def test_a_prompt_the_model_has_no_room_for_is_sent_again_with_fewer_passages(monkeypatch):
    import httpx

    from docintel.gpu import models

    sent = []

    def chat_(image, prompt, **options):
        sent.append(prompt)
        raise httpx.HTTPStatusError("too long", request=httpx.Request("POST", "http://vlm.test"), response=httpx.Response(400))

    monkeypatch.setattr(models, "chat", chat_)
    with pytest.raises(answer.AnswerFailed, match="HTTP 400"):
        answer.respond_detail(_hits(*"abcdefghi"), "Q", lambda passages, instruction: "".join(p.content for p in passages),
                              lambda hit: None, 0.0)
    assert sent == ["abcdefghi", "abcdef", "abcd"]


def test_each_call_reads_its_part_and_points_cite_passages_by_their_number_among_all(monkeypatch):
    from docintel.gpu import models

    texts = [f"{name} " + "x" * (answer.DETAIL_PART_CHARS // 2) for name in ("first", "second", "third")]

    def chat_(image, prompt, **options):
        if prompt.startswith(answer.OVERVIEW_INSTRUCTION):
            return models.Reply("All.", None, "stop", 10, 5)
        if prompt.startswith(answer.NOTES_INSTRUCTION):
            return models.Reply(_same_notes(prompt), None, "stop", 10, 5)
        if options.get("choice"):
            return models.Reply("yes", 0.0, "stop", 1, 1, ["yes"], [0.0])
        return models.Reply(_written([("H", prompt.split()[0], f"It says {prompt.split()[0]}.")]), None, "stop", 100, 50)

    monkeypatch.setattr(models, "chat", chat_)
    monkeypatch.setattr(answer, "_locate", lambda *args: [])
    out = answer.respond_detail(_hits(*texts), "Q", lambda passages, instruction: passages[0].content, lambda hit: ParseResponse.model_construct(
        result=FullResult(chunks=[])), 0.0)

    assert out.answer == "All.\n\n**H**\n- It says first. [1]\n- It says second. [2]\n- It says third. [3]"
    assert [c.passage for c in out.citations] == [1, 2, 3]
    # Every call's: one that asks whether they answer, reading all three, then three that write, the overview and the notes.
    assert (out.reply.prompt_tokens, out.reply.completion_tokens) == (321, 161)


def _points(n):
    return [answer._Point(heading=f"Own {i}", passage=i, quote=f"q{i}", text=f"Point {i}.") for i in range(1, n + 1)]


def test_points_under_many_headings_are_arranged_under_a_few_without_losing_one(monkeypatch):
    sent = []

    def chat_(image, prompt, **options):
        sent.append(prompt)
        assert re.fullmatch(options["regex"], written)
        return models.Reply(written, None, "stop", 10, 5)

    monkeypatch.setattr(models, "chat", chat_)
    written = "A. **Costs**\nB. Fuel\nC. Staff\n\n1 B\n2 A\n3 G\n4 A\n5 C\n6 B\n7 A\n8 A"  # no heading G

    points, replies = answer._arrange(_points(8), "Q")

    assert sent[0].startswith(answer.ARRANGE_INSTRUCTION) and sent[0].endswith("\n\nQuestion: Q\n\nPoints:\n" + "\n".join(
        f"{i}. Point {i}." for i in range(1, 9)))
    assert [(p.heading, p.passage) for p in points] == [
        ("Costs", 2), ("Costs", 4), ("Costs", 7), ("Costs", 8), ("Fuel", 1), ("Fuel", 6), ("Staff", 5), ("Own 3", 3),
    ]
    assert len(replies) == 1
    assert answer._arrange(_points(7), "Q") == (_points(7), []) and len(sent) == 1  # few enough as they are


@pytest.mark.parametrize("cut", ["A. Costs\nB. Fuel\nC. Staff\n\n1 B\n2 ", "A. Costs\nB. Fu"])
def test_an_arrangement_cut_off_keeps_every_point(monkeypatch, cut):
    monkeypatch.setattr(models, "chat", lambda image, prompt, **options: models.Reply(cut, None, "length", 10, 5))
    points, _ = answer._arrange(_points(9), "Q")
    assert sorted(p.passage for p in points) == list(range(1, 10))


def _with_texts(*texts):
    return [answer._Point(heading="H", passage=i, quote="q", text=t) for i, t in enumerate(texts, 1)]


def test_points_over_the_cap_are_in_no_part_of_the_answer(client, filed, model_server, monkeypatch):
    key, _, notebook_id, brake, fuel = filed
    monkeypatch.setattr(answer, "POINTS", 2)
    detailed(model_server, [("Costs", BRAKE, "The brake service costs rose."), ("Fuel", FUEL, "Fuel stops early."), ("Rest", BRAKE, "Nobody objected.")])

    body = _post(client, key, notebook_id, _new(client, key, notebook_id), "Summarise the fuel and brake service costs").json()

    assert body["content"].endswith("\n\n**Costs**\n- The brake service costs rose. [1]\n\n**Fuel**\n- Fuel stops early. [2]")
    assert [c["document_id"] for c in body["citations"]] == [brake.id, fuel.id]
    assert not any("Nobody objected" in p for p in _chats(model_server))


@pytest.mark.parametrize("written, finish, notes", [
    ("1. Paid in 2024: $450.\n2. Vans: 7.", "stop", ["Paid in 2024: $450.", "Vans: 7."]),
    ("1. Paid in 2024: $540.\n2. Vans: 7.", "stop", [None, "Vans: 7."]),  # a number the point hasn't
    ("1. Paid: $450.\n2. Va", "length", ["Paid: $450.", None]),  # cut off
])
def test_a_point_is_made_a_short_note_unless_the_note_has_another_number_or_is_cut_off(monkeypatch, written, finish, notes):
    def chat_(image, prompt, **options):
        assert prompt.startswith(answer.NOTES_INSTRUCTION) and prompt.endswith(
            "\n\nQuestion: Q\n\nPoints:\n1. The sum of $450 was paid in 2024.\n2. There were 7 vans in all.")
        assert re.fullmatch(options["regex"], written)
        return models.Reply(written, None, finish, 10, 5)

    monkeypatch.setattr(models, "chat", chat_)
    points = _with_texts("The sum of $450 was paid in 2024.", "There were 7 vans in all.")

    made, _ = answer._notes(points, "Q")

    assert [made.get(p.text) for p in points] == notes


def test_every_point_of_a_long_answer_is_made_short_a_few_at_a_time(client, filed, model_server, monkeypatch):
    key, _, notebook_id, *_ = filed
    monkeypatch.setattr(answer, "NOTES", 2)
    texts = ["Costs were high in all the years.", "Fuel stops early on each day.", "Nobody has objected to this."]
    detailed(model_server, [("Costs", BRAKE, t) for t in texts])
    written = model_server.reply

    def reply(body):
        prompt = body["messages"][0]["content"]
        if not prompt.startswith(answer.NOTES_INSTRUCTION):
            return written(body)
        return "\n".join(" ".join(line.split()[:3]) + "." for line in _same_notes(prompt).split("\n"))  # each one's first two words

    model_server.reply = reply

    body = _post(client, key, notebook_id, _new(client, key, notebook_id), "Summarise the brake service costs").json()

    assert body["content"].endswith("**Costs**\n- Costs were. [1]\n- Fuel stops. [2]\n- Nobody has. [3]")
    assert len([p for p in _chats(model_server) if p.startswith(answer.NOTES_INSTRUCTION)]) == 2


def test_a_detailed_answer_numbers_its_citations_as_its_points_are_arranged(client, filed, model_server, monkeypatch):
    monkeypatch.setattr(answer, "HEADINGS", 5)  # one call writes six at most
    key, _, notebook_id, brake, fuel = filed
    texts = ["Cost was high.", "Fuel stops early.", "Nobody objected.", "Rain fell often.", "Seven vans left.", "Drivers were paid."]
    detailed(model_server, [(f"Heading {i}", FUEL if i == 1 else BRAKE, t) for i, t in enumerate(texts)])
    points = model_server.reply

    def reply(body):
        if body["messages"][0]["content"].startswith(answer.ARRANGE_INSTRUCTION):
            return "A. Money\nB. Fuel\nC. Rest\n\n" + "\n".join(f"{n} {'ABCCCA'[n - 1]}" for n in range(1, 7))
        return points(body)

    model_server.reply = reply

    body = _post(client, key, notebook_id, _new(client, key, notebook_id), "Summarise the fuel and brake service costs").json()

    assert "**Money**\n- Cost was high. [1]\n- Drivers were paid. [2]\n\n**Fuel**\n- Fuel stops early. [3]\n\n**Rest**\n" in body["content"]
    assert [c["document_id"] for c in body["citations"]] == [brake.id, brake.id, fuel.id] + [brake.id] * 3


def test_a_reply_cut_off_loses_its_last_line_and_keeps_the_rest():
    whole = _written([("A", "One quote.", "One point."), ("B", "Another quote.", "Another point.")])

    points = answer._read_points(whole[: whole.index("Another point.") + 5], cut=True)

    assert [(p.heading, p.passage, p.quote, p.text) for p in points] == [("A", 1, "One quote.", "One point.")]


def test_a_point_said_twice_is_dropped_and_one_headings_points_stand_together():
    points = answer._read_points(_written([
        ("Costs", "One quote.", "The brake service cost $450.58."), ("Fuel", "Another quote.", "The brake service cost $450.58!"),
        ("Fuel", "Another quote.", "Fuel stops at $300 a week."), ("costs", "One quote.", "The clutch repair cost more."),
    ]), cut=False)

    assert [(p.heading, p.text) for p in answer._merge(points)] == [
        ("Costs", "The brake service cost $450.58."), ("costs", "The clutch repair cost more."), ("Fuel", "Fuel stops at $300 a week."),
    ]


@pytest.mark.parametrize("written, shown", [
    (r"uses $h$ heads and $h=8$", r"uses \(h\) heads and \(h=8\)"),
    (r"divides by $\sqrt{d_{k}}$ as in [12]", r"divides by \(\sqrt{d_{k}}\) as in"),
    ("costs $7.00 a search and $9.00 a metre", "costs $7.00 a search and $9.00 a metre"),
    (r"$O(1)$ steps while $n < d$", r"\(O(1)\) steps while \(n < d\)"),
    ("from US$5 to US$7, $5m–$7m or $300/$400", "from US$5 to US$7, $5m–$7m or $300/$400"),
    (r"from \(d_k\) [3, 7] on", r"from \(d_k\) on"),
])
def test_formulas_take_one_form_and_a_papers_own_reference_marks_go(written, shown):
    assert answer._plain(written) == shown


def test_a_formula_in_a_heading_takes_that_form_too():
    point = answer._Point(heading="Updating $W_t$", passage=1, quote="q", text="It converges.")
    assert answer._markdown([point], "") == "**Updating \\(W_t\\)**\n- It converges. [1]"


def test_a_reference_list_is_left_out_of_what_a_detailed_answer_reads(session, world):
    from docintel.schema import SearchHit

    _, org_id, notebook_id = world
    _file(session, org_id, notebook_id, "paper.pdf", [
        "The model attends to every word of the sentence.", "Smith. Attention in models. 2015.",
        "See the references in Appendix A for attention.",
    ])
    rows = list(session.scalars(select(ChunkRow).order_by(ChunkRow.ordinal)))
    paths = ["Paper › 3 Model", "Paper › References", "Paper › 4 References to the appendix"]
    hits = []
    for row, path in zip(rows, paths, strict=True):
        session.execute(update(ChunkRow).where(ChunkRow.id == row.id).values(embed=f"{path}\n{row.content}"))
        hits.append(SearchHit(chunk_id=row.id, kind="chunk", score=0.9, content=row.content, pages=[1], blocks=[]))
    session.commit()

    assert answer.widen(session, [hits]) == [hits[0], hits[2]]
    second = ChunkRow(chunk_set_id=rows[0].chunk_set_id, kind="page", pages=[2])  # the page of the reference list
    assert answer.widen(session, [hits], [second]) == [hits[0], hits[2]]


def test_the_chunks_of_the_picked_pages_are_read_in_turn_with_what_the_searches_found(session, world):
    _, org_id, notebook_id = world
    texts = ["one", "two", "three", "four", "five"]
    _file(session, org_id, notebook_id, "a.pdf", texts)
    _file(session, org_id, notebook_id, "b.pdf", ["other file"] * 5)
    rows = {r.content: r for r in session.scalars(select(ChunkRow))}
    session.execute(update(ChunkRow).where(ChunkRow.content == "two").values(pages=[2, 3]))
    session.execute(update(ChunkRow).where(ChunkRow.content == "five").values(kind="page", pages=[3]))
    session.commit()
    found = [search.hit(rows[t], 0.9) for t in ("one", "three")]

    read = answer.widen(session, [found], [rows["five"]])

    assert [h.content for h in read] == ["one", "two", "three"]  # page 3 holds "two" and "three"; never its summary


def test_the_searches_of_a_detailed_answer_are_fused_and_the_questions_own_counts_twice(session, world):
    a, b, c = _hits("a", "b", "c")
    assert answer.widen(session, [[a], [b], [c]])[0] == a  # each first in its own search
    assert answer.widen(session, [[a], [b, c], [b, c], [b]]) == [b, a, c]  # found by three
