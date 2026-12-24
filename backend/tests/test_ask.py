import json
import logging
import os
import re

import httpx
import pytest
from sqlalchemy import func, select, text, update

from lexer_studio.gpu import models
from lexer_studio.config import settings
from lexer_studio.db import Base, ChunkRow, ChunkSet, Job, ModelServer, ParseResult
from lexer_studio.retrieval import answer
from lexer_studio.retrieval.chunking import PATH_SEP
from lexer_studio.schema import BBox, Cite, SearchHit
from lexer_studio.storage import storage
from tests import test_search
from tests.conftest import auth, upload, work_one
from tests.test_search import _blocks

indexed = test_search.indexed  # the fixture, shared with test_search

VANS = "Rolled out route optimisation to all 412 metro vans"  # digital.pdf, block p1-b9 only
QUESTION = "How many metro vans got route optimisation?"


def _ask(client, key, doc_id, question=QUESTION):
    return client.post(f"/v1/documents/{doc_id}/ask", headers=auth(key), json={"question": question})


def _chats(server) -> list[dict]:
    return [json.loads(r.content) for r in server.requests if r.url.path == "/v1/chat/completions"]


def _passages(body: dict) -> dict[int, str]:
    """The numbered passages of a chat request's prompt."""
    prompt = body["messages"][0]["content"].split("\n\nQuestion: ")[0]
    parts = re.split(r"\n\n\[(\d+)\] \(pages? [^)]*\)\n", prompt)
    return {int(n): t for n, t in zip(parts[1::2], parts[2::2], strict=True)}


def _reply(found=True, citations=(), answer="Every one of them."):
    return json.dumps({"found": found, "citations": [{"passage": n, "quote": q} for n, q in citations],
                       "answer": answer})


def quoting(*quotes, where=None, answer="Every one of them."):
    """A reply citing each quote from the first passage for which `where` holds (default: holding the quote)."""

    def reply(body):
        passages = _passages(body)
        pick = [next(n for n, t in passages.items() if (where(t) if where else q in t)) for q in quotes]
        return _reply(citations=list(zip(pick, quotes, strict=True)), answer=answer)

    return reply


def _chunk_ids(session, doc_id, kind="chunk"):
    set_id = session.scalar(select(ChunkSet.id).where(ChunkSet.document_id == doc_id))
    return session.scalars(
        select(ChunkRow.id).where(ChunkRow.chunk_set_id == set_id, ChunkRow.kind == kind).order_by(ChunkRow.ordinal)
    ).all()


def test_by_default_even_a_small_document_is_answered_from_reranked_hits(client, orgs, indexed, model_server):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    model_server.reply = quoting(VANS)

    body = _ask(client, key, doc_id).json()

    assert (body["context"], body["status"]) == ("search", "verified")


def test_the_whole_document_as_context_and_an_exact_quote_cites_its_block(
    client, orgs, session, indexed, model_server, monkeypatch
):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    monkeypatch.setattr(answer, "WHOLE_DOC_CHARS", 10**6)  # off by default since Phase 9; the eval still uses it
    model_server.reply = quoting(VANS, answer="All 412 metro vans.")

    r = _ask(client, key, doc_id)

    assert r.status_code == 200
    body = r.json()
    chunk_set = session.scalar(select(ChunkSet).where(ChunkSet.document_id == doc_id))
    assert (body["parse_result_id"], body["chunk_set_id"]) == (chunk_set.parse_result_id, chunk_set.id)
    assert (body["status"], body["confidence"], body["answer"]) == ("verified", "high", "All 412 metro vans.")
    assert body["context"] == "document"
    assert [p["chunk_id"] for p in body["passages"]] == _chunk_ids(session, doc_id)  # every chunk, in order
    assert {p["score"] for p in body["passages"]} == {0.0}
    (citation,) = body["citations"]
    assert (citation["quote"], citation["match"]) == (VANS, "exact")
    assert [b["id"] for b in citation["blocks"]] == ["p1-b9"]
    block = _blocks(client, key, doc_id)["p1-b9"]
    assert (citation["blocks"][0]["page"], citation["blocks"][0]["bbox"]) == (block["bbox"]["page"], block["bbox"])
    assert body["model"] == f"{settings.vlm_model}@{settings.vlm_revision}"


def test_a_large_document_is_answered_from_reranked_hits_within_the_budget(
    client, orgs, session, indexed, model_server, monkeypatch
):
    key, _ = orgs
    doc_id = indexed(key, "handbook.pdf", size=600)
    monkeypatch.setattr(answer, "WHOLE_DOC_CHARS", 1000)
    model_server.reply = lambda body: _reply(found=False)
    question = "Who manages the Perth Central depot?"
    top = client.post(f"/v1/documents/{doc_id}/search", headers=auth(key), json={"query": question}).json()["hits"][0]

    body = _ask(client, key, doc_id, question).json()

    assert body["context"] == "search"
    passages = body["passages"]
    assert passages[0]["chunk_id"] == top["chunk_id"]
    assert [p["score"] for p in passages] == sorted((p["score"] for p in passages), reverse=True)
    assert 1 < len(passages) and sum(len(p["content"]) for p in passages) <= answer.CONTEXT_CHARS
    for k, p in enumerate(passages):  # no table row is read twice: once in a chunk before it, once as a row
        if p["kind"] == "table_row":
            (row,) = p["blocks"]
            r = row["rows"][0]
            assert not any(c["id"] == row["id"] and (c["rows"] is None or c["rows"][0] <= r <= c["rows"][1])
                           for q in passages[:k] if q["kind"] == "chunk" for c in q["blocks"])

    monkeypatch.setattr(answer, "CONTEXT_CHARS", 1)
    assert [p["chunk_id"] for p in _ask(client, key, doc_id, question).json()["passages"]] == [top["chunk_id"]]


def test_a_table_row_passage_cites_the_rows_cells(client, orgs, indexed, model_server, monkeypatch):
    key, _ = orgs
    doc_id = indexed(key, "handbook.pdf", size=600)
    monkeypatch.setattr(answer, "WHOLE_DOC_CHARS", 1000)

    def rerank(query, docs):  # word overlap, shorter entries first: the row outranks the chunk holding its table
        words = set(re.findall(r"\w+", query.lower()))
        return [max(0.0, len(words & set(re.findall(r"\w+", d.lower()))) / len(words) - len(d) / 1e6) for d in docs]

    monkeypatch.setattr(models, "rerank", rerank)
    model_server.reply = quoting("DEP-GEE-01", where=lambda t: "DEP-GEE-01" in t and "|" not in t)  # a row record

    body = _ask(client, key, doc_id, "depot code DEP-GEE-01 Geelong").json()

    (citation,) = body["citations"]
    assert body["passages"][citation["passage"] - 1]["kind"] == "table_row"
    assert citation["match"] == "exact"
    (cite,) = citation["blocks"]
    block = _blocks(client, key, doc_id)[cite["id"]]
    assert block["type"] == "Table" and cite["cells"]
    (row,) = {c["row"] for c in cite["cells"]}
    assert cite["rows"] == [row, row]
    cells = {(c["row"], c["col"]): c for c in block["cells"]}
    assert any(cells[(row, c["col"])]["text"] == "DEP-GEE-01" for c in cite["cells"])


def test_a_quote_from_a_table_in_a_chunk_cites_its_row(client, orgs, indexed, model_server, monkeypatch):
    key, _ = orgs
    doc_id = indexed(key, "handbook.pdf", size=600)
    monkeypatch.setattr(answer, "WHOLE_DOC_CHARS", 10**6)  # the whole document: chunks only, no row entries
    model_server.reply = quoting("DEP-GEE-01", where=lambda t: "DEP-GEE-01" in t)

    body = _ask(client, key, doc_id, "depot code DEP-GEE-01 Geelong").json()

    assert body["context"] == "document"
    (citation,) = body["citations"]
    assert body["passages"][citation["passage"] - 1]["kind"] == "chunk"
    (cite,) = citation["blocks"]
    block = _blocks(client, key, doc_id)[cite["id"]]
    assert block["type"] == "Table" and cite["cells"]
    (row,) = {c["row"] for c in cite["cells"]}
    assert cite["rows"] == [row, row]
    cells = {(c["row"], c["col"]): c for c in block["cells"]}
    assert any(cells[(row, c["col"])]["text"] == "DEP-GEE-01" for c in cite["cells"])


def test_a_fuzzy_quote_cites_the_best_matching_block(client, orgs, indexed, model_server):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    typo = VANS.replace("optimisation", "optimization")
    model_server.reply = quoting(typo, where=lambda t: "metro vans" in t)

    body = _ask(client, key, doc_id).json()

    (citation,) = body["citations"]
    assert (body["status"], citation["match"]) == ("verified", "fuzzy")
    assert [b["id"] for b in citation["blocks"]] == ["p1-b9"]


def test_a_quote_in_no_passage_is_unverified(client, orgs, indexed, model_server):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    model_server.reply = lambda body: _reply(citations=[(1, "Every depot runs on solar power."), (99, "Nor wind.")])

    body = _ask(client, key, doc_id).json()

    assert (body["status"], body["confidence"], body["answer"]) == ("unverified", "low", "Every one of them.")
    assert [(c["passage"], c["match"], c["blocks"]) for c in body["citations"]] == [(1, None, []), (99, None, [])]


def test_a_quote_cited_with_the_wrong_passage_number_moves_to_its_passage(client, orgs, indexed, model_server):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")

    def reply(body):
        passages = _passages(body)
        other = next(n for n, t in passages.items() if VANS not in t)
        return _reply(citations=[(other, VANS), (99, VANS)])

    model_server.reply = reply

    body = _ask(client, key, doc_id).json()

    vans = next(n for n, p in enumerate(body["passages"], 1) if VANS in p["content"])
    assert body["status"] == "verified"
    assert [(c["passage"], c["match"]) for c in body["citations"]] == [(vans, "exact"), (vans, "exact")]
    assert [[b["id"] for b in c["blocks"]] for c in body["citations"]] == [["p1-b9"], ["p1-b9"]]


def test_an_answer_with_no_citation_is_unverified(client, orgs, indexed, model_server):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    model_server.reply = lambda body: _reply(citations=[])

    body = _ask(client, key, doc_id).json()

    assert (body["status"], body["confidence"], body["citations"]) == ("unverified", "low", [])


def test_only_three_citations_count_and_a_long_quote_is_unverified(client, orgs, indexed, model_server):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")

    def reply(body):
        passages = _passages(body)
        long_one = next(n for n, t in passages.items() if len(t) > 450)
        vans = next(n for n, t in passages.items() if VANS in t)
        return _reply(citations=[(long_one, passages[long_one][:450]), (vans, VANS), (vans, VANS), (vans, VANS)])

    model_server.reply = reply

    body = _ask(client, key, doc_id).json()

    assert [c["match"] for c in body["citations"]] == [None, "exact", "exact"]
    assert body["status"] == "unverified"


def test_found_false_is_not_found_with_no_answer(client, orgs, indexed, model_server):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    model_server.reply = lambda body: _reply(found=False, citations=[(1, VANS)], answer="It does not say.")

    body = _ask(client, key, doc_id, "What colour are the vans?").json()

    assert (body["status"], body["answer"], body["citations"], body["confidence"]) == ("not_found", None, [], "low")
    assert body["passages"]  # what was read, for the reader to check


def test_a_low_confidence_block_makes_a_verified_answer_low_confidence(client, orgs, session, indexed, model_server):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    result = session.scalar(select(ParseResult).where(ParseResult.document_id == doc_id))
    stored = json.loads(storage.read_bytes(result.result_key))
    for block in stored["result"]["chunks"][0]["blocks"]:
        if block["id"] == "p1-b9":
            block["confidence"] = "low"
    storage.write_bytes(result.result_key, json.dumps(stored).encode())
    model_server.reply = quoting(VANS)

    body = _ask(client, key, doc_id).json()

    assert (body["status"], body["confidence"]) == ("verified", "low")


def test_a_best_score_under_the_threshold_abstains_without_the_model(
    client, orgs, indexed, model_server, monkeypatch
):
    key, _ = orgs
    doc_id = indexed(key, "handbook.pdf", size=600)
    monkeypatch.setattr(answer, "WHOLE_DOC_CHARS", 1000)
    monkeypatch.setattr(answer, "MIN_SCORE", 2.0)  # above any reranker score

    body = _ask(client, key, doc_id, "Who manages the Perth Central depot?").json()

    assert (body["status"], body["answer"], body["context"]) == ("not_found", None, "search")
    assert body["passages"] and _chats(model_server) == []


def test_the_request_is_constrained_json_from_passage_content(client, orgs, session, indexed, model_server):
    key, _ = orgs
    doc_id = indexed(key, "handbook.pdf")
    model_server.reply = lambda body: _reply(found=False)

    body = _ask(client, key, doc_id).json()

    (request,) = _chats(model_server)
    assert request["structured_outputs"] == {"json": answer.ANSWER_SCHEMA}
    assert list(answer.ANSWER_SCHEMA["properties"]) == ["found", "citations", "answer"]
    citations = answer.ANSWER_SCHEMA["properties"]["citations"]
    assert (citations["maxItems"], citations["items"]["properties"]["quote"]["maxLength"]) == (3, 400)
    assert not any(k.startswith("guided_") for k in request)
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert (request["temperature"], request["max_tokens"]) == (0, answer.MAX_TOKENS)
    prompt = request["messages"][0]["content"]
    assert isinstance(prompt, str) and prompt.endswith(f"Question: {QUESTION}")
    passages = _passages(request)
    assert [passages[n] for n in sorted(passages)] == [p["content"] for p in body["passages"]]
    embeds = session.scalars(select(ChunkRow.embed).where(ChunkRow.id.in_([p["chunk_id"] for p in body["passages"]])))
    assert any("Columns: " in e or PATH_SEP in e for e in embeds)  # what embed text adds is never in the prompt
    assert "Columns: " not in prompt and PATH_SEP not in prompt


def test_nothing_is_stored_and_the_log_holds_no_text(client, orgs, session, indexed, model_server, caplog):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    model_server.reply = quoting(VANS, answer="Four hundred and twelve vans, a unique answer.")
    question = "Which zebra-striped vans were optimised, a unique question?"

    def snapshot():
        counts = {t.name: session.execute(select(func.count()).select_from(t)).scalar()
                  for t in Base.metadata.sorted_tables}
        files = sorted(os.path.relpath(os.path.join(d, f), settings.storage_dir)
                       for d, _, fs in os.walk(settings.storage_dir) for f in fs)
        return counts, files

    before = snapshot()
    with caplog.at_level(logging.DEBUG):
        assert _ask(client, key, doc_id, question).json()["status"] == "verified"

    assert snapshot() == before
    assert question not in caplog.text and "unique answer" not in caplog.text and VANS not in caplog.text
    assert any(r.name == "lexer_studio.api" and doc_id in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("bad", ["cut_off", "not_json", "refused"])
def test_an_unusable_reply_is_502(client, orgs, indexed, model_server, monkeypatch, bad):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    if bad == "cut_off":
        model_server.reply = lambda body: "word " * (body["max_tokens"] + 1)
    elif bad == "not_json":
        model_server.reply = lambda body: "The answer is 412."
    else:
        def refuse(request):
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(400, json={"error": "prompt too long"})
            return model_server.handler(request)

        monkeypatch.setattr(models, "transport", httpx.MockTransport(refuse))

    r = _ask(client, key, doc_id)

    assert (r.status_code, r.json()["error"]["code"]) == (502, "answer_failed")


def test_the_vlm_down_or_not_configured_is_503(client, orgs, indexed, model_server, monkeypatch):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")

    model_server.down = True
    down = _ask(client, key, doc_id)
    model_server.down = False
    monkeypatch.setattr(settings, "vlm_url", "")
    missing = _ask(client, key, doc_id)

    for r in (down, missing):
        error = r.json()["error"]
        assert (r.status_code, error["code"]) == (503, "model_server_unavailable")
        assert error["message"].startswith("Answers are unavailable")


def test_search_still_works_with_the_vlm_down_or_not_configured(client, orgs, indexed, model_server, monkeypatch):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")

    def vlm_down(request):
        if request.url.host == "vlm.test":
            raise httpx.ConnectError("down", request=request)
        return model_server.handler(request)

    monkeypatch.setattr(models, "transport", httpx.MockTransport(vlm_down))
    down = (_ask(client, key, doc_id), test_search._search(client, key, doc_id, QUESTION))
    monkeypatch.setattr(settings, "vlm_url", "")
    missing = (_ask(client, key, doc_id), test_search._search(client, key, doc_id, QUESTION))

    for asked, searched in (down, missing):
        assert asked.status_code == 503
        assert searched.status_code == 200 and searched.json()["hits"]


def test_retrieval_off_and_not_indexed_are_409(client, orgs, session, model_server):
    key, _ = orgs
    off = upload(client, key, "digital.pdf").json()["document"]["id"]
    work_one()
    pending = upload(client, key, "digital.pdf", {"enabled": True}).json()["document"]["id"]
    parse_job = session.scalar(select(Job.id).where(Job.document_id == pending))

    assert _ask(client, key, off).json()["error"]["code"] == "retrieval_disabled"
    error = _ask(client, key, pending).json()["error"]
    assert (error["code"], error["job_id"]) == ("not_indexed", parse_job)


def test_managed_ask_starts_the_server_and_says_when_to_retry(client, orgs, session, indexed, monkeypatch):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    monkeypatch.setattr(settings, "models_managed", True)

    r = _ask(client, key, doc_id)

    assert (r.status_code, r.json()["error"]["code"]) == (503, "model_server_starting")
    session.execute(update(ModelServer).values(state="failed", error="No GPU is free in EU-SE-1."))
    session.commit()
    assert _ask(client, key, doc_id).json()["error"]["message"] == "Answers are unavailable: No GPU is free in EU-SE-1."


def test_orgs_never_ask_about_each_others_documents(client, orgs, indexed, model_server):
    key_a, key_b = orgs
    doc_a = indexed(key_a, "digital.pdf")
    model_server.reply = quoting(VANS)

    assert _ask(client, key_b, doc_a).status_code == 404
    assert _chats(model_server) == []


def test_question_bounds(client, orgs, indexed):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    for question in ("", "x" * 1001):
        assert _ask(client, key, doc_id, question).status_code == 422


CARGO = "Melbourne West opened in 2012. It runs the only cargo-bike fleet in the city."


@pytest.mark.parametrize(
    ("quote", "passage", "expected"),
    [
        ("“Fuel” — and power", '<td>"fuel" - AND   power</td>', "exact"),
        ("| DEP-GEE-01 | Geelong |", "| Code | Depot |\n| --- | --- |\n| DEP-GEE-01 | Geelong |", "exact"),
        ("**bold** words", "some bold words here", "exact"),
        ("route optimization", "rolled out route optimisation to vans", "fuzzy"),
        ("Melbourne West ... runs the only cargo-bike fleet", CARGO, "exact"),
        ("the only cargo-bike fleet … Melbourne West", CARGO, None),  # pieces out of order
        ("Melbourne ... fleet", CARGO, None),  # a piece of one word
        ("a quote about something else entirely", "rolled out route optimisation to vans", None),
        ("", "anything", None),
        ("a much longer quote than its passage", "short", None),
    ],
)
def test_quote_matching(quote, passage, expected):
    assert answer.match(quote, passage) == expected


def test_ask_holds_no_question_in_the_database(client, orgs, session, indexed, model_server):
    """No column anywhere holds the question text after an ask."""
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    model_server.reply = quoting(VANS)
    question = "Quokka-marker question for the database scan?"

    _ask(client, key, doc_id, question)

    for table in Base.metadata.sorted_tables:
        dump = session.execute(text(f'SELECT CAST(t AS text) FROM "{table.name}" t')).scalars().all()
        assert not any("Quokka-marker" in row for row in dump), table.name


def test_a_figure_entry_keeps_only_the_lines_a_chunk_before_it_lacks():
    def hit(kind, content):
        cite = Cite(id="p1-b1", type="Figure", page=1, bbox=BBox(left=0, top=0, width=1, height=1, page=1, original_page=1))
        return SearchHit(chunk_id=kind, kind=kind, score=1.0, content=content, pages=[1], blocks=[cite])

    chunk = hit("chunk", "Intro.\n\nSales rise.\n\nFigure 1. Sales.")
    figure = hit("figure", "Figure 1. Sales.\nSales rise.\nQ1: 4; Q2: 6")
    assert [h.content for h in answer.budget([chunk, figure])] == [chunk.content, "Q1: 4; Q2: 6"]
    assert answer.budget([chunk, hit("figure", "Figure 1. Sales.\nSales rise.")]) == [chunk]
    assert answer.budget([figure, chunk]) == [figure, chunk]


def test_a_quote_from_a_figure_the_vlm_described_is_low_confidence(client, orgs, session, indexed, model_server):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    result = session.scalar(select(ParseResult).where(ParseResult.document_id == doc_id))
    stored = json.loads(storage.read_bytes(result.result_key))
    for block in stored["result"]["chunks"][0]["blocks"]:
        if block["id"] == "p1-b9":
            block["vlm"] = {"scope": "figure", "model": "m", "revision": "r", "before": "caption"}
    storage.write_bytes(result.result_key, json.dumps(stored).encode())
    model_server.reply = quoting(VANS)

    body = _ask(client, key, doc_id).json()

    assert (body["status"], body["confidence"]) == ("verified", "low")
