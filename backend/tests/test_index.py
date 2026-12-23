import json
import logging
import threading
import zlib
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import func, select, text, update

from docintel import jobs
from docintel.gpu import models
from docintel.config import settings
from docintel.db import ChunkRow, ChunkSet, Document, Job, ParseResult, SessionLocal, engine, init_db, new_id
from docintel.retrieval import chunking, indexing
from docintel.schema import ParseResponse
from tests.conftest import add_document, auth, upload, work_one
from tests.fixtures.make_fixtures import OUT

ON = {"enabled": True}
SUMMARIES = {"enabled": True, "table_summaries": True}


def _jobs(session, doc_id):
    session.expire_all()
    return [(j.kind, j.status) for j in session.scalars(select(Job).where(Job.document_id == doc_id).order_by(Job.created_at))]


def _sets(session, doc_id):
    session.expire_all()
    return session.scalars(select(ChunkSet).where(ChunkSet.document_id == doc_id)).all()


def _ready_now(session):
    """Skip the retry delay."""
    session.execute(update(Job).where(Job.status == "queued").values(locked_until=func.now() - timedelta(seconds=1)))
    session.commit()


def test_without_a_model_server_nothing_is_indexed(client, orgs, session):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", ON).json()["document"]["id"]
    work_one()
    assert _jobs(session, doc_id) == [("parse", "succeeded")]


def test_retrieval_off_indexes_nothing(client, orgs, session, model_server):
    key, _ = orgs
    off = upload(client, key, "digital.pdf").json()["document"]  # off unless turned on
    assert off["retrieval"]["enabled"] is False
    work_one()
    assert _jobs(session, off["id"]) == [("parse", "succeeded")]
    assert indexing.reindex(session) == []

    # An index job queued while retrieval was on, run after it was turned off, does nothing.
    doc = session.get(Document, off["id"])
    jobs.enqueue(session, doc.org_id, doc.id, kind="index")
    session.commit()
    job = work_one()
    assert session.get(Job, job.id).stats == {"skipped": True} and _sets(session, doc.id) == []


def test_a_stale_attempt_queues_no_indexing(session, org, model_server):
    doc = add_document(session, org[0])
    doc.retrieval = ON
    job = jobs.enqueue(session, org[0], doc.id)
    session.commit()
    stale = jobs.claim(session, settings.lease_s, settings.max_attempts)
    session.execute(update(Job).values(locked_until=func.now() - timedelta(seconds=1)))
    session.commit()
    jobs.claim(session, settings.lease_s, settings.max_attempts)

    result = ParseResult(id=new_id("pr"), org_id=org[0], document_id=doc.id, job_id=job.id, attempt=1,
                         status="succeeded", storage_prefix="x")
    assert jobs.publish(session, stale, result, page_count=1, stats={}) is False
    assert _jobs(session, doc.id) == [("parse", "running")]


def test_index_job_builds_the_set_for_the_documents_settings(client, orgs, session, model_server):
    key, _ = orgs
    doc_id = upload(client, key, "handbook.pdf", {"enabled": True, "chunking": {"mode": "variable", "size": 600}}).json()["document"]["id"]
    work_one()
    index_job = work_one()

    assert _jobs(session, doc_id) == [("parse", "succeeded"), ("index", "succeeded")]
    parsed = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
    (chunk_set,) = _sets(session, doc_id)
    assert (chunk_set.parse_result_id, chunk_set.mode, chunk_set.chunk_size) == (parsed["parse_result_id"], "variable", 600)
    assert chunk_set.embedding_model == f"{settings.embedding_model}@{settings.embedding_revision}"
    rows = session.scalars(select(ChunkRow).where(ChunkRow.chunk_set_id == chunk_set.id).order_by(ChunkRow.ordinal)).all()
    expected = chunking.entries(ParseResponse.model_validate(parsed), 600)
    assert [(r.ordinal, r.kind, r.content, r.block_ids) for r in rows] == [
        (e.ordinal, e.kind, e.content, e.block_ids) for e in expected
    ]
    assert {r.kind for r in rows} == {"chunk", "table_row"}
    assert all(r.org_id == chunk_set.org_id and len(r.embedding) == 1024 for r in rows)
    blocks = {b["id"] for b in parsed["result"]["chunks"][0]["blocks"]}
    assert all(c["id"] in blocks for r in rows for c in r.cites)
    stats = session.get(Job, index_job.id).stats
    assert stats["chunk_set_id"] == chunk_set.id and stats["chunks"] + stats["table_rows"] == len(rows)
    assert stats["tokens"] > 0 and stats["embedding_model"] == chunk_set.embedding_model
    # Studio and the re-parse conflict check still see the parse job.
    doc = client.get(f"/v1/documents/{doc_id}", headers=auth(key)).json()
    assert (doc["job"]["kind"], doc["job"]["id"]) == ("parse", parsed["job_id"])


def test_a_duplicate_index_job_is_a_no_op(client, orgs, session, model_server):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", ON).json()["document"]["id"]
    work_one()
    work_one()
    requests = len(model_server.requests)
    doc = session.get(Document, doc_id)
    jobs.enqueue(session, doc.org_id, doc_id, kind="index")
    session.commit()

    job = work_one()

    assert session.get(Job, job.id).stats == {"skipped": True}
    assert len(_sets(session, doc_id)) == 1 and len(model_server.requests) == requests


def test_model_server_down_retries_then_fails_and_parsing_is_unaffected(client, orgs, session, model_server):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", ON).json()["document"]["id"]
    work_one()
    model_server.down = True

    job = work_one()
    row = session.get(Job, job.id)
    assert (row.status, row.error_code) == ("queued", "model_server_unavailable")
    wait = session.scalar(select(Job.locked_until - func.now()).where(Job.id == job.id))
    assert timedelta(seconds=25) < wait <= timedelta(seconds=30)
    with SessionLocal() as s:
        assert jobs.claim(s, settings.lease_s, settings.max_attempts) is None  # waiting to retry
    _ready_now(session)
    work_one()
    wait = session.scalar(select(Job.locked_until - func.now()).where(Job.id == job.id))
    assert timedelta(seconds=115) < wait <= timedelta(seconds=120)
    _ready_now(session)
    work_one()

    session.expire_all()
    row = session.get(Job, job.id)
    assert (row.status, row.attempts, row.error_code) == ("failed", 3, "model_server_unavailable")
    assert _sets(session, doc_id) == []
    doc = client.get(f"/v1/documents/{doc_id}", headers=auth(key)).json()
    assert doc["job"]["status"] == "succeeded"
    assert client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).status_code == 200


def test_the_server_coming_back_lets_a_retry_succeed(client, orgs, session, model_server):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", ON).json()["document"]["id"]
    work_one()
    model_server.down = True
    job = work_one()
    model_server.down = False
    _ready_now(session)
    work_one()

    session.expire_all()
    row = session.get(Job, job.id)
    assert (row.status, row.attempts, row.error_code) == ("succeeded", 2, None)
    assert len(_sets(session, doc_id)) == 1


def test_a_canceled_index_job_writes_nothing(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", ON).json()["document"]["id"]
    work_one()
    embed = models.embed

    def cancel_then_embed(texts, **kwargs):
        with SessionLocal() as s:  # as a deletion does, while the vectors are on their way
            s.execute(update(Job).where(Job.kind == "index").values(status="canceled", locked_until=None))
            s.commit()
        return embed(texts, **kwargs)

    monkeypatch.setattr(models, "embed", cancel_then_embed)
    work_one()

    assert _jobs(session, doc_id) == [("parse", "succeeded"), ("index", "canceled")]
    assert _sets(session, doc_id) == [] and session.scalar(select(func.count()).select_from(ChunkRow)) == 0


def test_an_unexpected_error_fails_the_job_not_the_worker(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", ON).json()["document"]["id"]
    work_one()

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(indexing, "entries", broken)
    job = work_one()

    row = session.get(Job, job.id)
    assert (row.status, row.error_code) == ("failed", "internal")
    assert _sets(session, doc_id) == []


def test_reindex_queues_only_what_is_missing(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    first, second = (upload(client, key, "digital.pdf", ON).json()["document"]["id"] for _ in range(2))
    data = {"file": ("d.pdf", (OUT / "digital.pdf").read_bytes())}
    client.post("/v1/documents?parse=false", headers=auth(key), files=data)  # no result: never indexed
    for _ in range(4):
        work_one()  # two parses, two index jobs
    assert indexing.reindex(session) == []

    session.get(Document, first).retrieval = {"enabled": True, "chunking": {"mode": "variable", "size": 500}}
    session.commit()
    assert indexing.reindex(session) == [first]
    assert indexing.reindex(session) == []  # its job is queued
    work_one()
    assert sorted(s.chunk_size for s in _sets(session, first)) == [500, 1000]
    assert indexing.reindex(session) == []

    monkeypatch.setattr(settings, "embedding_revision", "abc123")  # a new model revision: every set is stale
    assert indexing.reindex(session, document_id=second) == [second]
    assert indexing.reindex(session) == [first]


def test_a_set_from_an_older_chunker_counts_as_missing(client, orgs, session, model_server):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", ON).json()["document"]["id"]
    work_one()
    work_one()
    assert indexing.reindex(session) == []

    session.execute(update(ChunkSet).where(ChunkSet.document_id == doc_id).values(chunker=chunking.VERSION - 1))
    session.commit()
    assert indexing.reindex(session) == [doc_id]
    work_one()
    assert sorted(s.chunker for s in _sets(session, doc_id)) == [chunking.VERSION - 1, chunking.VERSION]
    assert indexing.reindex(session) == []


CONTEXT = {"enabled": True, "file_context": True}


def test_file_context_puts_the_guide_and_path_in_the_embed_text_and_the_set(client, orgs, session, model_server):
    model_server.reply = lambda body: "Operations handbook of Northwind."
    key, _ = orgs
    doc_id = upload(client, key, "handbook.pdf", ON).json()["document"]["id"]
    session.execute(update(Document).where(Document.id == doc_id).values(retrieval=CONTEXT))  # only notebooks set it
    session.commit()
    work_one()
    work_one()

    (chunk_set,) = _sets(session, doc_id)
    doc = session.get(Document, doc_id)
    assert chunk_set.guide == "Operations handbook of Northwind."
    assert chunk_set.file_context == f"{chunk_set.guide} — handbook (pdf), handbook.pdf"  # a loose document has no notebook path: its name
    rows = session.scalars(select(ChunkRow).where(ChunkRow.chunk_set_id == chunk_set.id)).all()
    assert rows and all(r.embed.startswith(chunk_set.file_context) for r in rows)
    assert not any(chunk_set.file_context in r.content for r in rows)
    assert not any("pdf" in r.content.lower() for r in rows)  # "pdf" is in the path only
    keyword = session.scalar(select(func.count()).select_from(ChunkRow).where(
        ChunkRow.chunk_set_id == chunk_set.id, ChunkRow.tsv.op("@@")(func.websearch_to_tsquery("english", "pdf"))
    ))
    assert keyword == len(rows)  # the path is in every entry's keyword index


def test_a_set_made_without_file_context_does_not_match_a_document_that_wants_it_and_the_reverse(
    client, orgs, session, model_server
):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", ON).json()["document"]["id"]
    work_one()
    work_one()
    result = session.get(Document, doc_id).latest_parse_result_id
    plain, with_context = (indexing.RetrievalConfig.model_validate(r) for r in (ON, CONTEXT))
    assert indexing.find_set(session, result, plain) is not None
    assert indexing.find_set(session, result, with_context) is None

    session.execute(update(Document).where(Document.id == doc_id).values(retrieval=CONTEXT))
    session.commit()
    assert indexing.reindex(session) == [doc_id]  # the plain set does not count
    work_one()

    first, second = sorted(_sets(session, doc_id), key=lambda s: s.file_context is not None)
    assert (first.file_context, second.file_context is not None) == (None, True)  # both stored: another identity
    assert indexing.find_set(session, result, plain).id == first.id
    assert indexing.find_set(session, result, with_context).id == second.id
    assert indexing.reindex(session) == []
    session.execute(update(Document).where(Document.id == doc_id).values(retrieval=ON))
    session.commit()
    assert indexing.reindex(session) == []  # and back: the plain set is still there


def test_identity_of_a_stored_set_reads_like_the_identity_of_its_settings(session):
    retrieval = indexing.RetrievalConfig(enabled=True, file_context=True)
    columns = (
        "mode", "chunk_size", "embedding_model", "chunker", "summary_model", "page_model",
    )
    chunk_set = ChunkSet(
        **dict(zip(columns, indexing.set_identity(retrieval), strict=False)), file_context="A — b.pdf",
    )
    assert indexing.identity_of(chunk_set) == indexing.set_identity(retrieval)
    assert len(indexing.IDENTITY_COLUMNS) == len(indexing.set_identity(retrieval))
    chunk_set.file_context = chunk_set.page_model = None
    assert indexing.identity_of(chunk_set) == indexing.set_identity(indexing.RetrievalConfig(enabled=True))


def test_a_notebook_files_pages_are_summarized_into_entries_of_their_own(client, orgs, session, model_server, monkeypatch):
    monkeypatch.setattr(settings, "vlm_revision", "r1")
    key, _ = orgs
    doc_id = upload(client, key, "handbook.pdf", ON).json()["document"]["id"]
    session.execute(update(Document).where(Document.id == doc_id).values(retrieval=CONTEXT))  # only notebooks set it
    session.commit()
    work_one()
    model_server.reply = _summary
    job = work_one()

    (chunk_set,) = _sets(session, doc_id)
    rows = session.scalars(select(ChunkRow).where(ChunkRow.chunk_set_id == chunk_set.id).order_by(ChunkRow.ordinal)).all()
    pages = [r for r in rows if r.kind == "page"]
    response = ParseResponse.model_validate(client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json())
    assert rows[-len(pages):] == pages and [r.ordinal for r in rows] == list(range(len(rows)))  # after the other entries
    assert [r.pages for r in pages] == [[n] for n in range(1, response.usage.num_pages + 1)]
    assert all(r.content.startswith("SUMMARY") and r.embed == f"{chunk_set.file_context}\n{r.content}" for r in pages)
    assert all((r.block_ids, r.cites, len(r.embedding)) == ([], [], 1024) for r in pages)
    assert chunk_set.page_model == f"{settings.vlm_model}@r1+guide"
    stats = session.get(Job, job.id).stats
    assert (stats["page_model"], stats["page_summaries"]) == (chunk_set.page_model, len(pages))
    assert indexing.reindex(session) == []

    # A set made before guides, or before page summaries, counts as missing, and only for a notebook's file.
    result, wanted = session.get(Document, doc_id).latest_parse_result_id, indexing.RetrievalConfig.model_validate(CONTEXT)
    for older in (f"{settings.vlm_model}@r1", None):
        session.execute(update(ChunkSet).values(page_model=older))
        session.commit()
        assert indexing.find_set(session, result, wanted) is None
    assert indexing.reindex(session) == [doc_id]
    assert indexing.page_model(indexing.RetrievalConfig(enabled=True)) is None
    monkeypatch.setattr(settings, "vlm_url", None)
    assert indexing.page_model(indexing.RetrievalConfig.model_validate(CONTEXT)) is None


def _page(number, *blocks):
    return [{"type": t, "content": c, "bbox": {"left": 0, "top": 0, "width": 1, "height": 1, "page": number, "original_page": number}}
            for t, c in blocks]


def test_a_pages_summary_is_made_from_its_text_and_the_heading_it_starts_under(monkeypatch):
    prompts = []
    monkeypatch.setattr(models, "chat", lambda image, prompt, **options: prompts.append(prompt) or models.Reply(" A\nsummary. ", None, "stop", 1, 1))
    long = "The pump is serviced every year. " * 10
    blocks = [
        *_page(1, ("Header", "Company name"), ("Section Header", "4 Service"), ("Text", long)),
        *_page(2, ("Text", long), ("Section Header", "5 Costs"), ("Footer", "Page two")),
        *_page(3, ("Text", "Left blank\non purpose.")), *_page(4, ("Footer", "Page four")), *_page(5, ("Text", "x" * 20_000)),
    ]
    response = ParseResponse.model_construct(result=SimpleNamespace(chunks=[SimpleNamespace(blocks=[
        SimpleNamespace(type=b["type"], content=b["content"], bbox=SimpleNamespace(**b["bbox"])) for b in blocks
    ])]))

    assert indexing.summarize_pages(response, "Pumps") == {1: "A summary.", 2: "A summary.", 3: "Left blank on purpose.", 5: "A summary."}

    first, second, last = sorted(prompts, key=lambda p: (len(p), "under the heading" in p))
    assert 'one page of "Pumps". Summarize' in first and first.endswith(f"4 Service\n\n{long}")
    assert 'one page of "Pumps", under the heading "4 Service". Summarize' in second
    assert not any("Company name" in p or "Page two" in p for p in prompts)
    assert len(last) < indexing.PAGE_CHARS + 500 and 'under the heading "5 Costs"' in last
    stopped = threading.Event()
    stopped.set()
    assert indexing.summarize_pages(response, "Pumps", stopped) is None


def _blocks(*contents):
    return ParseResponse.model_construct(result=SimpleNamespace(chunks=[SimpleNamespace(blocks=[
        SimpleNamespace(type="Text", content=c, bbox=SimpleNamespace(page=1)) for c in contents
    ])]))


def test_a_files_guide_is_one_line_made_from_its_beginning(monkeypatch):
    prompts, reply = [], [" Annual report of Northwind,\nyear 2026. "]
    monkeypatch.setattr(models, "chat", lambda image, prompt, **options: prompts.append(prompt) or models.Reply(reply[0], None, "stop", 1, 1))
    response = _blocks("ANNUAL REPORT", "Northwind Ltd", "Dear reader", "Northwind  Ltd", "z" * 20_000, "The end")

    assert indexing.write_guide(response) == "Annual report of Northwind, year 2026."
    assert "ANNUAL REPORT\nNorthwind Ltd\nDear reader\nzzz" in prompts[0]  # a running header once
    assert "The end" not in prompts[0] and len(prompts[0]) < indexing.GUIDE_READ + 700

    reply[0] = "word " * 100
    guide = indexing.write_guide(response)
    assert len(guide) <= indexing.GUIDE_CHARS and set(guide.split()) == {"word"}
    assert indexing.write_guide(_blocks("", " ")) == "" and len(prompts) == 2  # nothing to read: no call


def test_a_file_without_a_guide_is_named_by_its_title(monkeypatch):
    def refuse(image, prompt, **options):
        raise httpx.HTTPStatusError("no", request=httpx.Request("POST", "http://vlm.test"), response=httpx.Response(400))

    monkeypatch.setattr(models, "chat", refuse)
    response = _blocks("Some text")
    assert indexing.write_guide(response) == ""
    assert indexing.file_prefix(response, "a.pdf", "x/a.pdf", "") == "a — x / a (pdf), a.pdf"
    assert indexing.file_prefix(response, "a.pdf", "x/a.pdf", "Letter from Bo") == "Letter from Bo — x / a (pdf), a.pdf"


def test_a_page_too_long_for_the_model_goes_without_a_summary_and_other_errors_still_fail(monkeypatch):
    status = [400]

    def refuse(image, prompt, **options):
        if "x" * 300 in prompt:
            raise httpx.HTTPStatusError("no", request=httpx.Request("POST", "http://vlm.test"), response=httpx.Response(status[0]))
        return models.Reply("Fine.", None, "stop", 1, 1)

    monkeypatch.setattr(models, "chat", refuse)
    response = ParseResponse.model_construct(result=SimpleNamespace(chunks=[SimpleNamespace(blocks=[
        SimpleNamespace(type="Text", content=c * 300, bbox=SimpleNamespace(page=n)) for n, c in ((1, "x"), (2, "y"))
    ])]))
    assert indexing.summarize_pages(response, "T") == {2: "Fine."}
    status[0] = 401
    with pytest.raises(httpx.HTTPStatusError):
        indexing.summarize_pages(response, "T")


def _summary(body: dict) -> str:
    """The fake VLM's table summary: a marker and a checksum of the prompt."""
    return f"SUMMARY{zlib.crc32(body['messages'][0]['content'].encode())} of this table."


def test_table_summaries_go_into_the_embed_text_of_a_set_recording_their_model(client, orgs, session, model_server,
                                                                                caplog):
    key, _ = orgs
    doc_id = upload(client, key, "handbook.pdf", SUMMARIES).json()["document"]["id"]
    work_one()
    model_server.reply = _summary
    model_server.requests.clear()  # the parse's own VLM requests, for its figures
    with caplog.at_level(logging.DEBUG):
        index_job = work_one()

    (chunk_set,) = _sets(session, doc_id)
    assert chunk_set.summary_model == f"{settings.vlm_model}@{settings.vlm_revision}"
    parsed = ParseResponse.model_validate(client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json())
    prompts = {k: indexing.SUMMARY_PROMPT.format(table=t) for k, t in chunking.table_texts(parsed).items()}
    chats = [json.loads(r.content) for r in model_server.requests if r.url.path == "/v1/chat/completions"]
    assert prompts and sorted(c["messages"][0]["content"] for c in chats) == sorted(prompts.values())  # text only
    summaries = {k: _summary({"messages": [{"content": p}]}) for k, p in prompts.items()}
    rows = session.scalars(select(ChunkRow).where(ChunkRow.chunk_set_id == chunk_set.id).order_by(ChunkRow.ordinal)).all()
    assert [(r.kind, r.content, r.embed) for r in rows] == [
        (e.kind, e.content, e.embed) for e in chunking.entries(parsed, 1000, summaries)
    ]
    assert any("SUMMARY" in r.embed for r in rows)
    assert not any("SUMMARY" in r.content or (r.kind == "table_row" and "SUMMARY" in r.embed) for r in rows)
    stats = session.get(Job, index_job.id).stats
    assert stats["table_summaries"] == len(prompts) and stats["summary_model"] == chunk_set.summary_model
    assert "SUMMARY" not in caplog.text
    search = client.post(f"/v1/documents/{doc_id}/search", headers=auth(key), json={"query": "annual leave"})
    assert search.json()["chunk_set_id"] == chunk_set.id


def test_a_set_without_summaries_counts_as_missing_once_they_are_on(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    doc_id = upload(client, key, "handbook.pdf", ON).json()["document"]["id"]
    work_one()
    work_one()
    assert [s.summary_model for s in _sets(session, doc_id)] == [None]

    session.get(Document, doc_id).retrieval = SUMMARIES
    session.commit()
    monkeypatch.setattr(settings, "vlm_url", "")  # no VLM to make them: the set without them stands
    assert indexing.reindex(session) == []
    monkeypatch.setattr(settings, "vlm_url", "http://vlm.test")
    assert indexing.reindex(session) == [doc_id]
    work_one()
    model = f"{settings.vlm_model}@{settings.vlm_revision}"
    assert sorted(s.summary_model or "" for s in _sets(session, doc_id)) == ["", model]
    assert indexing.reindex(session) == []


def test_a_vlm_outage_retries_then_fails_and_parsing_is_unaffected(client, orgs, session, model_server):
    key, _ = orgs
    doc_id = upload(client, key, "handbook.pdf", SUMMARIES).json()["document"]["id"]
    work_one()

    def down(body):
        raise httpx.ConnectError("down")

    model_server.reply = down
    job = work_one()
    row = session.get(Job, job.id)
    assert (row.status, row.error_code) == ("queued", "model_server_unavailable")
    for _ in range(2):
        _ready_now(session)
        work_one()

    session.expire_all()
    row = session.get(Job, job.id)
    assert (row.status, row.attempts, row.error_code) == ("failed", 3, "model_server_unavailable")
    assert _sets(session, doc_id) == []
    assert not any(r.url.path == "/v1/embeddings" for r in model_server.requests)
    assert client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).status_code == 200


def test_init_db_moves_chunk_sets_from_the_old_constraint_to_the_identity_index(session):
    assert engine.url.database.endswith("_test"), engine.url.database
    with engine.begin() as conn:  # chunk_sets as an older version created it
        conn.execute(text("DROP INDEX uq_chunk_sets_identity_pages"))
        conn.execute(text("ALTER TABLE chunk_sets DROP COLUMN chunker, DROP COLUMN summary_model, "
                          "DROP COLUMN file_context, DROP COLUMN page_model, DROP COLUMN guide"))
        conn.execute(text("ALTER TABLE chunk_sets ADD CONSTRAINT uq_chunk_sets_setting "
                          "UNIQUE (parse_result_id, mode, chunk_size, embedding_model)"))

    init_db()

    with engine.connect() as conn:
        constraints = set(conn.scalars(text("SELECT conname FROM pg_constraint WHERE conrelid = 'chunk_sets'::regclass")))
        indexes = dict(conn.execute(text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunk_sets'")).all())
    assert "uq_chunk_sets_setting" not in constraints and "uq_chunk_sets_setting" not in indexes
    assert "uq_chunk_sets_identity" not in indexes
    assert indexes["uq_chunk_sets_identity_pages"].endswith(
        "(parse_result_id, mode, chunk_size, embedding_model, chunker, summary_model, page_model, md5(file_context)) "
        "NULLS NOT DISTINCT"
    )


def test_init_db_replaces_the_identity_indexes_of_older_versions(session):
    assert engine.url.database.endswith("_test"), engine.url.database
    with engine.begin() as conn:  # chunk_sets as it was before page summaries, and before file context
        conn.execute(text("DROP INDEX uq_chunk_sets_identity_pages"))
        conn.execute(text("ALTER TABLE chunk_sets DROP COLUMN page_model, DROP COLUMN guide"))
        conn.execute(text("CREATE UNIQUE INDEX uq_chunk_sets_identity_fc ON chunk_sets "
                          "(parse_result_id, mode, chunk_size, embedding_model, chunker, summary_model, md5(file_context)) "
                          "NULLS NOT DISTINCT"))
        conn.execute(text("CREATE UNIQUE INDEX uq_chunk_sets_identity ON chunk_sets "
                          "(parse_result_id, mode, chunk_size, embedding_model, chunker, summary_model) "
                          "NULLS NOT DISTINCT"))

    init_db()
    init_db()  # again: nothing to change

    with engine.connect() as conn:
        indexes = set(conn.scalars(text("SELECT indexname FROM pg_indexes WHERE tablename = 'chunk_sets'")))
        columns = set(conn.scalars(text("SELECT column_name FROM information_schema.columns "
                                        "WHERE table_name = 'chunk_sets'")))
    assert not indexes & {"uq_chunk_sets_identity", "uq_chunk_sets_identity_fc"} and "uq_chunk_sets_identity_pages" in indexes
    assert {"file_context", "page_model", "guide"} <= columns
