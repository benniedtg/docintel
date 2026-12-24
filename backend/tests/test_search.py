import pytest
from sqlalchemy import func, select, text, update

from lexer_studio import jobs
from lexer_studio.gpu import model_server as managed
from lexer_studio.config import settings
from lexer_studio.db import ChunkRow, ChunkSet, Document, Job, ModelServer, ParseResult, new_id
from lexer_studio.retrieval import search
from lexer_studio.storage import attempt_key, storage
from tests.conftest import add_document, auth, bag_vector, upload, work_one

PERTH = "Who manages the Perth Central depot?"


@pytest.fixture
def indexed(client, session, model_server, parsed):
    """A document of the key's org with a published final result of a parsed fixture, then indexed: its id."""

    def make(key, name="handbook.pdf", size=1000):
        org_id = client.get("/v1/me", headers=auth(key)).json()["org_id"]
        response, _ = parsed(name)
        doc = add_document(session, org_id, name)
        doc.retrieval = {"enabled": True, "chunking": {"mode": "variable", "size": size}}
        job = Job(id=new_id("job"), org_id=org_id, document_id=doc.id, kind="parse", status="succeeded", attempts=1)
        result = ParseResult(id=new_id("pr"), org_id=org_id, document_id=doc.id, job_id=job.id, attempt=1,
                             status="succeeded", phase="final", storage_prefix=attempt_key(org_id, doc.id, job.id, 1))
        storage.write_bytes(result.result_key, response.model_dump_json().encode())
        session.add(job)
        session.flush()
        session.add(result)
        session.flush()
        doc.latest_parse_result_id = result.id
        jobs.enqueue(session, org_id, doc.id, kind="index")
        session.commit()
        work_one()
        return doc.id

    return make


def _search(client, key, doc_id, query=PERTH, **body):
    return client.post(f"/v1/documents/{doc_id}/search", headers=auth(key), json={"query": query, **body})


def _blocks(client, key, doc_id):
    parsed = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
    return {b["id"]: b for b in parsed["result"]["chunks"][0]["blocks"]}


def test_hits_cite_blocks_of_the_parse_result(client, orgs, session, indexed):
    key, _ = orgs
    doc_id = indexed(key)

    r = _search(client, key, doc_id)

    assert r.status_code == 200
    body = r.json()
    chunk_set = session.scalar(select(ChunkSet).where(ChunkSet.document_id == doc_id))
    assert (body["chunk_set_id"], body["parse_result_id"]) == (chunk_set.id, chunk_set.parse_result_id)
    hits = body["hits"]
    assert len(hits) == 10
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    assert any("Alice Moreno" in h["content"] for h in hits)  # the order is the fake reranker's
    blocks = _blocks(client, key, doc_id)
    for hit in hits:
        assert hit["chunk_id"].startswith("ch_") and hit["kind"] in ("chunk", "table_row")
        assert hit["blocks"] and {c["page"] for c in hit["blocks"]} <= set(hit["pages"])
        for cite in hit["blocks"]:
            block = blocks[cite["id"]]
            assert (cite["type"], cite["page"], cite["bbox"]) == (block["type"], block["bbox"]["page"], block["bbox"])


def test_a_table_row_hit_cites_that_rows_cells(client, orgs, indexed):
    key, _ = orgs
    doc_id = indexed(key)

    hits = _search(client, key, doc_id, "depot code DEP-GEE-01 Geelong").json()["hits"]

    row_hit = next(h for h in hits if h["kind"] == "table_row" and "DEP-GEE-01" in h["content"])
    (cite,) = row_hit["blocks"]
    block = _blocks(client, key, doc_id)[cite["id"]]
    assert block["type"] == "Table" and cite["cells"]
    (row,) = {c["row"] for c in cite["cells"]}
    cells = {(c["row"], c["col"]): c for c in block["cells"]}
    for ref in cite["cells"]:
        cell = cells[(ref["row"], ref["col"])]
        assert ref["bbox"] == cell["bbox"] and cell["text"] in row_hit["content"]
    assert any(cells[(row, c["col"])]["text"] == "DEP-GEE-01" for c in cite["cells"])


def test_limit_and_query_bounds(client, orgs, indexed):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")

    assert len(_search(client, key, doc_id, limit=1).json()["hits"]) == 1
    assert len(_search(client, key, doc_id, limit=50).json()["hits"]) <= 50
    for body in ({"limit": 0}, {"limit": 51}, {"query": ""}, {"query": "x" * 1001}):
        assert _search(client, key, doc_id, **body).status_code == 422, body


def test_search_uses_the_set_for_the_documents_settings(client, orgs, session, indexed):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf", size=600)
    assert _search(client, key, doc_id).status_code == 200

    session.get(Document, doc_id).retrieval = {"enabled": True, "chunking": {"mode": "variable", "size": 1200}}
    session.commit()
    r = _search(client, key, doc_id)

    assert (r.status_code, r.json()["error"]["code"]) == (409, "not_indexed")


def test_not_indexed_names_the_job_to_wait_for(client, orgs, session, model_server):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", {"enabled": True}).json()["document"]["id"]
    parse_job = session.scalar(select(Job.id).where(Job.document_id == doc_id))

    before = _search(client, key, doc_id).json()["error"]
    work_one()  # parsed; indexing queued
    index_job = session.scalar(select(Job.id).where(Job.document_id == doc_id, Job.kind == "index"))
    queued = _search(client, key, doc_id).json()["error"]
    work_one()

    assert (before["code"], before["job_id"]) == ("not_indexed", parse_job)
    assert (queued["code"], queued["job_id"]) == ("not_indexed", index_job)
    assert _search(client, key, doc_id).status_code == 200


def test_not_indexed_with_no_pending_job_names_none(client, orgs, model_server, monkeypatch):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", {"enabled": True}).json()["document"]["id"]
    url = settings.embedding_url
    monkeypatch.setattr(settings, "embedding_url", "")
    work_one()  # parsed while the model server was off: no index job, the parse job is done
    monkeypatch.setattr(settings, "embedding_url", url)

    error = _search(client, key, doc_id).json()["error"]

    assert (error["code"], error["job_id"]) == ("not_indexed", None)
    assert "Re-parse" in error["message"]


def test_retrieval_off_is_409_even_without_a_model_server(client, orgs, session, monkeypatch):
    key, _ = orgs
    monkeypatch.setattr(settings, "embedding_url", "")
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    work_one()

    r = _search(client, key, doc_id)

    assert (r.status_code, r.json()["error"]["code"]) == (409, "retrieval_disabled")


def test_model_server_down_or_missing_is_503(client, orgs, indexed, model_server, monkeypatch):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")

    model_server.down = True
    down = _search(client, key, doc_id)
    model_server.down = False
    monkeypatch.setattr(settings, "reranker_url", "")
    missing = _search(client, key, doc_id)

    for r in (down, missing):
        assert (r.status_code, r.json()["error"]["code"]) == (503, "model_server_unavailable")


def test_managed_search_starts_the_server_and_says_when_to_retry(client, orgs, session, indexed, monkeypatch):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    monkeypatch.setattr(settings, "models_managed", True)  # managed from now on; its server is down

    starting = _search(client, key, doc_id)
    error = starting.json()["error"]
    assert (starting.status_code, error["code"]) == (503, "model_server_starting")
    assert error["eta_s"] > 0
    demanded = managed.get(session).demand_at
    assert demanded is not None  # the supervisor starts the pod on this

    session.execute(update(ModelServer).values(state="failed", error="No GPU is free in EU-SE-1."))
    session.commit()
    failed = _search(client, key, doc_id).json()["error"]
    assert failed["code"] == "model_server_unavailable" and "No GPU is free" in failed["message"]

    session.execute(update(ModelServer).values(state="ready", error=None))
    session.commit()
    assert _search(client, key, doc_id).status_code == 200
    assert managed.get(session).demand_at > demanded  # each search keeps the pod another idle period


def test_managed_search_of_an_unindexable_document_starts_nothing(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", {"enabled": True}).json()["document"]["id"]
    url = settings.embedding_url
    monkeypatch.setattr(settings, "embedding_url", "")
    work_one()  # parsed with no index job: nothing pending, so a server would not help
    monkeypatch.setattr(settings, "embedding_url", url)
    monkeypatch.setattr(settings, "models_managed", True)

    assert _search(client, key, doc_id).json()["error"]["code"] == "not_indexed"
    assert managed.get(session).demand_at is None


def test_orgs_never_see_each_others_documents_or_chunks(client, orgs, session, indexed):
    key_a, key_b = orgs
    doc_a, doc_b = indexed(key_a, "digital.pdf"), indexed(key_b, "digital.pdf")
    result_a = session.scalar(select(ChunkSet.parse_result_id).where(ChunkSet.document_id == doc_a))

    assert _search(client, key_b, doc_a).status_code == 404
    assert client.get(f"/v1/parse_results/{result_a}/chunks", headers=auth(key_b)).status_code == 404
    set_b = session.scalar(select(ChunkSet.id).where(ChunkSet.document_id == doc_b))
    hits = _search(client, key_b, doc_b, limit=50).json()["hits"]
    from lexer_studio.db import ChunkRow

    ids = {h["chunk_id"] for h in hits}
    assert ids and session.scalars(select(ChunkRow.chunk_set_id).where(ChunkRow.id.in_(ids))).all() == [set_b] * len(ids)


def test_chunks_route_uses_the_documents_size_or_the_one_asked(client, orgs, session, indexed):
    key, _ = orgs
    doc_id = indexed(key, "handbook.pdf", size=600)
    result_id = session.scalar(select(ChunkSet.parse_result_id).where(ChunkSet.document_id == doc_id))
    url = f"/v1/parse_results/{result_id}/chunks"

    default = client.get(url, headers=auth(key)).json()
    larger = client.get(f"{url}?size=2000", headers=auth(key)).json()

    assert (default["parse_result_id"], default["mode"], default["size"], larger["size"]) == (result_id, "variable", 600, 2000)
    assert all(c["kind"] == "chunk" for c in default["chunks"])
    assert [c["ordinal"] for c in default["chunks"]] == list(range(len(default["chunks"])))
    assert len(larger["chunks"]) < len(default["chunks"])
    for size in (199, 8001):
        assert client.get(f"{url}?size={size}", headers=auth(key)).status_code == 422


@pytest.mark.parametrize("mode", ["keyword", "vector", "fused", "full"])
def test_every_mode_finds_the_exact_code(client, orgs, session, indexed, mode):
    key, _ = orgs
    doc_id = indexed(key)
    chunk_set = session.scalar(select(ChunkSet).where(ChunkSet.document_id == doc_id))

    hits = search.run(session, chunk_set, "INC-04", mode=mode, limit=5)

    assert hits and any("Dog bite" in h.content for h in hits[:3])


def test_keyword_mode_needs_no_model_server(client, orgs, session, indexed, model_server):
    key, _ = orgs
    doc_id = indexed(key, "digital.pdf")
    chunk_set = session.scalar(select(ChunkSet).where(ChunkSet.document_id == doc_id))
    model_server.down = True

    assert search.run(session, chunk_set, "the", mode="keyword") == []  # stop words only: no keyword match
    assert search.run(session, chunk_set, "summary", mode="keyword")


def _set_with(session, doc_id, texts):
    """The document's chunk set, with entries of these texts added after its own: (the set, their ids)."""
    chunk_set = session.scalar(select(ChunkSet).where(ChunkSet.document_id == doc_id))
    last = session.scalar(select(func.max(ChunkRow.ordinal)).where(ChunkRow.chunk_set_id == chunk_set.id))
    rows = [
        ChunkRow(id=new_id("ch"), org_id=chunk_set.org_id, chunk_set_id=chunk_set.id, ordinal=last + 1 + i,
                 kind="chunk", content=t, embed=t, block_ids=[], pages=[1], cites=[])
        for i, t in enumerate(texts)
    ]
    session.add_all(rows)
    session.commit()
    return chunk_set, [r.id for r in rows]


@pytest.mark.parametrize(("query", "plain"), [
    (PERTH, True), ("e-mail address", True), ("Oregon depot", True), ('"night shift" roster', False),
    ("night -weekend", False), ("night or day", False), ("night OR day", False),
])
def test_only_queries_without_websearch_syntax_are_plain(query, plain):
    assert search._plain(query) is plain


def test_keyword_a_plain_question_needs_only_some_of_its_words(client, orgs, session, indexed):
    key, _ = orgs
    chunk_set, _ = _set_with(session, indexed(key), [])

    hits = search.run(session, chunk_set, PERTH.replace("?", " zorblax?"), mode="keyword")  # no entry holds "zorblax"

    assert any("Perth Central" in h.content for h in hits)


def test_keyword_entries_holding_every_word_come_first(client, orgs, session, indexed):
    key, _ = orgs
    chunk_set, (some, every) = _set_with(session, indexed(key), [
        "Zorblax notes. Zorblax zorblax zorblax zorblax zorblax.", "Zorblax quindle.",
    ])
    rank = text("SELECT ts_rank_cd(tsv, to_tsquery('english', 'zorblax | quindle')) FROM chunks WHERE id = :id")
    assert session.scalar(rank, {"id": some}) > session.scalar(rank, {"id": every})  # and it comes first in the set

    hits = search.run(session, chunk_set, "zorblax quindle", mode="keyword")

    assert [h.chunk_id for h in hits] == [every, some]


def test_keyword_websearch_syntax_keeps_its_meaning(client, orgs, session, indexed):
    key, _ = orgs
    chunk_set, (phrase, alone, reversed_) = _set_with(session, indexed(key), [
        "Zorblax quindle.", "Zorblax.", "Quindle zorblax.",
    ])

    def ids(query):
        return [h.chunk_id for h in search.run(session, chunk_set, query, mode="keyword")]

    assert ids("zorblax -quindle") == [alone]
    assert ids('"zorblax quindle"') == [phrase]
    assert set(ids("zorblax or plimsk")) == {phrase, alone, reversed_}
    assert ids("what is the") == []  # stop words only: an empty query matches nothing, and raises nothing


def test_an_entry_first_in_one_list_reaches_the_reranker_past_many_in_both(client, orgs, session, indexed):
    """The ledger's lost question: the answer was first in the keyword list and missing from the vector list,
    while dozens of table rows were in both, so fusion ranked it below the top 30 the reranker sees."""
    key, _ = orgs
    query = "zorblax quindle wibbet"
    chunk_set, (answer, *rows) = _set_with(session, indexed(key), [
        "Zorblax quindle wibbet.", *(f"Zorblax entry {i}." for i in range(55)),
    ])
    near = bag_vector(query)
    session.execute(update(ChunkRow).where(ChunkRow.id.in_(rows)).values(embedding=near))
    session.execute(update(ChunkRow).where(ChunkRow.id == answer).values(embedding=[-x for x in near]))
    session.commit()

    def ids(mode, limit):
        return [h.chunk_id for h in search.run(session, chunk_set, query, mode=mode, limit=limit)]

    keyword, vector = ids("keyword", search.CANDIDATES), ids("vector", search.CANDIDATES)
    assert keyword[0] == answer and answer not in vector
    assert len(set(rows) & set(keyword) & set(vector)) > search.RERANK
    assert answer in ids("fused", search.RERANK)
    assert ids("full", 1) == [answer]
