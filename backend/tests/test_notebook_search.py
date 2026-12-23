"""Notebooks, phase N3 (SPEC.md §5 "Notebooks"): search over many chunk sets, filters, scope and the route."""

import logging
from datetime import datetime

import pytest
from sqlalchemy import text, update

from docintel import notebooks
from docintel.auth import create_org
from docintel.config import settings
from docintel.db import ChunkRow, ChunkSet, Document, Job, ModelServer, Notebook, ParseResult, new_id
from docintel.gpu import model_server as managed
from docintel.retrieval import indexing, search
from tests.conftest import auth, bag_vector


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(settings, "backup_retention", "none")


def _at(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _file(session, org_id, notebook_id, path, texts=None, *, ready=True, **fields) -> Document:
    """A current file of the notebook. With `ready`, its chunk set holds one entry per text (bag-of-words vectors,
    like the fake model server's), each on its own page; every text also holds the word "common"."""
    texts = texts if texts is not None else [f"common words of {path}"]
    doc = Document(**{
        "id": new_id("doc"), "org_id": org_id, "filename": path.rsplit("/", 1)[-1], "content_type": "application/pdf",
        "size_bytes": 1, "sha256": new_id("sha"), "page_count": 3, "notebook_id": notebook_id, "notebook_path": path,
        "title": f"Title of {path}", "tags": {}, "retrieval": {"enabled": True, "file_context": True}, **fields,
    })
    session.add(doc)
    job = Job(id=new_id("job"), org_id=org_id, document_id=doc.id, kind="parse", status="succeeded", attempts=1)
    session.add(job)
    session.flush()
    result = ParseResult(
        id=new_id("pr"), org_id=org_id, document_id=doc.id, job_id=job.id, attempt=1, status="succeeded",
        phase="final", storage_prefix=f"test/{doc.id}",
    )
    session.add(result)
    session.flush()
    doc.latest_parse_result_id = result.id
    if ready:
        retrieval = indexing.RetrievalConfig.model_validate(doc.retrieval)
        session.add(ChunkSet(
            id=new_id("cs"), org_id=org_id, document_id=doc.id, parse_result_id=result.id, mode="variable",
            chunk_size=1000, embedding_model=indexing.embedding_model(), chunker=indexing.VERSION,
            file_context="Title — path" if retrieval.file_context else None,
            chunks=[
                ChunkRow(
                    id=new_id("ch"), org_id=org_id, ordinal=i, kind="chunk", content=text, embed=text, block_ids=[],
                    pages=[i + 1], cites=[], embedding=bag_vector(text),
                )
                for i, text in enumerate(texts)
            ],
        ))
    session.commit()
    return doc


@pytest.fixture
def world(client, session, model_server):
    """(key, org id, notebook id) of a fresh organization with an empty notebook."""
    org, key = create_org(session, "Org A")
    notebook = notebooks.create(session, org.id, "N", notebooks.valid_config(None))
    return key, org.id, notebook.id


def _search(client, key, notebook_id, query="common", **body):
    return client.post(f"/v1/notebooks/{notebook_id}/search", headers=auth(key), json={"query": query, "limit": 50, **body})


def _paths(response) -> set[str]:
    return {h["path"] for h in response.json()["hits"]}


# --- search.run over many chunk sets --------------------------------------------------------------------------


def test_search_over_many_sets_draws_candidates_from_all_and_says_where_each_hit_came_from(world, session):
    _, org_id, notebook_id = world
    a = _file(session, org_id, notebook_id, "a.pdf", ["fuel limit for diesel vans", "depot opening hours"])
    b = _file(session, org_id, notebook_id, "b.pdf", ["fuel card lost at the depot", "weekend pickup deadline"])
    sets = notebooks.serving_sets(session, org_id, [a.id, b.id])

    hits = search.run(session, [sets[a.id], sets[b.id]], "fuel", limit=10)

    assert {h.chunk_set_id for h in hits} == {sets[a.id].id, sets[b.id].id}
    assert len(hits) == 4 and len({h.chunk_id for h in hits}) == 4
    contents = {sets[a.id].id: {"fuel limit for diesel vans", "depot opening hours"},
                sets[b.id].id: {"fuel card lost at the depot", "weekend pickup deadline"}}
    assert all(h.content in contents[h.chunk_set_id] for h in hits)
    assert "chunk_set_id" not in hits[0].model_dump(exclude_none=True)  # for code: it is never serialized


def test_with_one_set_only_that_sets_entries_are_found_in_a_fixed_order(world, session):
    _, org_id, notebook_id = world
    a = _file(session, org_id, notebook_id, "a.pdf", ["fuel limit for diesel vans", "depot opening hours"])
    b = _file(session, org_id, notebook_id, "b.pdf", ["fuel card lost at the depot"])
    sets = notebooks.serving_sets(session, org_id, [a.id, b.id])

    def contents(mode, query):
        return [h.content for h in search.run(session, [sets[a.id]], query, mode=mode)]

    assert contents("keyword", "fuel depot") == ["fuel limit for diesel vans", "depot opening hours"]
    assert contents("vector", "fuel limit diesel") == ["fuel limit for diesel vans", "depot opening hours"]
    assert contents("full", "opening hours") == ["depot opening hours", "fuel limit for diesel vans"]
    assert search.run(session, [], "fuel") == []


def test_page_summaries_are_found_by_their_own_search_only(world, session):
    _, org_id, notebook_id = world
    first, second = (_file(session, org_id, notebook_id, f"{n}.pdf", ["pump text", "pump summary"]) for n in "ab")
    session.execute(update(ChunkRow).where(ChunkRow.content == "pump summary").values(kind="page"))
    session.commit()
    sets = list(notebooks.serving_sets(session, org_id, [first.id, second.id]).values())

    for mode in ("keyword", "vector", "fused", "full"):
        assert [h.content for h in search.run(session, sets, "pump summary", mode)] == ["pump text"] * 2
    assert [(r.kind, r.content, r.pages) for r in search.pages(session, sets, "pump summary")] == [("page", "pump summary", [2])] * 2
    assert search.pages(session, [], "pump summary") == []


def test_the_candidate_cap_is_over_all_the_sets_not_per_set(world, session):
    _, org_id, notebook_id = world
    many = [f"common fuel entry number {i}" for i in range(60)]
    a = _file(session, org_id, notebook_id, "a.pdf", many)
    b = _file(session, org_id, notebook_id, "b.pdf", many)
    sets = notebooks.serving_sets(session, org_id, [a.id, b.id])
    in_sets = search._in_sets(list(sets.values()))

    vector = session.execute(search.vector_candidates(in_sets, bag_vector("common fuel entry"))).all()
    keyword = session.execute(search.keyword_candidates(in_sets, "common fuel")).all()

    assert len(vector) == len(keyword) == search.CANDIDATES  # 50 in all, not 50 from each of the two sets
    assert len(search.run(session, list(sets.values()), "common fuel", mode="fused", limit=50)) == 50


def test_a_search_sent_many_times_is_still_planned_with_its_values(world, session):
    _, org_id, notebook_id = world
    a = _file(session, org_id, notebook_id, "a.pdf", ["fuel limit for diesel vans", "depot opening hours"])
    sets = notebooks.serving_sets(session, org_id, [a.id])

    for _ in range(12):  # prepared from the 6th on; Postgres may plan one without its values from its 6th run on
        search.run(session, [sets[a.id]], "fuel depot")

    plans = session.execute(text(
        "SELECT generic_plans, custom_plans FROM pg_prepared_statements WHERE statement LIKE '%ts_rank_cd%'"
    )).all()
    assert plans and all(generic == 0 and custom > 5 for generic, custom in plans)
    session.commit()
    assert session.scalar(text("SHOW plan_cache_mode")) == "auto"  # for that transaction only


# --- the route: scope ------------------------------------------------------------------------------------------


def test_a_search_covers_every_current_file_and_each_hit_names_its_file(client, world, session):
    key, org_id, notebook_id = world
    a = _file(session, org_id, notebook_id, "x/a.pdf", ["common alpha"], title="Alpha report")
    _file(session, org_id, notebook_id, "y/b.pdf", ["common beta"], title=None)

    r = _search(client, key, notebook_id)

    assert r.status_code == 200
    body = r.json()
    assert body["scope"] == {"files": 2, "ready": 2}
    assert {(h["path"], h["filename"], h["title"]) for h in body["hits"]} == {
        ("x/a.pdf", "a.pdf", "Alpha report"), ("y/b.pdf", "b.pdf", "b"),  # no title yet: the file's name
    }
    hit = next(h for h in body["hits"] if h["document_id"] == a.id)
    assert hit["content"] == "common alpha" and hit["pages"] == [1] and hit["kind"] == "chunk"
    assert {"chunk_id", "score", "blocks"} <= set(hit) and "chunk_set_id" not in hit
    assert len(_search(client, key, notebook_id, limit=1).json()["hits"]) == 1


def test_document_ids_narrow_the_scope_and_must_be_current_files_of_the_notebook(client, world, session, monkeypatch):
    key, org_id, notebook_id = world
    a = _file(session, org_id, notebook_id, "a.pdf")
    b = _file(session, org_id, notebook_id, "b.pdf")
    other = notebooks.create(session, org_id, "Other", notebooks.valid_config(None))
    elsewhere = _file(session, org_id, other.id, "c.pdf")

    only_b = _search(client, key, notebook_id, document_ids=[b.id])
    assert only_b.json()["scope"] == {"files": 1, "ready": 1} and _paths(only_b) == {"b.pdf"}
    both = _search(client, key, notebook_id, document_ids=[a.id, b.id, a.id])
    assert both.json()["scope"]["files"] == 2

    for ids in ([elsewhere.id], [a.id, "doc_unknown"], []):
        r = _search(client, key, notebook_id, document_ids=ids)
        assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_request"), ids
    with monkeypatch.context() as small:
        small.setattr(settings, "notebook_max_files", 2)  # more ids than a notebook can hold
        r = _search(client, key, notebook_id, document_ids=[a.id, b.id, "doc_x"])
        assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_request")
        assert "at most 2" in r.json()["error"]["message"]
        assert _search(client, key, notebook_id, document_ids=[a.id, b.id]).status_code == 200
    assert _search(client, key, notebook_id, document_ids="a").status_code == 400
    # A file's pending replacement is not a current file, the old one is.
    pending = _file(session, org_id, notebook_id, "a.pdf", ready=False, replaces_id=a.id)
    assert _search(client, key, notebook_id, document_ids=[pending.id]).status_code == 400
    assert _paths(_search(client, key, notebook_id, document_ids=[a.id])) == {"a.pdf"}


def test_files_not_ready_are_counted_and_skipped_and_a_notebook_with_none_ready_is_409(client, world, session):
    key, org_id, notebook_id = world
    _file(session, org_id, notebook_id, "ready.pdf")
    waiting = _file(session, org_id, notebook_id, "waiting.pdf", ready=False)

    mixed = _search(client, key, notebook_id)
    assert mixed.json()["scope"] == {"files": 2, "ready": 1} and _paths(mixed) == {"ready.pdf"}

    r = _search(client, key, notebook_id, document_ids=[waiting.id])
    assert (r.status_code, r.json()["error"]["code"]) == (409, "notebook_not_ready")


def test_nothing_in_scope_is_200_with_no_hits_even_without_a_model_server(client, world, session, monkeypatch):
    key, org_id, notebook_id = world
    monkeypatch.setattr(settings, "embedding_url", "")

    empty = _search(client, key, notebook_id)
    assert (empty.status_code, empty.json()) == (200, {"scope": {"files": 0, "ready": 0}, "hits": []})

    _file(session, org_id, notebook_id, "a.pdf", tags={"kind": "x"})
    none = _search(client, key, notebook_id, filters=[{"field": "tags.kind", "op": "eq", "value": "y"}])
    assert (none.status_code, none.json()["hits"], none.json()["scope"]["files"]) == (200, [], 0)


def test_a_replaced_file_serves_while_its_replacement_is_pending(client, world, session):
    key, org_id, notebook_id = world
    old = _file(session, org_id, notebook_id, "a.pdf", ["common old text"])
    _file(session, org_id, notebook_id, "a.pdf", ["common new text"], ready=False, replaces_id=old.id)

    r = _search(client, key, notebook_id)

    assert r.json()["scope"] == {"files": 1, "ready": 1}
    assert [(h["document_id"], h["content"]) for h in r.json()["hits"]] == [(old.id, "common old text")]


def test_other_organizations_and_notebooks_are_never_searched(client, world, session):
    key, org_id, notebook_id = world
    mine = _file(session, org_id, notebook_id, "mine.pdf")
    other = notebooks.create(session, org_id, "Other", notebooks.valid_config(None))
    _file(session, org_id, other.id, "elsewhere.pdf")
    org_b, key_b = create_org(session, "Org B")
    theirs = notebooks.create(session, org_b.id, "B", notebooks.valid_config(None))
    _file(session, org_b.id, theirs.id, "theirs.pdf")

    assert _paths(_search(client, key, notebook_id)) == {"mine.pdf"}
    assert _paths(_search(client, key_b, theirs.id)) == {"theirs.pdf"}
    for r in (_search(client, key_b, notebook_id), _search(client, key_b, notebook_id, document_ids=[mine.id])):
        assert (r.status_code, r.json()["error"]["code"]) == (404, "not_found")
    assert _search(client, key, "nb_unknown").status_code == 404


def test_a_deleting_notebook_is_not_searchable(client, world, session):
    key, org_id, notebook_id = world
    _file(session, org_id, notebook_id, "a.pdf")
    session.execute(update(Notebook).values(lifecycle="deleting"))
    session.commit()

    assert _search(client, key, notebook_id).status_code == 404


# --- the route: filters ----------------------------------------------------------------------------------------

A, B, C, D, E = (
    "reports/2024/annual.pdf", "reports/2025/annual.pdf", "invoices/inv_1.pdf", "invoices/50%_off/x.pdf",
    "invoices/50x_off/y.pdf",
)


@pytest.fixture
def filed(world, session):
    """Five files that differ in every field a filter reads."""
    key, org_id, notebook_id = world
    specs = [
        (A, dict(page_count=10, created_at=_at("2024-03-01T00:00:00+00:00"), title="Annual report 2024",
                 tags={"kind": "report", "year": 2024, "draft": False, "score": 1.5})),
        (B, dict(page_count=20, created_at=_at("2025-03-01T00:00:00+00:00"), title="Annual report 2025",
                 tags={"kind": "report", "year": 2025, "draft": True, "score": 10})),
        (C, dict(page_count=1, created_at=_at("2025-06-15T12:00:00+00:00"), title="Invoice 1", content_type="image/png",
                 tags={"kind": "invoice", "year": "2025"})),
        (D, dict(page_count=3, created_at=_at("2025-07-01T00:00:00+00:00"), title="Sale", tags={})),
        (E, dict(page_count=5, created_at=_at("2025-07-02T00:00:00+00:00"), title=None, parsing={"mode": "vision"},
                 tags={"kind": "Zeta"})),
    ]
    for path, fields in specs:
        _file(session, org_id, notebook_id, path, **fields)
    return key, notebook_id


def f(field, op, value) -> dict:
    return {"field": field, "op": op, "value": value}


CASES = [
    # file.path
    (f("file.path", "eq", C), {C}),
    (f("file.path", "ne", C), {A, B, D, E}),
    (f("file.path", "prefix", "reports/"), {A, B}),
    (f("file.path", "prefix", "invoices/50%_"), {D}),  # % and _ are only themselves in a prefix
    (f("file.path", "prefix", "invoices/50x"), {E}),
    (f("file.path", "prefix", "%"), set()),
    (f("file.path", "in", [A, E, "nope.pdf"]), {A, E}),
    (f("file.path", "nin", [A, E]), {B, C, D}),
    (f("file.path", "gt", "invoices/inv_1.pdf"), {A, B}),
    # file.type
    (f("file.type", "eq", "image/png"), {C}),
    (f("file.type", "ne", "image/png"), {A, B, D, E}),
    (f("file.type", "in", ["image/png", "text/plain"]), {C}),
    # file.pages
    (f("file.pages", "gt", 10), {B}),
    (f("file.pages", "gte", 10), {A, B}),
    (f("file.pages", "lt", 3), {C}),
    (f("file.pages", "lte", 3), {C, D}),
    (f("file.pages", "eq", 5), {E}),
    (f("file.pages", "eq", 5.0), {E}),
    (f("file.pages", "ne", 5), {A, B, C, D}),
    (f("file.pages", "in", [1, 5]), {C, E}),
    (f("file.pages", "nin", [1, 5]), {A, B, D}),
    # file.uploaded_at: a date is its start, in UTC
    (f("file.uploaded_at", "gte", "2025-01-01"), {B, C, D, E}),
    (f("file.uploaded_at", "lt", "2025-03-01"), {A}),
    (f("file.uploaded_at", "eq", "2025-03-01"), {B}),
    (f("file.uploaded_at", "gt", "2025-06-15T12:00:00Z"), {D, E}),
    (f("file.uploaded_at", "eq", "2025-06-15T14:00:00+02:00"), {C}),
    (f("file.uploaded_at", "lte", "2025-06-15T12:00:00"), {A, B, C}),  # no zone: UTC
    (f("file.uploaded_at", "in", ["2024-03-01", "2025-07-02T00:00:00+00:00"]), {A, E}),
    (f("file.uploaded_at", "nin", ["2024-03-01"]), {B, C, D, E}),
    # file.mode
    (f("file.mode", "eq", "vision"), {E}),
    (f("file.mode", "ne", "vision"), {A, B, C, D}),
    (f("file.mode", "in", ["fast", "vision"]), {A, B, C, D, E}),
    # file.title: a file without one (E) matches no condition
    (f("file.title", "eq", "Invoice 1"), {C}),
    (f("file.title", "ne", "Invoice 1"), {A, B, D}),
    (f("file.title", "nin", ["Invoice 1"]), {A, B, D}),
    (f("file.title", "in", ["Sale", "Invoice 1"]), {C, D}),
    # tags: strings as text
    (f("tags.kind", "eq", "report"), {A, B}),
    (f("tags.kind", "ne", "report"), {C, E}),  # D has no kind: no condition on it holds
    (f("tags.kind", "in", ["invoice", "Zeta"]), {C, E}),
    (f("tags.kind", "nin", ["report"]), {C, E}),
    (f("tags.kind", "gt", "invoice"), {A, B}),  # "C" order: "Zeta" sorts before lower-case words
    (f("tags.kind", "lte", "invoice"), {C, E}),
    # tags: numbers as numbers, only against numeric values (C's "2025" is a string)
    (f("tags.year", "eq", 2024), {A}),
    (f("tags.year", "gt", 2024), {B}),
    (f("tags.year", "gte", 2024), {A, B}),
    (f("tags.year", "ne", 2024), {B}),
    (f("tags.year", "in", [2024, 2025]), {A, B}),
    (f("tags.year", "nin", [2024]), {B}),
    (f("tags.year", "eq", "2025"), {C}),
    (f("tags.year", "gt", "2024"), {C}),
    (f("tags.score", "eq", 1.5), {A}),
    (f("tags.score", "lt", 2), {A}),
    (f("tags.score", "gte", 1.5), {A, B}),
    # tags: booleans, eq/ne/in/nin only
    (f("tags.draft", "eq", True), {B}),
    (f("tags.draft", "eq", False), {A}),
    (f("tags.draft", "ne", True), {A}),
    (f("tags.draft", "in", [True, False]), {A, B}),
    (f("tags.draft", "nin", [True]), {A}),
    (f("tags.draft", "eq", "true"), set()),  # the string "true" is not the boolean
    # a tag no file has
    (f("tags.missing", "eq", "x"), set()),
    (f("tags.missing", "ne", "x"), set()),
    (f("tags.missing", "nin", ["x"]), set()),
]


@pytest.mark.parametrize("filter_, expected", CASES, ids=[f"{c[0]['field']} {c[0]['op']} {c[0]['value']}" for c in CASES])
def test_each_filter_field_and_operator_selects_its_files(client, filed, filter_, expected):
    key, notebook_id = filed

    r = _search(client, key, notebook_id, filters=[filter_])

    assert r.status_code == 200, r.text
    assert (r.json()["scope"], _paths(r)) == ({"files": len(expected), "ready": len(expected)}, expected)


def test_all_filters_must_hold_and_they_combine_with_document_ids(client, filed, session):
    key, notebook_id = filed
    ids = {d.notebook_path: d.id for d in session.query(Document).all()}

    both = _search(client, key, notebook_id, filters=[f("tags.kind", "eq", "report"), f("file.pages", "gt", 10)])
    assert _paths(both) == {B}
    ticked = _search(client, key, notebook_id, document_ids=[ids[A], ids[C]], filters=[f("tags.kind", "eq", "report")])
    assert _paths(ticked) == {A}
    assert _search(client, key, notebook_id, filters=[]).json()["scope"]["files"] == 5
    ten = [f("file.pages", "gte", 0)] * 10
    assert _search(client, key, notebook_id, filters=ten).json()["scope"]["files"] == 5


def test_a_list_of_a_hundred_values_is_the_most_in_and_nin_take(client, filed):
    key, notebook_id = filed
    assert _search(client, key, notebook_id, filters=[f("file.pages", "in", list(range(100)))]).status_code == 200
    r = _search(client, key, notebook_id, filters=[f("file.pages", "in", list(range(101)))])
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_filter")


BAD = [
    ("filters[1]: field", f("file.size", "eq", 1)),
    ("filters[1]: field", f("tags.Bad-Key", "eq", 1)),
    ("filters[1]: field", f("tags.", "eq", 1)),
    ("filters[1]: field", f(5, "eq", 1)),
    ("filters[1]: op", f("file.pages", "like", 1)),
    ("filters[1]: prefix", f("tags.kind", "prefix", "r")),
    ("filters[1]: prefix", f("file.title", "prefix", "r")),
    ("filters[1]: a boolean", f("tags.draft", "gt", True)),
    ("filters[1]: file.pages takes numbers", f("file.pages", "eq", "3")),
    ("filters[1]: file.pages takes numbers", f("file.pages", "eq", True)),
    ("filters[1]: file.pages takes numbers", f("file.pages", "in", [1, "2"])),
    ("filters[1]: file.path takes strings", f("file.path", "eq", 3)),
    ("filters[1]: file.uploaded_at takes ISO 8601", f("file.uploaded_at", "gt", "yesterday")),
    ("filters[1]: file.uploaded_at takes ISO 8601", f("file.uploaded_at", "gt", 2025)),
    ("filters[1]: value must be a string", f("tags.kind", "eq", None)),
    ("filters[1]: value must be a string", f("tags.kind", "eq", ["a"])),
    ("filters[1]: value must be a list", f("tags.kind", "in", [])),
    ("filters[1]: value must be a list", f("tags.kind", "nin", "report")),
    ("filters[1]: value must be a list", f("file.pages", "in", 3)),
    ("filters[1]: tags.kind takes strings", f("tags.kind", "in", ["a", 1])),
    ("filters[1]: needs exactly", {"field": "file.pages", "op": "eq"}),
    ("filters[1]: needs exactly", {**f("file.pages", "eq", 1), "extra": 1}),
    ("filters[1]: needs exactly", "file.pages"),
]


@pytest.mark.parametrize("message, bad", BAD, ids=[f"{m} {b}" for m, b in BAD])
def test_an_invalid_filter_is_400_naming_its_position(client, filed, message, bad):
    key, notebook_id = filed

    r = _search(client, key, notebook_id, filters=[f("file.pages", "gt", 0), bad])

    assert r.status_code == 400
    error = r.json()["error"]
    assert error["code"] == "invalid_filter" and error["message"].startswith(message), error


def test_filters_that_are_not_a_short_list_are_invalid_too(client, filed):
    key, notebook_id = filed
    for filters in ("tags.kind", {"field": "x"}, [f("file.pages", "gt", 0)] * 11):
        r = _search(client, key, notebook_id, filters=filters)
        assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_filter"), filters
    # Checked before the notebook is read, but never for another organization's notebook (404 first is not required).
    assert _search(client, key, notebook_id, filters=None).status_code == 200


def test_query_limit_and_unknown_fields_follow_the_per_document_rules(client, filed):
    key, notebook_id = filed
    for body in ({"limit": 0}, {"limit": 51}, {"limit": True}, {"limit": "5"}, {"query": ""}, {"query": "x" * 1001},
                 {"query": 5}, {"extra": 1}):
        r = client.post(f"/v1/notebooks/{notebook_id}/search", headers=auth(key), json={"query": "common", **body})
        assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_request"), body
    assert client.post(f"/v1/notebooks/{notebook_id}/search", headers=auth(key), json={}).status_code == 400
    assert client.post(f"/v1/notebooks/{notebook_id}/search", headers=auth(key), json=[1]).status_code == 400
    default = client.post(f"/v1/notebooks/{notebook_id}/search", headers=auth(key), json={"query": "common"})
    assert default.status_code == 200 and len(default.json()["hits"]) == 5


def test_filter_values_in_the_sql_are_parameters_not_text(client, filed):
    key, notebook_id = filed
    hostile = "x') OR ('1'='1"
    r = _search(client, key, notebook_id, filters=[f("file.title", "eq", hostile)])
    assert (r.status_code, r.json()["scope"]["files"]) == (200, 0)
    r = _search(client, key, notebook_id, filters=[f("file.path", "prefix", hostile)])
    assert (r.status_code, r.json()["scope"]["files"]) == (200, 0)


# --- the model server ------------------------------------------------------------------------------------------


def test_model_server_down_or_missing_is_503(client, world, session, model_server, monkeypatch):
    key, org_id, notebook_id = world
    _file(session, org_id, notebook_id, "a.pdf")

    model_server.down = True
    down = _search(client, key, notebook_id)
    model_server.down = False
    monkeypatch.setattr(settings, "reranker_url", "")
    missing = _search(client, key, notebook_id)

    for r in (down, missing):
        assert (r.status_code, r.json()["error"]["code"]) == (503, "model_server_unavailable")


def test_managed_search_starts_the_server_and_says_when_to_retry(client, world, session, monkeypatch):
    key, org_id, notebook_id = world
    _file(session, org_id, notebook_id, "a.pdf")
    monkeypatch.setattr(settings, "models_managed", True)  # managed from now on; its server is down

    starting = _search(client, key, notebook_id)
    error = starting.json()["error"]
    assert (starting.status_code, error["code"]) == (503, "model_server_starting")
    assert error["eta_s"] > 0
    demanded = managed.get(session).demand_at
    assert demanded is not None

    session.execute(update(ModelServer).values(state="failed", error="No GPU is free in EU-SE-1."))
    session.commit()
    failed = _search(client, key, notebook_id).json()["error"]
    assert failed["code"] == "model_server_unavailable" and "No GPU is free" in failed["message"]

    session.execute(update(ModelServer).values(state="ready", error=None))
    session.commit()
    assert _search(client, key, notebook_id).status_code == 200
    assert managed.get(session).demand_at > demanded


def test_managed_search_with_nothing_to_search_starts_nothing(client, world, session, monkeypatch):
    key, org_id, notebook_id = world
    monkeypatch.setattr(settings, "models_managed", True)
    _file(session, org_id, notebook_id, "waiting.pdf", ready=False)

    assert _search(client, key, notebook_id).json()["error"]["code"] == "notebook_not_ready"
    assert _search(client, key, notebook_id, filters=[f("file.pages", "gt", 99)]).status_code == 200
    assert managed.get(session).demand_at is None


# --- logs ------------------------------------------------------------------------------------------------------


def test_the_log_line_has_ids_and_counts_and_never_the_query_filters_paths_or_titles(client, filed, caplog):
    key, notebook_id = filed
    caplog.set_level(logging.INFO, logger="docintel")
    secret_query = "zorblax quindle"

    r = _search(
        client, key, notebook_id, secret_query,
        filters=[f("tags.kind", "eq", "report"), f("file.path", "prefix", "reports/2024")],
    )

    assert r.status_code == 200
    lines = [rec.getMessage() for rec in caplog.records if "search" in rec.getMessage() and notebook_id in rec.getMessage()]
    assert len(lines) == 1 and " 2 filters, 1 files, 1 ready, " in lines[0]
    text = "\n".join(rec.getMessage() for rec in caplog.records)
    for secret in (secret_query, "zorblax", "reports", "annual", "Annual report", "report"):
        assert secret not in text.replace(notebook_id, ""), secret


# --- from upload to search -------------------------------------------------------------------------------------


def test_an_uploaded_file_is_indexed_with_file_context_and_its_path_is_in_the_keyword_index(client, orgs, session, model_server):
    from sqlalchemy import select

    from tests.conftest import work_one
    from tests.test_notebooks import _file as add_file
    from tests.test_notebooks import _notebook

    model_server.reply = lambda body: "Annual report of Northwind"
    key, _ = orgs
    notebook_id = _notebook(client, key)
    assert "file_context" not in client.get(f"/v1/notebooks/{notebook_id}", headers=auth(key)).json()["config"]["retrieval"]
    file = add_file(client, key, notebook_id, "animals/zebra-notes/digital.pdf")
    work_one()
    work_one()

    doc = session.get(Document, file["document_id"])
    assert doc.retrieval["file_context"] is True
    (chunk_set,) = session.scalars(select(ChunkSet).where(ChunkSet.document_id == doc.id))
    assert chunk_set.file_context == "Annual report of Northwind — animals / zebra-notes / digital (pdf), digital.pdf"
    rows = session.scalars(select(ChunkRow).where(ChunkRow.chunk_set_id == chunk_set.id)).all()
    assert rows and all(r.embed.startswith(chunk_set.file_context) and chunk_set.file_context not in r.content for r in rows)
    # No entry's text has the path, but the keyword index does, word by word.
    assert not any("zebra" in r.content.lower() for r in rows)
    zebra = search.run(session, chunk_set, "zebra", mode="keyword", limit=50)
    assert len(zebra) == sum(r.kind != "page" for r in rows)  # a page's summary is never a hit
    for query in ("animals", "digital.pdf"):  # the name as written, which Postgres reads as one word, finds it too
        assert len(search.run(session, chunk_set, query, mode="keyword", limit=50)) == len(zebra)

    r = _search(client, key, notebook_id, "digital report")
    assert r.status_code == 200
    body = r.json()
    assert body["scope"] == {"files": 1, "ready": 1} and body["hits"]
    assert {(h["document_id"], h["path"], h["filename"]) for h in body["hits"]} == {
        (doc.id, "animals/zebra-notes/digital.pdf", "digital.pdf")
    }


def test_the_path_in_the_file_context_gives_folder_words_and_the_file_stem_as_separate_lexemes(session):
    from sqlalchemy import func, select

    from tests.test_chunking import response, stack

    parsed = response(stack([("t", "Title", "Annual report"), ("a", "Text", "Words.")]))
    prefix = indexing.file_prefix(parsed, "annual.pdf", "reports/2024/annual-summary.pdf")

    assert prefix == "Annual report — reports / 2024 / annual-summary (pdf), annual-summary.pdf"
    lexemes = set(session.scalar(select(func.tsvector_to_array(func.to_tsvector(text_("english"), prefix)))))
    assert {"report", "2024", "annual", "summari", "pdf", "annual-summari", "annual-summary.pdf"} <= lexemes
    # A path with no folder or no extension
    assert indexing.file_prefix(parsed, "a.pdf", "a.pdf") == "Annual report — a (pdf), a.pdf"
    assert indexing.file_prefix(parsed, "README", "docs/README") == "Annual report — docs / README"
    assert indexing.file_prefix(parsed, "x.tar.gz", None) == "Annual report — x.tar (gz), x.tar.gz"


def text_(value: str):
    from sqlalchemy import literal_column

    return literal_column(f"'{value}'::regconfig")


def test_a_file_has_its_name_as_title_from_the_start_so_a_title_filter_works_while_it_parses(client, orgs, session, model_server):
    from tests.test_notebooks import _file as add_file
    from tests.test_notebooks import _notebook

    key, _ = orgs
    notebook_id = _notebook(client, key)
    file = add_file(client, key, notebook_id, "a/digital.pdf")  # queued: nothing is parsed or indexed yet

    listed = client.get(f"/v1/notebooks/{notebook_id}/files", headers=auth(key)).json()["files"]
    assert (file["title"], listed[0]["title"], session.get(Document, file["document_id"]).title) == ("digital",) * 3
    same = _search(client, key, notebook_id, filters=[f("file.title", "eq", "digital")])
    assert (same.status_code, same.json()["error"]["code"]) == (409, "notebook_not_ready")  # in scope, not ready
    other = _search(client, key, notebook_id, filters=[f("file.title", "eq", "other")])
    assert (other.status_code, other.json()["scope"]) == (200, {"files": 0, "ready": 0})


def test_file_context_is_set_by_notebooks_not_by_clients(client, orgs, session):
    from tests.conftest import upload

    key, _ = orgs
    r = upload(client, key, "digital.pdf", {"enabled": True, "file_context": True})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_request")
    assert "set by notebooks" in r.json()["error"]["message"]

    ok = upload(client, key, "digital.pdf", {"enabled": True, "file_context": False})
    assert ok.status_code == 202
    doc_id = ok.json()["document"]["id"]
    from tests.conftest import work_one

    work_one()
    again = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"retrieval": {"file_context": True}})
    assert (again.status_code, again.json()["error"]["code"]) == (400, "invalid_request")
    assert client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"retrieval": {"file_context": False}}).status_code == 202
