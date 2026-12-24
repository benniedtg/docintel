"""GET /v1/jobs/{id}/result: the job first, then its Markdown and items page by page."""

import json

import pytest

from lexer_studio import result
from lexer_studio.db import Document, Job, ParseResult, new_id
from lexer_studio.schema import (
    BBox,
    Block,
    ChartData,
    Chunk,
    FullResult,
    GranularConfidence,
    PageError,
    PageInfo,
    PageScores,
    ParseResponse,
    TableCell,
    Usage,
)
from lexer_studio.storage import storage
from tests.conftest import add_document, add_parse, auth, upload, work_one
from tests.fixtures.make_fixtures import OUT


def _block(id: str, type: str, content: str, page: int = 1, score: float | None = 0.9, **extra) -> Block:
    return Block(
        id=id, type=type, content=content, confidence="high",
        bbox=BBox(left=0.1, top=0.2, width=0.5, height=0.25, page=page, original_page=page),
        granular_confidence=GranularConfidence(parse_confidence=score), **extra,
    )


def _cell(row: int, col: int, text: str, col_span: int = 1) -> TableCell:
    return TableCell(row=row, col=col, row_span=1, col_span=col_span, text=text, is_column_header=row == 0,
                     is_row_header=False, bbox=None)


def _page(page: int, error: PageError | None = None) -> PageInfo:
    return PageInfo(page=page, original_page=page, width=600, height=800, rotation=0, text_source="native", error=error,
                    scores=PageScores(native_text=None, layout=None, ocr=None))


def _response(blocks: list[Block], pages: list[PageInfo]) -> ParseResponse:
    return ParseResponse(
        job_id="job_x", document_id="doc_x", duration=1.0, status="succeeded", usage=Usage(num_pages=len(pages)),
        result=FullResult(chunks=[Chunk(content="whole", embed="whole", blocks=blocks)]), pages=pages,
    )


def _publish(session, doc: Document, job: Job, response: ParseResponse, phase: str) -> None:
    row = ParseResult(id=new_id("pr"), org_id=doc.org_id, document_id=doc.id, job_id=job.id, attempt=1,
                      status="succeeded", phase=phase, storage_prefix=f"test/{new_id('x')}")
    storage.write_bytes(row.result_key, response.model_dump_json().encode())
    session.add(row)
    session.commit()


def test_content_is_split_by_page_with_headers_and_footers_apart():
    markdown, items = result.result_pages(_response([
        _block("p1-b1", "Header", "Running head"),
        _block("p1-b2", "Title", "A title"),
        _block("p1-b3", "Section Header", "Part one", level=2),
        _block("p1-b4", "Text", "Body text."),
        _block("p1-b5", "Footer", "Page 1"),
        _block("p2-b1", "List Item", "First point", page=2),
    ], [_page(1), _page(2)]))

    first, second = markdown.pages
    assert (first.page_number, first.success, first.header, first.footer) == (1, True, "Running head", "Page 1")
    assert first.markdown == "# A title\n\n### Part one\n\nBody text."
    assert (second.markdown, second.header, second.footer) == ("- First point", None, None)

    assert [(i.id, i.type, i.level) for i in items.pages[0].items] == [
        ("p1-b1", "header", None), ("p1-b2", "heading", 1), ("p1-b3", "heading", 3), ("p1-b4", "text", None),
        ("p1-b5", "footer", None),
    ]
    assert (items.pages[0].page_width, items.pages[0].page_height) == (600, 800)
    title = items.pages[0].items[1]
    assert (title.md, title.value) == ("# A title", "A title")
    # In points of the page, not fractions of it.
    assert title.bbox[0].model_dump() == {"x": 60, "y": 160, "w": 300, "h": 200, "confidence": 0.9, "label": "Title"}


def test_optional_fields_are_left_out_when_an_item_has_none():
    _, items = result.result_pages(_response([_block("p1-b1", "Text", "Body text.", score=None)], [_page(1)]))

    item = items.model_dump(exclude_unset=True)["pages"][0]["items"][0]
    assert set(item) == {"id", "type", "md", "bbox"}
    assert item["bbox"][0]["confidence"] is None


def test_a_table_has_its_rows_and_a_merged_cell_is_written_once():
    cells = [_cell(0, 0, "Region", col_span=2), _cell(1, 0, "North"), _cell(1, 1, "12")]
    _, items = result.result_pages(_response([_block("p1-b1", "Table", "<table>…</table>", cells=cells)], [_page(1)]))

    table = items.pages[0].items[0]
    assert (table.type, table.md) == ("table", "<table>…</table>")
    assert table.rows == [["Region", None], ["North", "12"]]


def test_a_figure_has_its_summary_text_and_chart():
    chart = ChartData(columns=["Year", "Sales"], rows=[["2026", "12"]])
    figure = _block("p1-b1", "Figure", "", description="Sales by year.", figure_text="2026", chart=chart,
                    image_url="http://api.test/image")
    _, items = result.result_pages(_response([figure], [_page(1)]))

    image = items.pages[0].items[0]
    assert (image.type, image.caption, image.text, image.url) == ("image", "Sales by year.", "2026", "http://api.test/image")
    assert image.chart == chart


def test_a_page_that_failed_says_why():
    error = PageError(code="timeout", message="The page ran out of time.")
    markdown, items = result.result_pages(_response([_block("p1-b1", "Text", "Read.")], [_page(1), _page(2, error)]))

    assert markdown.pages[0].success and items.pages[0].success
    failed = {"page_number": 2, "success": False, "error": "The page ran out of time."}
    assert markdown.model_dump(exclude_unset=True)["pages"][1] == failed
    assert items.model_dump(exclude_unset=True)["pages"][1] == failed


def test_the_job_is_there_from_the_start_and_its_content_once_parsed(client, orgs):
    key, other = orgs
    data = (OUT / "digital.pdf").read_bytes()
    form = {"user_metadata": json.dumps({"case": "A-17", "nested": {"priority": 2}})}
    body = client.post("/v1/documents", headers=auth(key), files={"file": ("report.pdf", data)}, data=form).json()
    job_id = body["job"]["id"]
    url = f"/v1/jobs/{job_id}/result"

    queued = client.get(url, headers=auth(key)).json()
    assert queued["markdown"] is None and queued["items"] is None
    job = queued["job"]
    assert (job["id"], job["status"], job["name"], job["mode"]) == (job_id, "queued", "report.pdf", "fast")
    assert job["project_id"] == client.get("/v1/me", headers=auth(key)).json()["org_id"]
    assert job["error_message"] is None and job["created_at"] == job["updated_at"]
    assert job["user_metadata"] == {"case": "A-17", "nested": {"priority": 2}}

    work_one()

    done = client.get(url, headers=auth(key)).json()
    assert list(done) == ["job", "markdown", "items"]
    assert done["job"]["status"] == "succeeded" and done["job"]["updated_at"] > done["job"]["created_at"]
    parsed = client.get(f"/v1/documents/{body['document']['id']}/parse", headers=auth(key)).json()
    blocks = parsed["result"]["chunks"][0]["blocks"]
    assert [i["id"] for p in done["items"]["pages"] for i in p["items"]] == [b["id"] for b in blocks]
    assert [p["page_number"] for p in done["markdown"]["pages"]] == [p["page"] for p in parsed["pages"]]

    assert client.get(url, headers=auth(other)).status_code == 404


def test_a_failed_job_says_why_and_has_no_content(client, session, org):
    org_id, key = org
    job = add_parse(session, org_id, add_document(session, org_id).id, "failed")
    job.error_code, job.error_message = "corrupt_file", "The file could not be opened."
    session.commit()

    body = client.get(f"/v1/jobs/{job.id}/result", headers=auth(key)).json()
    assert (body["job"]["status"], body["job"]["error_message"]) == ("failed", "The file could not be opened.")
    assert body["job"]["user_metadata"] is None
    assert body["markdown"] is None and body["items"] is None


def test_the_final_result_replaces_the_preliminary_one(client, session, org):
    org_id, key = org
    doc = add_document(session, org_id)
    job = add_parse(session, org_id, doc.id, "running")
    _publish(session, doc, job, _response([_block("p1-b1", "Text", "Base.")], [_page(1)]), "preliminary")

    body = client.get(f"/v1/jobs/{job.id}/result", headers=auth(key)).json()
    assert (body["job"]["status"], body["markdown"]["pages"][0]["markdown"]) == ("running", "Base.")

    _publish(session, doc, job, _response([_block("p1-b1", "Text", "Final.")], [_page(1)]), "final")
    body = client.get(f"/v1/jobs/{job.id}/result", headers=auth(key)).json()
    assert body["markdown"]["pages"][0]["markdown"] == "Final."


def test_only_parse_jobs_have_a_result(client, session, org):
    org_id, key = org
    job = add_parse(session, org_id, add_document(session, org_id).id, "succeeded")
    job.kind = "index"
    session.commit()

    assert client.get(f"/v1/jobs/{job.id}/result", headers=auth(key)).status_code == 404


@pytest.mark.parametrize("value", ["[1]", "not json", '"text"', json.dumps({"k": "x" * 5000}), '{"n": NaN}', '{"a": "\\u0000"}'])
def test_bad_user_metadata_is_rejected(client, orgs, value):
    r = client.post("/v1/documents", headers=auth(orgs[0]), files={"file": ("d.pdf", (OUT / "digital.pdf").read_bytes())},
                    data={"user_metadata": value})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "invalid_request")
    assert client.get("/v1/documents", headers=auth(orgs[0])).json()["documents"] == []


def test_an_upload_key_covers_the_metadata(client, orgs):
    headers = auth(orgs[0]) | {"Idempotency-Key": "one"}

    def send(metadata: dict):
        return client.post("/v1/documents?parse=false", headers=headers, data={"user_metadata": json.dumps(metadata)},
                           files={"file": ("d.pdf", (OUT / "digital.pdf").read_bytes())})

    first = send({"a": 1}).json()["document"]["id"]
    assert send({"a": 1}).json()["document"]["id"] == first
    assert send({"a": 2}).status_code == 409


def test_an_upload_without_metadata_stores_none(client, session, orgs):
    doc_id = upload(client, orgs[0], "digital.pdf").json()["document"]["id"]
    assert session.get(Document, doc_id).user_metadata is None
