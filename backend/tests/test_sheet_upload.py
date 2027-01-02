"""Excel and CSV files through the API: what is taken, the two switches, and that no model or GPU is used for them."""

import io
import json

import pytest

from lexer_studio import conversion, eta, jobs, processes
from lexer_studio.config import settings
from lexer_studio.db import Document, Job
from lexer_studio.sheets.source import SheetFile
from tests.conftest import auth, work_one
from tests.test_sheet_reader import saved, workbook

NOT_FAST = "Fast mode can't read spreadsheets. Choose Standard or Agentic."


def sales() -> bytes:
    book, sheet = workbook(["Region", "Amount"], ["North", 1200.5], [], ["Kind", "Cost"], ["Rent", 9])
    sheet["B2"].number_format = '"$"#,##0.00'
    book.create_sheet("Old").sheet_state = "hidden"
    book["Old"]["A1"] = "secret"
    return saved(book)


def send(client, key: str, data: bytes, name: str = "sales.xlsx", parsing: dict | None = None, **query):
    form = {"parsing": json.dumps(parsing)} if parsing else None
    return client.post("/v1/documents", headers=auth(key), files={"file": (name, io.BytesIO(data))}, data=form, params=query)


def parsed(client, key: str, *args, **kwargs) -> dict:
    """The result of a file's parse."""
    doc = send(client, key, *args, **kwargs).json()["document"]
    work_one()
    return client.get(f"/v1/documents/{doc['id']}/parse", headers=auth(key)).json()


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    """Fails a test that asks for a GPU or a model, though the server has them all."""
    def used(*args, **kwargs):
        raise AssertionError("a spreadsheet needs no model")

    monkeypatch.setattr(settings, "parse_service", "app")
    monkeypatch.setattr(settings, "vlm_url", "http://vlm")
    monkeypatch.setattr(settings, "vlm_parser_url", "http://vlm-parser")
    monkeypatch.setattr(conversion, "_on_service", used)
    monkeypatch.setattr(conversion.vlm_pass, "probe", used)
    monkeypatch.setattr(conversion.vlm_pass, "run", used)
    monkeypatch.setattr(jobs.warm, "start", used)


@pytest.mark.parametrize("mode", ["standard", "agentic"])
def test_a_workbook_is_read_without_a_model_in_both_modes(client, orgs, session, mode):
    key, _ = orgs
    sent = send(client, key, sales(), parsing={"mode": mode}).json()["document"]
    assert (sent["content_type"], sent["page_count"]) == (SheetFile.XLSX, 1)
    job = work_one()
    result = client.get(f"/v1/documents/{sent['id']}/parse", headers=auth(key)).json()
    assert [b["content"] for b in result["result"]["chunks"][0]["blocks"]] == [
        "Sales", "| Region | Amount |\n| --- | --- |\n| North | $1,200.50 |\n| Kind | Cost |\n| Rent | 9 |",
    ]
    assert result["processing"]["mode"] == mode and result["processing"]["hidden_sheets"] == 1
    stats = session.get(Job, job.id, populate_existing=True).stats
    assert (stats["pages"], stats["tables"], stats["parse_service"]) == (1, 1, None)
    found = client.get(f"/v1/parse_results/{result['parse_result_id']}/spreadsheet", headers=auth(key)).json()
    assert [s["name"] for s in found["sheets"]] == ["Sales"]


def test_a_csv_file_is_known_by_its_name(client, orgs):
    key, _ = orgs
    assert parsed(client, key, b"Name;Code\nAnn;007", "list.csv")["pages"][0]["sheet"]["name"] is None
    refused = send(client, key, b"Name;Code\nAnn;007", "list.txt")
    assert (refused.status_code, refused.json()["error"]["message"]) == (
        415, "Supported types are PDF, PNG, JPEG, TIFF, Excel (.xlsx, .xlsm) and CSV.",
    )


def test_a_file_that_cannot_be_read_is_refused_at_the_upload(client, orgs):
    key, _ = orgs
    old = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(600)
    for data, name, code, words in [
        (old, "a.xls", "unsupported_type", "Save it as .xlsx"),
        (old + "EncryptedPackage".encode("utf-16-le"), "a.xlsx", "encrypted", "password-protected"),
    ]:
        error = send(client, key, data, name)
        assert error.status_code == 415 and error.json()["error"]["code"] == code and words in error.json()["error"]["message"]


def test_the_switches_are_kept_and_change_the_result(client, orgs):
    key, _ = orgs
    switches = {"detect_subtables": True, "include_hidden": True}
    sent = send(client, key, sales(), parsing={"mode": "standard", "spreadsheet": switches}).json()["document"]
    work_one()
    assert sent["parsing"] == {"mode": "standard", "spreadsheet": switches}
    result = client.get(f"/v1/documents/{sent['id']}/parse", headers=auth(key)).json()
    assert [b["type"] for b in result["result"]["chunks"][0]["blocks"]] == [
        "Section Header", "Table", "Table", "Section Header", "Text",
    ]
    assert result["processing"]["spreadsheet"] == switches


def test_fast_mode_refuses_a_spreadsheet_at_the_upload_at_a_new_parse_and_in_a_batch(client, orgs):
    key, _ = orgs
    refused = send(client, key, sales(), parsing={"mode": "fast"})
    assert (refused.status_code, refused.json()["error"]["message"]) == (422, NOT_FAST)
    doc = send(client, key, sales(), parse=False).json()["document"]
    again = client.post(f"/v1/documents/{doc['id']}/parse", headers=auth(key), json={"parsing": {"mode": "fast"}})
    assert (again.status_code, again.json()["error"]["message"]) == (422, NOT_FAST)
    body = {"kind": "parse", "document_ids": [doc["id"]], "parsing": {"mode": "fast"}}
    batch = client.post("/v1/processes", headers=auth(key), json=body).json()
    work_one()
    processes.reconcile()
    item = client.get(f"/v1/processes/{batch['id']}", headers=auth(key)).json()["items"][0]
    assert (item["status"], item["error"]["message"]) == ("failed", NOT_FAST)


def test_the_same_file_is_copied_with_the_same_switches_in_either_mode(client, orgs, session):
    key, _ = orgs
    data = sales()  # once: a workbook holds the time it was saved
    first = parsed(client, key, data)
    copies = []
    for parsing in ({"mode": "agentic"}, {"mode": "agentic", "spreadsheet": {"detect_subtables": True}}):
        send(client, key, data, parsing=parsing)
        copies.append(session.get(Job, work_one().id).stats.get("reused_from"))
    assert copies == [first["parse_result_id"], None]
    last = session.query(Document).order_by(Document.created_at).all()[1]
    copy = client.get(f"/v1/documents/{last.id}/parse", headers=auth(key)).json()
    assert copy["processing"]["mode"] == "agentic" and copy["result"] == first["result"]


def test_a_batch_takes_spreadsheets_with_the_switches(client, orgs):
    key, _ = orgs
    docs = [send(client, key, data, name, parse=False).json()["document"]["id"] for data, name in
            [(sales(), "a.xlsx"), (b"Name,Code\nAnn,007", "b.csv")]]
    body = {"kind": "parse", "document_ids": docs, "parsing": {"mode": "agentic", "spreadsheet": {"include_hidden": True}}}
    batch = client.post("/v1/processes", headers=auth(key), json=body).json()
    for _ in docs:
        work_one()
        processes.reconcile()
    items = client.get(f"/v1/processes/{batch['id']}", headers=auth(key)).json()["items"]
    assert [i["status"] for i in items] == ["succeeded"] * 2
    result = client.get(f"/v1/documents/{docs[0]}/parse", headers=auth(key)).json()
    assert [p["sheet"]["name"] for p in result["pages"]] == ["Sales", "Old"]


def test_an_upload_key_from_before_the_switches_still_names_the_same_upload():
    from lexer_studio.api import _parsing_key
    from lexer_studio.schema import ParseConfig, SpreadsheetConfig

    assert _parsing_key(ParseConfig(mode="agentic")) == {"mode": "agentic"}
    assert _parsing_key(ParseConfig(spreadsheet=SpreadsheetConfig(include_hidden=True))) == {
        "mode": "standard", "spreadsheet": {"include_hidden": True},
    }


def test_a_notebook_refuses_a_spreadsheet_and_keeps_its_settings_as_they_were(client, orgs, monkeypatch):
    from lexer_studio.notebooks.configuration import NotebookConfig

    monkeypatch.setattr(settings, "backup_retention", "none")
    monkeypatch.setattr(settings, "embedding_url", "http://embedding.test")
    key, _ = orgs
    notebook = client.post("/v1/notebooks", headers=auth(key), json={"name": "Books"}).json()
    refused = client.post(
        f"/v1/notebooks/{notebook['id']}/files", headers=auth(key), files={"file": ("a.xlsx", sales())}, data={"path": "a.xlsx"}
    )
    assert refused.status_code == 415 and "Use Parse or Extract" in refused.json()["error"]["message"]
    assert NotebookConfig.read({}).values["parsing"] == {"mode": "standard"}


def test_sheets_have_their_own_time_estimate(client, orgs, session):
    key, _ = orgs
    send(client, key, sales(), parsing={"mode": "agentic"})
    job = session.query(Job).one()
    assert eta.estimates(session, [job]) == {job.id: ("queued", round(eta.DEFAULT_S_PER_PAGE["sheet"]))}
    for _ in range(eta.MIN_PAGES):
        job = Job(id=f"job_{_}", org_id=job.org_id, document_id=job.document_id, kind="parse", status="succeeded", stats={
            "processing": {"page_count": 1, "preparation_s": 0, "passes": [{"stage": "sheet", "elapsed_s": 3}]},
        })
        session.add(job)
    session.commit()
    rates = eta.rates(session).s_per_page
    assert rates["sheet"] == 3 and rates["prep"] == eta.DEFAULT_S_PER_PAGE["prep"]
