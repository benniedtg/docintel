"""Extract, Split and the search entries on spreadsheets."""

import json
import threading

import pytest

from lexer_studio.extract import job as extract_job
from lexer_studio.extract.schema import compile_schema
from lexer_studio.extract.tables import logical_tables
from lexer_studio.retrieval import chunking
from lexer_studio.schema import SpreadsheetConfig
from lexer_studio.sheets.address import SheetAddress
from lexer_studio.sheets.reader import WorkbookReader
from lexer_studio.sheets.source import SheetFile
from lexer_studio.storage import storage
from tests.conftest import add_document, auth
from tests.test_extract_job import add_extraction, claim, row_of, store_result
from tests.test_extract_run import reply_for
from tests.test_sheet_reader import saved, workbook
from tests.test_split_api import CATEGORIES


def read(data: bytes, content_type: str = SheetFile.XLSX, mode: str = "standard", **switches):
    return WorkbookReader(SpreadsheetConfig(**switches), document_id="d", job_id="j", mode=mode).parse(data, content_type)


def sales(rows: int = 6) -> bytes:
    """Invoices from C5 on, under a title and with a hidden row between them; the total on a sheet of its own."""
    book, sheet = workbook(["Sales of March"], [])
    for column, name in zip("CDE", ("Invoice", "Customer", "Amount")):
        sheet[f"{column}4"] = name
    for n in range(rows):
        for column, value in zip("CDE", (f"INV-{n + 1:03}", f"Customer {n + 1}", 100.5 * (n + 1))):
            sheet[f"{column}{n + 5}"] = value
    sheet.row_dimensions[7].hidden = True
    summary = book.create_sheet("The year's sum")
    summary["B2"], summary["C2"] = "Total", 2110.5
    return saved(book)


LISTED = compile_schema({"type": "object", "properties": {
    "total": {"type": "number", "description": "The sum of the year."},
    "invoices": {"type": "array", "description": "Every invoice.", "items": {"type": "object", "properties": {
        "number": {"type": "string"}, "customer": {"type": "string"}, "amount": {"type": "number"},
    }}},
}})


@pytest.mark.parametrize("mode", ["standard", "agentic"])
def test_every_value_that_extract_reads_has_its_cells_address(session, org, model_server, mode):
    response = read(sales(), mode=mode)
    menu = [t.id for t in logical_tables(response)]

    def reply(body):
        asked = body["structured_outputs"]["json"]["properties"]
        if "tables" in asked:
            return json.dumps({"tables": [{"table": menu[0], "columns": {"number": 0, "customer": 1, "amount": 2}}]})
        block = next(b for c in response.result.chunks for b in c.blocks if "2110.5" in b.content)
        return reply_for(body, {"total": (f"{block.id}.r0" if block.cells else block.id, "Total", 2110.5)})

    model_server.reply = reply
    doc = add_document(session, org[0], "sales.xlsx")
    doc.content_type = SheetFile.XLSX
    session.commit()
    result = store_result(session, doc.org_id, doc.id, response)
    row, _ = add_extraction(session, doc.org_id, doc.id, LISTED, parse_result_id=result.id)
    extract_job.process(claim(session), threading.Event())

    done = row_of(session, row)
    assert done.status == "succeeded"
    fields = json.loads(storage.read_bytes(f"{done.storage_prefix}/result.json"))["fields"]
    found = {path: (f["value"], [e["address"] for e in f["evidence"]]) for path, f in fields.items()}
    shown = [(n, row) for n, row in zip((1, 2, 4, 5, 6), (5, 6, 8, 9, 10))]  # row 7 is hidden
    assert found == {"total": (2110.5, ["'The year''s sum'!C2"])} | {
        path: value for i, (n, row) in enumerate(shown) for path, value in {
            f"invoices[{i}].number": (f"INV-{n:03}", [f"Sales!C{row}"]),
            f"invoices[{i}].customer": (f"Customer {n}", [f"Sales!D{row}"]),
            f"invoices[{i}].amount": (100.5 * n, [f"Sales!E{row}"]),
        }.items()
    }


def test_tables_of_different_sheets_are_not_one_list():
    book, _ = workbook(["Kind", "Cost"], ["Rent", 1])
    for month in ("February", "March"):  # the same table twice, and it ends where the page does
        sheet = book.create_sheet(month)
        sheet.append(["Kind", "Cost"])
        sheet.append(["Rent", 1])
    tables = logical_tables(read(saved(book)))
    assert [(t.parts, t.repeats) for t in tables] == [(("p1-b2",), ()), (("p2-b2",), ()), (("p3-b2",), ())]


def test_addresses_are_written_as_in_excel():
    response = read(b"Name,Code\nAnn,007\n", SheetFile.CSV)
    table = response.result.chunks[0].blocks[0]
    address = SheetAddress(response)
    assert address.of(table.cells[3].bbox.model_dump()) == "B2"
    assert address.of(table.bbox.model_dump()) == "A1:B2"
    assert address.of({**table.bbox.model_dump(), "page": 9}) is None


def test_a_table_over_a_thousand_rows_has_no_entry_for_each_row():
    def kinds(rows: int) -> dict[str, int]:
        found = chunking.entries(read(("A,B\n" + "x,1\n" * rows).encode(), SheetFile.CSV))
        return {kind: sum(e.kind == kind for e in found) for kind in ("chunk", "table_row")}

    assert kinds(1000)["table_row"] == 1000
    long = kinds(1001)
    assert long["table_row"] == 0 and long["chunk"] > 5


def test_a_long_html_sheet_keeps_its_columns_in_every_part():
    book, sheet = workbook(["Kind", "Note", "Cost"])
    for n in range(60):
        sheet.append([f"Kind number {n}", None, n])
    for row in range(2, 13, 2):
        sheet.merge_cells(f"C{row}:C{row + 1}")
    response = read(saved(book))
    assert response.result.chunks[0].blocks[1].table_format == "html"
    parts = [e.content for e in chunking.entries(response) if e.kind == "chunk"]
    assert len(parts) > 2
    assert "<tr><td>Kind number 40</td><td></td><td>40</td></tr>" in "".join(parts)


def test_split_refuses_a_spreadsheet(client, orgs, monkeypatch):
    from lexer_studio.config import settings

    monkeypatch.setattr(settings, "split_url", "http://split")
    key, _ = orgs
    doc = client.post("/v1/documents", headers=auth(key), files={"file": ("a.xlsx", sales())}).json()["document"]
    refused = client.post("/v1/split", headers=auth(key), json={"document_id": doc["id"], "categories": CATEGORIES})
    assert (refused.status_code, refused.json()["error"]["message"]) == (422, "Split reads PDFs only.")
