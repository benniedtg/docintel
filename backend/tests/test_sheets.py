"""Tables as spreadsheets (lexer_studio/sheets): joining over pages, sheet names, printed numbers and the Excel files."""

import io
import json
import re
import zipfile

import openpyxl
import pytest

from lexer_studio.auth import create_org
from lexer_studio.db import Extraction, Job, ParseResult, new_id
from lexer_studio.schema import ParseResponse
from lexer_studio.sheets.book import SheetBook
from lexer_studio.sheets.excel import ExcelFile
from lexer_studio.sheets.batch import BatchBook, TooManyCells
from lexer_studio.sheets.extraction import ExtractionBook
from lexer_studio.sheets.names import SheetNames
from lexer_studio.sheets.plain import PlainText
from lexer_studio.sheets.values import NumberReader
from lexer_studio.storage import storage
from tests.conftest import add_document, add_parse, auth
from tests.test_extract_tables import block, merged, parse, tbl
from tests.test_job_result import _page

HEAD = ["Date", "Description", "Amount"]


def as_printed(value: int | float, format_: str) -> str:
    """What a spreadsheet shows for a number, for the formats NumberReader makes."""
    part = format_.split(";")[-1] if value < 0 else format_.split(";")[0]
    literals = re.findall(r'"([^"]*)"|([#,0.%]+)', part)
    size = abs(value) * (100 if any("%" in shape for _, shape in literals) else 1)
    shape = next(shape for _, shape in literals if "0" in shape)
    decimals = len(shape.rstrip("%").partition(".")[2])
    digits = f"{size:{',' if '#,##0' in shape else ''}.{decimals}f}"
    return "".join(literal or (digits + "%" * shape.count("%") if "0" in shape else shape) for literal, shape in literals)


def sheets(*blocks):
    return SheetBook(parse(list(blocks))).sheets


def grid(sheet) -> list[list[str]]:
    rows = [[] for _ in range(max(c.row for c in sheet.cells) + 1)]
    for c in sheet.cells:
        rows[c.row].append(c.text)
    return rows


def opened(data: bytes):
    return openpyxl.load_workbook(io.BytesIO(data))


# --- sheets ---------------------------------------------------------------------------------------------------------


def test_each_table_is_a_sheet_named_after_its_page_and_the_heading_above_it():
    found = sheets(
        tbl("p1-b1", [HEAD, ["1 May", "Rent", "900"]]),
        block("p1-b2", "Section Header", "Cash: in/out  [draft]"),
        block("p1-b3", content="Some text between them."),
        tbl("p1-b4", [HEAD, ["2 May", "Food", "30"]]),
        tbl("p1-b5", [HEAD, ["3 May", "Fuel", "60"]]),
        tbl("p2-b1", [["A", "B"], ["1", "2"]], page=2),
    )
    assert [s.name for s in found] == ["p1 Table", "p1 Cash in out draft", "p1 Cash in out draft (2)", "p2 Table"]
    assert [p.block_id for p in found[1].parts] == ["p1-b4"]


def test_a_text_or_a_table_of_one_column_is_no_sheet_but_a_single_row_is():
    response = parse([
        block("p1-b1", content="Only text."),
        tbl("p1-b2", [["SHIP TO"], ["83 Harbour Drive"]]),
        block("p1-b3", "Table", "not recognized yet"),
    ])
    assert (SheetBook(response).sheets, SheetBook.count(response)) == ([], 0)
    line = parse([tbl("p1-b1", [["Design and layout", "900.00"]], header=0)])
    assert [grid(s) for s in SheetBook(line).sheets] == [[["Design and layout", "900.00"]]]


def test_a_table_over_three_pages_is_one_sheet_with_its_header_once():
    found = sheets(
        tbl("p1-b1", [HEAD, ["1 May", "Rent", "900"]]),
        block("p1-b2", "Footer", "Page 1"),
        block("p2-b1", "Header", "Statement"),
        tbl("p2-b2", [["DATE", "Description ", "Amount"], ["2 May", "Food", "30"], ["3 May", "Fuel", "60"]], page=2),
        tbl("p3-b1", [HEAD, ["4 May", "Books", "20"]], page=3),
        tbl("p3-b2", [HEAD, ["5 May", "Shoes", "70"]], page=3),
    )
    assert len(found) == 2
    assert grid(found[0]) == [HEAD, ["1 May", "Rent", "900"], ["2 May", "Food", "30"], ["3 May", "Fuel", "60"],
                              ["4 May", "Books", "20"]]
    assert [(p.block_id, p.page, p.row) for p in found[0].parts] == [("p1-b1", 1, 0), ("p2-b2", 2, 2), ("p3-b1", 3, 4)]
    assert [c.bbox.page for c in found[0].cells if c.row == 2] == [2, 2, 2]  # a row still knows its place on its page


def test_all_header_rows_that_repeat_are_left_out_once():
    two = [["", "Actual", "Budget"], ["", "$m", "$m"]]
    joined, = sheets(tbl("p1-b1", [*two, ["Wages", "5", "6"]], header=2), tbl("p2-b1", [*two, ["Rent", "1", "2"]], page=2, header=2))
    assert grid(joined) == [*two, ["Wages", "5", "6"], ["Rent", "1", "2"]]


@pytest.mark.parametrize("header", [0, 1])
def test_a_row_of_data_that_both_pages_have_is_kept_twice(header):
    fee = ["", "Account fee", "5"]
    joined, = sheets(tbl("p1-b1", [HEAD, fee, ["1 May", "Rent", "900"]], header=header), tbl("p2-b1", [HEAD, fee], page=2, header=header))
    assert grid(joined) == [HEAD, fee, ["1 May", "Rent", "900"], fee]


@pytest.mark.parametrize("last, following, between", [
    (["Total", "", "900"], [HEAD, ["2 May", "Food", "30"]], None),  # the first is complete
    (["1 May", "Rent", "900"], [["Date", "Payee", "Amount"], ["2 May", "Food", "30"]], None),  # another header
    (["1 May", "Rent", "900"], [["2 May", "Food", "30"]], None),  # no header: it may be anything
    (["1 May", "Rent", "900"], [["Date", "Amount"], ["2 May", "30"]], None),  # other columns
    (["1 May", "Rent", "900"], [HEAD, ["2 May", "Food", "30"]], block("p2-b0", content="Savings account", page=2)),
])
def test_tables_that_may_differ_stay_apart(last, following, between):
    blocks = [tbl("p1-b1", [HEAD, last]), between, tbl("p2-b1", following, page=2)]
    assert len(sheets(*[b for b in blocks if b])) == 2


def test_years_alone_are_no_header_to_join_by():
    years = ["", "2026", "2025"]
    assert len(sheets(tbl("p1-b1", [years, ["Wages", "5", "6"]]), tbl("p2-b1", [years, ["Trade debts", "1", "2"]], page=2))) == 2


def test_a_header_merged_into_rows_that_differ_does_not_join():
    def table(id, unit, page):
        cells = [(0, 0, 2, 1, "Item"), (0, 1, 1, 1, "Value"), (1, 1, 1, 1, unit), (2, 0, 1, 1, "Rent"), (2, 1, 1, 1, "5")]
        return merged(id, cells, header=2, page=page)

    assert len(sheets(table("p1-b1", "$m", 1), table("p2-b1", "tonnes", 2))) == 2
    assert len(sheets(table("p1-b1", "$m", 1), table("p2-b1", "$m", 2))) == 1


def test_sheet_names_fit_excel():
    names = SheetNames()
    long = "p12 Consolidated statement of comprehensive income"
    assert names.add(long) == "p12 Consolidated statement of c"
    assert names.add(long.upper()) == "P12 CONSOLIDATED STATEMENT (2)"  # the same name to Excel
    assert names.add("'?'") == "Sheet"
    assert names.add("history") == "history (2)"  # Excel opens no sheet named History
    assert all(len(n) <= 31 for n in (names.add(long) for _ in range(12)))


def test_a_table_with_another_inside_stays_one_sheet_as_it_was_read():
    table = merged("p1-b1", [
        (0, 0, 1, 1, "Item"), (0, 1, 1, 1, "Price"), (1, 0, 1, 1, "Bolt"), (1, 1, 1, 1, "4.50"),
        (2, 0, 1, 2, "Payables"), (3, 0, 1, 1, "Who"), (3, 1, 1, 1, "2021"), (4, 0, 1, 1, "Staff"), (4, 1, 1, 1, "33"),
    ])
    sheet, = opened(ExcelFile.of_tables(SheetBook(parse([table]))).data()).worksheets
    assert [[c.value for c in row] for row in sheet.iter_rows()] == [
        ["Item", "Price"], ["Bolt", 4.5], ["Payables", None], ["Who", 2021], ["Staff", 33]
    ]
    assert [str(r) for r in sheet.merged_cells.ranges] == ["A3:B3"]


# --- numbers --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, value", [
    ("1,234", 1234), ("0", 0), ("2024", 2024), ("0.50", 0.5), ("1,234,567.891", 1234567.891), ("-5", -5), ("−5.0", -5),
    ("$1,200.50", 1200.5), ("$ 4,459", 4459), ("-$5", -5), ("$-5", -5), ("(1,234)", -1234), ("($1,234)", -1234),
    ("$ (107)", -107), ("12.5%", 0.125), ("7.35 %", 0.0735), ("(5.2%)", -0.052), ("(5.2)%", -0.052), ("(0)", 0),
    ("-0.0%", 0), ("£3", 3), ("999999999999999", 999999999999999),
])
def test_a_printed_number_is_a_number_that_shows_as_printed(text, value):
    number = NumberReader([text, "0.5", "0.5"]).read(text)
    assert number.value == value
    assert as_printed(number.value, number.format) == text


@pytest.mark.parametrize("text", [
    "", "–", "-", "007", "2025-26", "1 May 2026", "126, 2015", "1,23", "12,34,567", "(5", "5)", "1.2.3", "10:30", "5 kg",
    "0412 345 678", "1234567890123456", "=1+1", "$", "$$5", "5%%", "A$5", "1,5", "٣",
])
def test_anything_else_stays_text(text):
    assert NumberReader([text, "0.5", "0.5"]).read(text) is None


def test_the_document_decides_what_a_point_means():
    european = NumberReader(["1.234,56", "12,50", "28.000", "7"])
    assert [european.read(t) for t in ("1.234,56", "28.000", "28,000", "12,50")] == [None] * 4
    assert european.read("7").value == 7
    assert NumberReader(["28.000", "15.000"]).read("28.000") is None  # nothing says which it is
    assert NumberReader(["28.000", "0.5"]).read("28.000").value == 28
    assert NumberReader(["28.000"]).read("28,000").value == 28000


# --- looks ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, plain", [
    (r"\(H^{1}\)", "H¹"), (r"$\Delta$8-THC", "Δ8-THC"), (r"$10^{-10}$", "10⁻¹⁰"), (r"CO$_2$", "CO₂"), (r"EBITDA $^{*}$", "EBITDA*"),
    (r"Note$^{a}$", "Notea"), (r"$\frac{a+b}{c}$", "(a+b)/c"), (r"$90^{\circ}$", "90°"), (r"$\mathbf{5}$", "5"), (r"$\checkmark$", "✓"),
    (r"Rent\nFood", "Rent\nFood"), (r"\(x_{max}\)", "x_max"),
])
def test_math_is_written_in_plain_characters(text, plain):
    assert PlainText().read(text) == plain


@pytest.mark.parametrize("text", [
    "$5 to $10", "$14,600 married, $29,200 joint", "$100 net_sales, $2", r"$\unheardof{5}$", "snake_case^2", r"C:\temp", "plain",
])
def test_prices_and_unknown_commands_stay_as_read(text):
    assert PlainText().read(text) == text


def aligned(rows: list[list[str]]) -> list[str]:
    """Each column's side; the heading and the values must agree."""
    [sheet] = sheets(tbl("p1-b1", rows, lefts=[0.1 * n for n in range(len(rows[0]))]))
    sides = {}
    for c in sheet.cells:
        assert sides.setdefault(c.col, c.align) == c.align
    return list(sides.values())


def test_columns_of_figures_stand_on_the_right():
    head = ["Item", "Amount", "95% CI", "Level", "Code", "Price"]
    rows = [["Iron", "1.234,50", "0.22 (0.12 to 0.32)", "<LOQ", "rs1052501", "USD 40"], ["Zinc", "-", "-0.52*", "0.04", "W75", "$5"],
            ["Lead", ".004", "", "0.1", "HLA-DRB9", "N/A"], ["Tin", "12", "", "trace", "49B", "$6"]]
    assert aligned([head, *rows]) == ["left", "right", "right", "right", "left", "right"]


def test_a_first_column_is_on_the_right_only_when_mostly_figures():
    assert aligned([["Year", "Name"], ["2019", "Ann"], ["2020", "Lee"]]) == ["right", "left"]
    assert aligned([["Rays", "n"], ["8", "54"], ["mean", "62"], ["error", "3"]]) == ["left", "right"]
    [sheet] = sheets(tbl("p1-b1", [["Date", "n"], ["Ann Lee's account", ""], ["01.02.2020", "5"], ["02.02.2020", "6"]], lefts=[0.1, 0.5]))
    assert [c.align for c in sheet.cells if c.col == 0] == ["right", "left", "right", "right"]  # a title between the dates


def test_a_heading_over_several_columns_is_in_their_middle():
    [sheet] = sheets(merged("p1-b1", [(0, 0, 1, 1, "Plan"), (0, 1, 1, 2, "Cost"), (1, 0, 1, 3, "All ages"), (2, 0, 1, 1, "A"), (2, 1, 1, 1, "5"), (2, 2, 1, 1, "6")]))
    assert [c.align for c in sheet.cells] == ["left", "center", "left", "left", "right", "right"]


def labels(*lefts: float):
    """A table whose first column's labels begin at these places."""
    table = tbl("p1-b1", [["Item", "Amount"], *[[f"Label {n}", "5"] for n in range(len(lefts))]], lefts=[0.1, 0.5])
    for c, left in zip([c for c in table.cells if c.col == 0 and c.row], lefts):
        c.bbox.left = left
    return [c.indent for c in sheets(table)[0].cells if c.col == 0 and c.row]


def test_labels_are_set_in_as_on_the_page():
    assert labels(0.1, 0.12, 0.121, 0.14, 0.1, 0.12) == [0, 1, 1, 2, 0, 1]
    assert labels(0.1, 0.101, 0.102, 0.1) == [0, 0, 0, 0]  # a scan's jitter
    assert labels(0.13, 0.1, 0.16, 0.2) == [0, 0, 0, 0]  # a centred column
    assert labels(0.12, 0.1, 0.12, 0.1) == [0, 0, 0, 0]  # the first label is not the one furthest out


def captioned(text: str, top: float, type_: str = "Text") -> str:
    table = tbl("p1-b2", [["A", "B"], ["x", "y"]], lefts=[0.1, 0.5], top=0.3)  # from 0.3 to 0.32
    [sheet] = sheets(block("p1-b0", "Section Header", "Results"), block("p1-b1", type_, text, top=top), table)
    return sheet.name


@pytest.mark.parametrize("text", ["Table 3. Yields", "TABLE IV: Yields", "Tabelle 2 Kosten", "表1 収量", "Table A1 - Yields"])
def test_a_caption_beside_the_table_names_its_sheet(text):
    assert captioned(text, 0.27).startswith(f"p1 {text[:5]}") and captioned(text, 0.33).startswith(f"p1 {text[:5]}")


def test_other_texts_do_not_name_a_sheet():
    assert captioned("Table 3 shows the yields", 0.27) == captioned("Table 3. Yields", 0.1) == captioned("Tablet use", 0.27) == "p1 Results"


def test_a_caption_between_two_tables_goes_to_the_one_under_it():
    first, second = tbl("p1-b1", [["A", "B"], ["x", "y"]], lefts=[0.1, 0.5]), tbl("p1-b3", [["C", "D"], ["x", "y"]], lefts=[0.1, 0.5], top=0.37)
    names = [s.name for s in sheets(first, block("p1-b2", "Text", "Table 2. Costs", top=0.34), second)]
    assert names == ["p1 Table", "p1 Table 2. Costs"]


# --- Excel files ----------------------------------------------------------------------------------------------------


def test_the_excel_file_keeps_numbers_text_headers_and_merged_cells():
    table = merged("p1-b1", [
        (0, 0, 1, 2, "Plan"), (0, 2, 1, 1, "Actual"), (1, 0, 1, 1, "=1+1"), (1, 1, 1, 1, "$1,200.50"), (1, 2, 1, 1, "a\x0bb"),
    ])
    book = opened(ExcelFile.of_tables(SheetBook(parse([block("p1-b0", "Title", "Costs"), table]))).data())
    sheet = book["p1 Costs"]
    assert (sheet["A1"].value, sheet["A1"].font.bold, sheet.freeze_panes) == ("Plan", True, "A2")
    assert [str(r) for r in sheet.merged_cells.ranges] == ["A1:B1"]
    assert (sheet["A2"].value, sheet["A2"].data_type) == ("=1+1", "s")  # a text, never run
    assert (sheet["B2"].value, sheet["B2"].number_format, sheet["B2"].data_type) == (1200.5, '"$"#,##0.00', "n")
    assert sheet["C2"].value == "ab"


def test_merged_cells_that_lie_over_others_lose_nothing():
    table = merged("p1-b1", [(0, 0, 1, 1, "A"), (0, 1, 1, 1, "B"), (1, 0, 1, 2, "wide"), (1, 1, 1, 1, "under")])
    sheet = opened(ExcelFile.of_tables(SheetBook(parse([table]))).data()).worksheets[0]
    assert (sheet["A2"].value, sheet["B2"].value, list(sheet.merged_cells.ranges)) == ("wide", "under", [])


def test_a_merged_cell_ends_before_the_next_cell_it_would_lie_over():
    [sheet] = sheets(merged("p1-b1", [
        (0, 0, 1, 2, "Head"), (1, 0, 4, 1, "cause"), (1, 1, 1, 1, "a"), (2, 1, 1, 1, "b"), (3, 0, 1, 1, "note"), (4, 1, 1, 3, "wide"),
        (3, 2, 2, 1, "tall"),
    ]))
    assert {c.text: (c.row_span, c.col_span) for c in sheet.cells if c.row_span * c.col_span > 1} == {
        "Head": (1, 2), "cause": (2, 1), "wide": (1, 3)}


def test_a_header_cell_merged_into_the_first_row_of_data_still_makes_a_file():
    table = merged("p1-b1", [(0, 0, 2, 1, "Item"), (0, 1, 1, 1, "Value"), (1, 1, 1, 1, "5")])
    sheet = opened(ExcelFile.of_tables(SheetBook(parse([table]))).data()).worksheets[0]
    assert (sheet.freeze_panes, sheet["B2"].value) == ("A2", 5)


def excel(*blocks):
    return opened(ExcelFile.of_tables(SheetBook(parse(list(blocks)))).data()).worksheets[0]


def test_an_excel_sheet_looks_like_the_table():
    table = tbl("p1-b1", [["Item", "Amount"], ["Costs", ""], ["Rent", "$5"], ["Food", "$6"], ["Heat", "$7"]], lefts=[0.1, 0.5])
    for c in table.cells:
        c.bbox.left += 0.02 * (c.col == 0 and c.row > 1)
    sheet = excel(table)
    assert [sheet[f"A{n}"].alignment.indent for n in (2, 3, 4)] == [0, 1, 1]
    assert [sheet[at].alignment.horizontal for at in ("A3", "B1", "B3")] == ["left", "right", "right"]
    assert (sheet["A1"].fill.fgColor.rgb, sheet["A1"].border.left.style, sheet["A2"].fill.fill_type) == ("00EEF1F2", "thin", None)


def test_wide_texts_wrap_and_a_sheet_of_many_columns_fits_a_screen():
    long = "a long remark on this item " * 5
    sheet = excel(tbl("p1-b1", [["Item", "費用計画人員"], [long, "x"]], lefts=[0.1, 0.5]))
    assert (sheet.column_dimensions["A"].width, sheet["A2"].alignment.wrap_text) == (ExcelFile.WIDEST + 2, True)
    assert sheet.column_dimensions["B"].width == 12 + 2 and not sheet["B2"].alignment.wrap_text  # each character takes two
    many = excel(tbl("p1-b1", [["Item"] * 8, [long] * 8], lefts=[0.1 * n for n in range(8)]))
    assert sum(d.width - 2 for d in many.column_dimensions.values()) <= ExcelFile.SCREEN


def test_every_cell_under_a_merged_one_is_in_the_file():
    table = merged("p1-b1", [(0, 0, 1, 1, "A"), (0, 1, 1, 1, "B"), (1, 0, 2, 1, "both"), (1, 1, 1, 1, "x"), (2, 1, 1, 1, "y")])
    data = ExcelFile.of_tables(SheetBook(parse([table]))).data()
    assert b'r="A3"' in zipfile.ZipFile(io.BytesIO(data)).read("xl/worksheets/sheet1.xml")  # a viewer would draw B3 at A3


def test_a_merged_row_is_as_high_as_its_text_needs():
    table = merged("p1-b1", [(0, 0, 1, 1, "A"), (0, 1, 1, 1, "B"), (1, 0, 1, 2, "a long remark on all of this " * 4), (2, 0, 1, 1, "x"), (2, 1, 1, 1, "y")])
    sheet = excel(table)
    assert sheet.row_dimensions[2].height > 3 * 15 and sheet.row_dimensions[3].height is None


def test_an_extraction_is_a_sheet_of_fields_and_one_per_list():
    file = ExtractionBook({
        "invoice_number": "007", "supplier": {"name": "=Ann Lee"}, "total": 12.5, "paid": None, "id": 12345678901234567,
        "line_items": [{"description": "Rent", "price": {"amount": 900}}, {"description": "Food", "note": "late"}],
        "tags": ["a", "b"], "nothing": [],
        "panels": [{"name": "Blood", "results": [{"test": "Iron", "value": 5}]}, {"name": "Urine", "results": []}],
    }).file()
    book = opened(file.data())
    values = {s.title: [[c.value for c in row] for row in s.iter_rows()] for s in book}
    assert values == {
        "Fields": [["Field", "Value"], ["invoice_number", "007"], ["supplier.name", "=Ann Lee"], ["total", 12.5],
                   ["paid", None], ["id", "12345678901234567"]],
        "line_items": [["description", "price.amount", "note"], ["Rent", 900, None], ["Food", None, "late"]],
        "tags": [["value"], ["a"], ["b"]],
        "panels": [["name"], ["Blood"], ["Urine"]],
        "panels.results": [["panels #", "test", "value"], [1, "Iron", 5]],
    }
    assert book["Fields"]["B3"].data_type == "s"
    assert ExtractionBook({}).file() is None and ExtractionBook({"items": []}).file() is None


# --- routes ---------------------------------------------------------------------------------------------------------


@pytest.fixture
def orgs(session):
    """(org_id, API key) of one organization, and the key of another."""
    (org, key), (_, other) = create_org(session, "Org A"), create_org(session, "Org B")
    return org.id, key, other


def published(session, org_id: str, response: ParseResponse, filename: str = "May report.pdf"):
    doc = add_document(session, org_id, filename)
    job = add_parse(session, org_id, doc.id, "succeeded")
    job.feature = "parse"
    response.pages = [_page(1)]
    row = ParseResult(id=new_id("pr"), org_id=org_id, document_id=doc.id, job_id=job.id, attempt=1, status="succeeded",
                      phase="final", storage_prefix=f"test/{new_id('x')}")
    storage.write_bytes(row.result_key, response.model_dump_json().encode())
    session.add(row)
    session.commit()
    return doc, job, row


def test_a_result_with_a_table_gives_sheets_and_a_file(client, session, orgs):
    org_id, key, other = orgs
    _, job, row = published(session, org_id, parse([tbl("p1-b1", [HEAD, ["1 May", "Rent", "900"]])]))
    url = f"/v1/parse_results/{row.id}/spreadsheet"

    sheet, = client.get(url, headers=auth(key)).json()["sheets"]
    assert (sheet["name"], sheet["parts"], len(sheet["cells"])) == (
        "p1 Table", [{"block_id": "p1-b1", "page": 1, "row": 0}], 6)
    file = client.get(f"{url}.xlsx", headers=auth(key))
    assert file.headers["content-type"] == ExcelFile.MEDIA_TYPE
    assert file.headers["content-disposition"] == "attachment; filename*=UTF-8''May%20report.xlsx"
    assert opened(file.content)["p1 Table"]["C2"].value == 900
    assert client.get(f"/v1/jobs/{job.id}/result", headers=auth(key)).json()["job"]["has_table"] is True
    for path in (url, f"{url}.xlsx"):
        assert client.get(path, headers=auth(other)).status_code == 404


def test_a_result_without_a_table_has_no_file(client, session, orgs):
    org_id, key, _ = orgs
    _, job, row = published(session, org_id, parse([block("p1-b1", content="Only text.")]))
    url = f"/v1/parse_results/{row.id}/spreadsheet"
    assert client.get(url, headers=auth(key)).json() == {"sheets": []}
    refused = client.get(f"{url}.xlsx", headers=auth(key))
    assert (refused.status_code, refused.json()["error"]["code"]) == (404, "no_table")
    assert client.get(f"/v1/jobs/{job.id}/result", headers=auth(key)).json()["job"]["has_table"] is False


def test_has_table_is_null_until_there_is_a_result(client, session, orgs):
    org_id, key, _ = orgs
    job = add_parse(session, org_id, add_document(session, org_id).id, "running")
    assert client.get(f"/v1/jobs/{job.id}/result", headers=auth(key)).json()["job"]["has_table"] is None


def test_history_says_which_parses_have_a_table(client, session, orgs):
    org_id, key, _ = orgs
    _, job, _ = published(session, org_id, parse([block("p1-b1")]))
    for stats, expected in ((None, False), ({"blocks": 3}, False), ({"tables": 0}, False), ({"tables": 2}, True)):
        session.get(Job, job.id).stats = stats
        session.commit()
        run, = client.get("/v1/history/parse", headers=auth(key)).json()["runs"]
        assert run["has_table"] is expected


def test_an_extraction_has_a_file_once_it_has_values(client, session, orgs):
    org_id, key, other = orgs
    doc, job, row = published(session, org_id, parse([block("p1-b1")]))
    extraction = Extraction(
        id=new_id("ext"), org_id=org_id, document_id=doc.id, job_id=job.id, parse_result_id=row.id, identity="i",
        status="running", schema={}, schema_hash="h", normalized_schema={}, schema_compiler_version=1, schema_size={}, model="m",
        extractor_version=1,
    )
    session.add(extraction)
    session.commit()
    url = f"/v1/extractions/{extraction.id}/spreadsheet.xlsx"
    assert client.get(url, headers=auth(key)).json()["error"]["code"] == "no_values"

    extraction.storage_prefix = f"test/{new_id('x')}"
    storage.write_bytes(f"{extraction.storage_prefix}/result.json", json.dumps({"result": {"total": 5}}).encode())
    session.commit()
    file = client.get(url, headers=auth(key))
    assert file.headers["content-disposition"] == "attachment; filename*=UTF-8''May%20report-extract.xlsx"
    assert opened(file.content)["Fields"]["B2"].value == 5
    assert client.get(url, headers=auth(other)).status_code == 404


# --- a batch --------------------------------------------------------------------------------------------------------


def item(filename, result=None, *, error=None, status="succeeded", extraction="succeeded", lists=None):
    return {
        "filename": filename, "status": status, "error": error and {"code": "internal", "message": error},
        "result": None if result is None else {"status": extraction, "result": result, "lists": lists or {}},
    }


def rows_of(data: bytes) -> dict[str, list[list]]:
    return {s.title: [[c.value for c in row] for row in s.iter_rows()] for s in opened(data)}


def test_a_batch_is_a_sheet_of_documents_and_one_per_list():
    book = BatchBook()
    book.add(item("a.pdf", error="Unreadable PDF.", status="failed"))
    book.add(item("b.pdf", {"number": "007", "total": 12.5, "lines": [{"name": "Rent", "amount": 10}, {"name": "Food", "amount": 2.5}]}))
    book.add(item("b.pdf", {"number": "008", "total": 1, "lines": [{"name": "Tea", "amount": 1}], "tags": []}))
    book.add(item("c.pdf", {"number": None, "total": None, "lines": []}, extraction="partial", lists={"lines": {"truncated": True}}))
    book.add(item("d.pdf", status="processing", error="No model; trying again."))
    book.add(item(None, status="unavailable"))
    assert rows_of(book.file().data()) == {
        "Files": [
            ["File", "Problem", "number", "total"],
            ["a.pdf", "Unreadable PDF.", None, None],
            ["b.pdf", None, "007", 12.5],
            ["b.pdf (2)", None, "008", 1],
            ["c.pdf", "Some fields could not be read. Not every item of lines was read.", None, None],
            ["d.pdf", "Not finished yet.", None, None],
            ["(deleted)", "The document was deleted.", None, None],
        ],
        "lines": [["File", "name", "amount"], ["b.pdf", "Rent", 10], ["b.pdf", "Food", 2.5], ["b.pdf (2)", "Tea", 1]],
    }


def test_a_batch_keeps_apart_a_field_called_file_and_a_list_called_files():
    book = BatchBook()
    book.add(item("a.pdf", {"File": "F-1", "files": [{"File": "x", "parts": [{"n": 1}]}]}))
    assert rows_of(book.file().data()) == {
        "Files": [["File ", "File"], ["a.pdf", "F-1"]],
        "files (2)": [["File ", "File"], ["a.pdf", "x"]],
        "files.parts": [["File", "files #", "n"], ["a.pdf", 1, 1]],
    }


def test_a_batch_over_the_limit_says_to_use_the_json(monkeypatch):
    monkeypatch.setattr(BatchBook, "MAX_CELLS", 8)
    book = BatchBook()
    book.add(item("a.pdf", {"number": "1", "lines": [{"a": 1, "b": 2}, {"a": 1, "b": 2}]}))
    with pytest.raises(TooManyCells, match="Download the JSON instead"):
        book.add(item("b.pdf", {}))
