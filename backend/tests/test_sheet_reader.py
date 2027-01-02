"""Excel and CSV files as parse results (lexer_studio/sheets/reader.py): shown values, addresses, tables and limits."""

import datetime
import io
import time
import zipfile

import openpyxl
import pytest
from openpyxl.comments import Comment

from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.schema import ParseResponse, SpreadsheetConfig
from lexer_studio.sheets.formats import CellFormat
from lexer_studio.sheets.reader import WorkbookReader
from lexer_studio.sheets.source import CsvSource, ExcelSource, Limit, SheetFile

ACCOUNTING = '_("$"* #,##0.00_);_("$"* \\(#,##0.00\\);_("$"* "-"??_);_(@_)'
SHORT = '[>=1000000]0.0,,"M";[>=1000]0.0,"K";0'


def saved(workbook: openpyxl.Workbook) -> bytes:
    out = io.BytesIO()
    workbook.save(out)
    return out.getvalue()


def workbook(*rows, name: str = "Sales") -> tuple[openpyxl.Workbook, object]:
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = name
    for row in rows:
        sheet.append(row)
    return book, sheet


def read(data, content_type: str = SheetFile.XLSX, **switches) -> ParseResponse:
    data = saved(data) if isinstance(data, openpyxl.Workbook) else data
    return WorkbookReader(SpreadsheetConfig(**switches), document_id="doc_1", job_id="job_1").parse(data, content_type)


def csv(text: str | bytes) -> ParseResponse:
    return read(text.encode() if isinstance(text, str) else text, SheetFile.CSV)


def blocks(response: ParseResponse):
    return response.result.chunks[0].blocks


def table(response: ParseResponse, n: int = 0):
    return [b for b in blocks(response) if b.type == "Table"][n]


def texts(block) -> list[list[str]]:
    grid = [[""] * (max(c.col for c in block.cells) + 1) for _ in range(max(c.row for c in block.cells) + 1)]
    for c in block.cells:
        grid[c.row][c.col] = c.text
    return grid


def address(response: ParseResponse, item) -> str:
    """The first cell that a block or cell covers, as Excel names it."""
    page, box = response.pages[item.bbox.page - 1], item.bbox
    return f"{openpyxl.utils.get_column_letter(round(box.left * page.width) + 1)}{round(box.top * page.height) + 1}"


def raw(sheet: str, **parts: str) -> bytes:
    """A workbook written by hand, for what openpyxl will not write."""
    out = io.BytesIO()
    main = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    links = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    rels = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{}</Relationships>'
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("_rels/.rels", rels.format(f'<Relationship Id="a" Type="{links}/officeDocument" Target="xl/workbook.xml"/>'))
        z.writestr("xl/workbook.xml", parts.get("book") or (
            f'<workbook {main} xmlns:r="{links}"><sheets><sheet name="One" sheetId="1" r:id="b"/></sheets></workbook>'
        ))
        z.writestr("xl/_rels/workbook.xml.rels", rels.format(
            f'<Relationship Id="b" Type="{links}/worksheet" Target="/xl/worksheets/sheet1.xml"/>'
            + (f'<Relationship Id="c" Type="{links}/sharedStrings" Target="sharedStrings.xml"/>' if "strings" in parts else "")
        ))
        z.writestr("xl/worksheets/sheet1.xml", f"{parts.get('head', '')}<worksheet {main}>{sheet}</worksheet>")
        if "strings" in parts:
            z.writestr("xl/sharedStrings.xml", f"<sst {main}>{parts['strings']}</sst>")
    return out.getvalue()


def refused(code: ErrorCode, call, *args, **kwargs) -> str:
    with pytest.raises(ProcessingError) as e:
        call(*args, **kwargs)
    assert e.value.code == code
    return e.value.message


# --- shown values ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("code", "value", "shown"), [
    ("General", "1200.5", "1200.5"), ("General", "0.30000000000000004", "0.3"), ("General", "-5", "-5"),
    ("General", "1E-7", "1E-07"), ("General", "1E+20", "1E+20"), ("General", "123456789012", "123456789012"),
    ('"$"#,##0.00', "1200.5", "$1,200.50"), ('"$"#,##0.00', "-1200.5", "-$1,200.50"), ("0%", "0.25", "25%"),
    ("0.0%", "-0.055", "-5.5%"), (ACCOUNTING, "1200.5", "$1,200.50"), (ACCOUNTING, "-1200.5", "$(1,200.50)"),
    (ACCOUNTING, "0", "$-"), ('#,##0.00\\ "€"', "1234.5", "1,234.50 €"), ("[$€-407]\\ #,##0.00", "1234.5", "€ 1,234.50"),
    ("#,##0;[Red]-#,##0", "-1234", "-1,234"), ("#,##0;[Red](#,##0)", "-1234", "(1,234)"), (SHORT, "2500000", "2.5M"),
    (SHORT, "1500", "1.5K"), (SHORT, "12", "12"), ("000-00-0000", "123456789", "123-45-6789"), ("00000", "42", "00042"),
    ("#", "0", ""), ("#.##", "5", "5"), ("0.00", "1.005", "1.01"), ("0", "-0.3", "0"), ("#,##0.00;;", "-5", ""),
    ("0.00E+00", "9.999", "1.00E+01"), ("##0.0E+0", "12345", "12.3E+3"), ("# ?/?", "1.5", "1.5"), ('0" kg"', "5", "5 kg"),
])
def test_a_number_is_shown_as_its_format_says(code, value, shown):
    assert CellFormat.of(code).show(CellFormat._EXACT.create_decimal(value)) == shown


@pytest.mark.parametrize(("code", "value", "shown"), [
    ("yyyy-mm-dd", "46082", "2026-03-01"), ("mm-dd-yy", "46082", "2026-03-01"), ("dd/mm/yyyy", "46082", "01/03/2026"),
    ("d mmmm yyyy", "46082", "1 March 2026"), ("ddd, mmm d, yy", "46082", "Sun, Mar 1, 26"), ("mmm-yy", "46082", "Mar-26"),
    ("[$-409]d-mmm-yy;@", "46082", "1-Mar-26"), ("h:mm AM/PM", "0.5", "12:00 PM"), ("h:mm AM/PM", "0.0625", "1:30 AM"),
    ("yyyy-mm-dd hh:mm", "46082.604166666664", "2026-03-01 14:30"), ("[h]:mm", "1.25", "30:00"), ("mm:ss", "0.25", "00:00"),
    ("h:mm:ss.000", "0.5000115741", "12:00:01.000"), ("d/m/yyyy", "1", "1/1/1900"), ("d/m/yyyy", "61", "1/3/1900"),
])
def test_a_date_is_shown_as_its_format_says(code, value, shown):
    assert CellFormat.of(code).show(CellFormat._EXACT.create_decimal(value)) == shown


def test_cells_hold_what_excel_shows_of_every_kind_of_value():
    book, sheet = workbook(["What", "Value"])
    for row, (value, code) in enumerate([
        (1200.5, '"$"#,##0.00'), (0.25, "0%"), (datetime.date(2026, 3, 1), "d mmm yyyy"), (datetime.time(14, 30), "h:mm"),
        (datetime.timedelta(hours=30), "[h]:mm"), (True, "General"), ("007", "@"), ("#DIV/0!", "General"), ("a\nb", "General"),
    ], 2):
        sheet.cell(row, 1, f"row {row}")
        sheet.cell(row, 2, value).number_format = code
    assert [row[1] for row in texts(table(read(book)))] == [
        "Value", "$1,200.50", "25%", "1 Mar 2026", "14:30", "30:00", "TRUE", "007", "#DIV/0!", "a\nb",
    ]


def test_a_workbook_that_counts_its_days_from_1904_gives_the_same_date():
    book, sheet = workbook(["Day", "Date"], ["first", datetime.date(2026, 3, 1)])
    book.epoch = openpyxl.utils.datetime.CALENDAR_MAC_1904
    sheet["B2"].number_format = "yyyy-mm-dd"
    assert texts(table(read(book)))[1] == ["first", "2026-03-01"]


def test_texts_written_in_every_way_that_excel_has():
    strings = (
        "<si><t>plain</t></si><si><r><t>two </t></r><r><rPr><b/></rPr><t>runs</t></r><rPh sb='0' eb='1'><t>no</t></rPh></si>"
        "<si><t>a_x000D_b_x0007_</t></si>"
    )
    rows = (
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="s"><v>2</v></c>'
        '<c r="B2" t="inlineStr"><is><t>inline</t></is></c></row><row><c t="str"><f>A1</f><v>result</v></c>'
        '<c t="d"><v>2026-03-01</v></c></row>'
    )
    found = texts(table(read(raw(f"<sheetData>{rows}</sheetData>", strings=strings))))
    assert found == [["plain", "two runs"], ["a\nb", "inline"], ["result", "46082"]]


# --- pages and addresses --------------------------------------------------------------------------------------------


def test_each_sheet_is_a_page_as_wide_and_high_as_its_cells_and_opens_with_its_name():
    book, sheet = workbook(["Region", "Amount"], ["North", 5])
    book.create_sheet("Costs")["D9"] = "far"
    book.create_sheet("Empty")
    response = read(book)
    assert [(p.sheet.name, p.width, p.height, p.text_source) for p in response.pages] == [
        ("Sales", 2, 2, "native"), ("Costs", 4, 9, "native"), ("Empty", 1, 1, "none"),
    ]
    assert [(b.id, b.type, b.content) for b in blocks(response)] == [
        ("p1-b1", "Section Header", "Sales"), ("p1-b2", "Table", "| Region | Amount |\n| --- | --- |\n| North | 5 |"),
        ("p2-b1", "Section Header", "Costs"), ("p2-b2", "Text", "far"), ("p3-b1", "Section Header", "Empty"),
    ]
    assert response.usage.num_pages == 3 and response.status == "succeeded"
    assert ParseResponse.model_validate_json(response.model_dump_json()) == response


def test_every_cells_place_on_the_page_is_its_address_also_far_down():
    book, sheet = workbook()
    placed = {"B3": "a", "C3": "b", "B4": "c", "D4": "d", "B70001": "e", "ZZ70001": "f", "C70000": "g"}
    for where, text in placed.items():
        sheet[where] = text
    response = read(book)
    assert {address(response, c): c.text for b in blocks(response) for c in b.cells or []} == placed


def test_a_merged_cell_covers_its_place_in_the_table_and_no_cell_outside_the_sheet():
    book, sheet = workbook(["Region", "2025", None, "2026", None], [None, "Q1", "Q2", "Q1", "Q2"], ["North", 1, 2, 3, 4])
    for area in ("A1:A2", "B1:C1", "D1:E1", "A3:A9000"):
        sheet.merge_cells(area)
    cells = {c.text: c for c in table(read(book)).cells}
    assert [(cells[t].row_span, cells[t].col_span) for t in ("Region", "2025", "North")] == [(2, 1), (1, 2), (1, 1)]
    assert [c.text for c in table(read(book)).cells if c.is_column_header] == ["Region", "2025", "2026", "Q1", "Q2", "Q1", "Q2"]


# --- tables ---------------------------------------------------------------------------------------------------------


def test_titles_above_a_table_are_texts_and_the_first_row_of_names_is_its_header():
    response = read(workbook(["Sales 2026"], [], ["in dollars"], ["Region", "Jan", "Feb"], ["North", 1, 2], ["Total", 1, 2])[0])
    assert [(b.type, b.content) for b in blocks(response)][1:3] == [("Text", "Sales 2026"), ("Text", "in dollars")]
    assert texts(table(response)) == [["Region", "Jan", "Feb"], ["North", "1", "2"], ["Total", "1", "2"]]
    assert {c.row for c in table(response).cells if c.is_column_header} == {0}


@pytest.mark.parametrize(("first", "header"), [
    (["Region", "Amount"], True), (["Region", "2025"], True), (["Aging", "31-60"], True), (["Item", "1 Jan 2026"], True),
    (["", "Q1"], True), (["North", "$1,200.50"], False), (["North", "25%"], False), (["1 Jan 2026", "Rent"], False),
    (["Name:", "Ann Lee"], False), (["North", "TRUE"], False), (["North", "(5.60)"], False),
])
def test_a_row_of_names_is_a_header_and_a_row_of_values_is_not(first, header):
    found = table(csv("\n".join(";".join(row) for row in [first, ["North", "5"], ["South", "6"]])))
    assert any(c.is_column_header for c in found.cells) == header


def test_a_name_over_some_columns_alone_on_its_row_is_part_of_the_header():
    found = table(read(workbook([None, "2026", None], ["Region", "Jan", "Feb"], ["North", 1, 2])[0]))
    assert [c.text for c in found.cells if c.is_column_header] == ["2026", "Region", "Jan", "Feb"]


def test_empty_rows_and_columns_leave_one_place_empty_whatever_their_number():
    book, sheet = workbook(["Region", "Amount"], [], ["North", 1])
    sheet["A40"], sheet["Z40"] = "South", 2
    assert texts(table(read(book))) == [
        ["Region", "Amount", "", ""], ["North", "1", "", ""], ["", "", "", ""], ["South", "", "", "2"],
    ]
    assert table(read(book)).content.count("\n") == 3  # the text has no empty rows


def test_subtables_are_cut_at_empty_rows_and_columns_only_when_asked():
    book, sheet = workbook(
        ["Sales", None, None, "Staff"], ["Region", "Amount", None, "Name", "City"], ["North", 1, None, "Ann Lee", "Oslo"], [],
        ["Costs"], ["Kind", "Amount"], ["Rent", 9],
    )
    assert len([b for b in blocks(read(book)) if b.type == "Table"]) == 1
    response = read(book, detect_subtables=True)
    assert [(b.type, b.content.split("\n")[0], address(response, b)) for b in blocks(response)][1:] == [
        ("Text", "Sales", "A1"), ("Table", "| Region | Amount |", "A2"), ("Text", "Staff", "D1"),
        ("Table", "| Name | City |", "D2"), ("Text", "Costs", "A5"), ("Table", "| Kind | Amount |", "A6"),
    ]


def test_a_list_with_an_empty_row_after_each_row_stays_whole():
    book, sheet = workbook()
    for n in range(1, 1300, 2):
        sheet.cell(n, 1, f"Item {n}"), sheet.cell(n, 2, n)
    assert [b.type for b in blocks(read(book, detect_subtables=True))] == ["Section Header", "Table"]


def test_a_few_lines_in_one_column_are_texts_and_many_are_a_table():
    assert [b.type for b in blocks(read(workbook(*[[f"Note {n}"] for n in range(5)])[0]))] == ["Section Header", *["Text"] * 5]
    assert [b.type for b in blocks(read(workbook(*[[f"name{n}"] for n in range(50)])[0]))] == ["Section Header", "Table"]


def test_a_table_is_markdown_at_any_length_and_html_with_more_than_four_merged_cells():
    book, sheet = workbook(["Name", "Note"], *[[f"r{n}", "a | b\nc"] for n in range(500)])
    assert table(read(book)).table_format == "markdown"
    assert table(read(book)).content.startswith("| Name | Note |\n| --- | --- |\n| r0 | a \\| b c |\n")
    for n in range(5):
        sheet.merge_cells(start_row=2 + 2 * n, end_row=3 + 2 * n, start_column=1, end_column=1)
    sheet["B4"], sheet["B6"] = "<x> & y", None
    found = table(read(book))
    assert found.table_format == "html" and found.content.startswith(
        '<table><tr><th>Name</th><th>Note</th></tr><tr><td rowspan="2">r0</td><td>a | b c</td></tr><tr><td>a | b c</td></tr>'
        '<tr><td rowspan="2">r2</td><td>&lt;x&gt; &amp; y</td></tr><tr><td>a | b c</td></tr><tr><td rowspan="2">r4</td><td></td></tr>'
    )


# --- hidden, formulas, CSV ------------------------------------------------------------------------------------------


def test_hidden_sheets_rows_and_columns_are_left_out_and_counted_unless_asked_for():
    book, sheet = workbook(["Region", "Secret", "Amount"], ["North", "x", 1], ["South", "y", 2], ["West", "z", 3])
    sheet.row_dimensions[3].hidden = sheet.column_dimensions["B"].hidden = True
    sheet.row_dimensions[900].hidden = True  # past the last cell
    book.create_sheet("Old").sheet_state = "hidden"
    book.create_sheet("Older").sheet_state = "veryHidden"
    response = read(book)
    assert texts(table(response)) == [["Region", "Amount"], ["North", "1"], ["West", "3"]]
    assert [address(response, c) for c in table(response).cells] == ["A1", "C1", "A2", "C2", "A4", "C4"]
    info = response.pages[0].sheet
    assert (info.hidden_rows, info.hidden_columns, response.processing.hidden_sheets) == ([(3, 3)], [(2, 2)], 2)
    response = read(book, include_hidden=True)
    assert len(table(response).cells) == 12 and [p.sheet.name for p in response.pages] == ["Sales", "Old", "Older"]
    assert (response.pages[0].sheet.hidden_rows, response.processing.hidden_sheets) == ([], 0)


def test_a_formula_gives_its_saved_result_and_is_counted_without_one():
    rows = (
        '<row r="1"><c r="A1" t="inlineStr"><is><t>Sum</t></is></c><c r="B1"><f>1+1</f><v>2</v></c></row>'
        '<row r="2"><c r="A2" t="inlineStr"><is><t>New</t></is></c><c r="B2"><f>2+2</f></c></row>'
        '<row r="3"><c r="A3" t="inlineStr"><is><t>Empty</t></is></c><c r="B3" t="str"><f>""</f><v></v></c></row>'
    )
    response = read(raw(f"<sheetData>{rows}</sheetData>"))
    assert [(c.text, address(response, c)) for c in table(response).cells][:2] == [("Sum", "A1"), ("2", "B1")]
    assert response.pages[0].sheet.unsaved_formulas == 1
    book, sheet = workbook(["=1+1"])
    assert "Open it in Excel, save it" in refused(ErrorCode.NO_TEXT, read, book)


@pytest.mark.parametrize("text", [
    "Name,Code\nAnn,007\n", "Name;Code\r\nAnn;007\r\n", "Name\tCode\rAnn\t007", '"Name","Code"\n"Ann","007"',
])
def test_a_csv_file_with_any_separator_keeps_its_values_as_written(text):
    for data in (text.encode(), text.encode("utf-8-sig"), text.encode("utf-16")):
        response = csv(data)
        assert texts(table(response)) == [["Name", "Code"], ["Ann", "007"]]
    assert response.pages[0].sheet.name is None and [b.type for b in blocks(response)] == ["Table"]


def test_a_csv_file_in_the_old_windows_encoding_and_a_value_over_two_lines():
    assert texts(table(csv("Café;€\n\"a\nb\";1".encode("cp1252")))) == [["Café", "€"], ["a\nb", "1"]]


# --- kinds of file and limits ---------------------------------------------------------------------------------------


def test_the_kind_of_file_is_known_from_its_bytes():
    book = saved(workbook(["a", "b"])[0])
    assert SheetFile.type_of(book, "anything.pdf") == SheetFile.XLSX
    macros = io.BytesIO(book)
    with zipfile.ZipFile(macros, "a") as z:
        z.writestr("xl/vbaProject.bin", b"x")
    assert SheetFile.type_of(macros.getvalue(), "a.xlsm") == SheetFile.XLSM
    assert SheetFile.type_of(b"a,b\n1,2", "LIST.CSV") == SheetFile.CSV
    assert SheetFile.type_of(b"a,b\n1,2", "list.txt") is None
    letter = io.BytesIO()
    with zipfile.ZipFile(letter, "w") as z:
        z.writestr("word/document.xml", "<a/>")
    assert SheetFile.type_of(letter.getvalue(), "a.docx") is None
    assert SheetFile.type_of(b"PK\x03\x04 cut short", "a.xlsx") is None


def test_files_that_cannot_be_read_say_what_to_do():
    old = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(600)
    assert "Save it as .xlsx" in refused(ErrorCode.UNSUPPORTED_TYPE, SheetFile.type_of, old, "a.xls")
    locked = old + "EncryptedPackage".encode("utf-16-le")
    assert refused(ErrorCode.ENCRYPTED, SheetFile.type_of, locked, "a.xlsx") == "The file is password-protected."
    assert SheetFile.type_of(old, "a.doc") is None
    binary = io.BytesIO()
    with zipfile.ZipFile(binary, "w") as z:
        z.writestr("xl/workbook.bin", b"x")
    assert ".xlsb" in refused(ErrorCode.UNSUPPORTED_TYPE, SheetFile.type_of, binary.getvalue(), "a.xlsb")
    assert "holds no text" in refused(ErrorCode.UNSUPPORTED_TYPE, SheetFile.type_of, b"a\x00\x01b", "a.csv")


def test_the_number_of_sheets_is_known_without_reading_them():
    book, _ = workbook(["a"])
    book.create_sheet("Two"), book.create_sheet("Three").sheet_state
    book.create_chartsheet("Chart")
    book["Two"].sheet_state = "hidden"
    assert SheetFile.sheet_count(saved(book), SheetFile.XLSX) == 2
    assert SheetFile.sheet_count(b"a,b", SheetFile.CSV) == 1
    assert SheetFile.sheet_count(b"PK\x03\x04", SheetFile.XLSX) is None


def test_empty_and_damaged_files_end_in_a_message():
    assert "no filled cells" in refused(ErrorCode.NO_TEXT, read, workbook()[0])
    assert "no filled cells" in refused(ErrorCode.NO_TEXT, csv, " \n,,\n")
    for sheet in ("<sheetData><row r='1'><c r='A1'", "<sheetData><row r='1'><c r='A1' t='s'><v>7</v></c></row></sheetData>",
                  "<sheetData><row r='2000000'><c r='A2000000'><v>7</v></c></row></sheetData>"):
        assert "damaged" in refused(ErrorCode.CORRUPT, read, raw(sheet))
    assert "damaged" in refused(ErrorCode.CORRUPT, read, b"PK\x03\x04")


def test_a_file_over_a_limit_says_which(monkeypatch):
    monkeypatch.setattr(Limit, "CELLS", 10)
    assert "10 filled cells" in refused(ErrorCode.FILE_TOO_LARGE, read, workbook(*[["a", "b"]] * 6)[0])
    assert "10 filled cells" in refused(ErrorCode.FILE_TOO_LARGE, csv, "a,b\n" * 6)
    monkeypatch.setattr("lexer_studio.sheets.reader.settings.max_pages", 1)
    book, _ = workbook(["a"])
    book.create_sheet("Two")
    assert "2 sheets" in refused(ErrorCode.TOO_MANY_PAGES, read, book)


def _cells(*where: str) -> str:
    return "".join(
        f'<row r="{w.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}"><c r="{w}"><v>1</v></c></row>' for w in where
    )


@pytest.mark.parametrize("data", [
    # cells far apart: a grid of 16,384 by 1,048,576
    lambda: raw(f"<sheetData>{_cells('A1', 'B1', *[f'{openpyxl.utils.get_column_letter(n)}{n}' for n in range(2, 1100)])}</sheetData>"),
    # one merged cell over a million rows, and five hundred of them over each other
    lambda: raw(
        "<sheetData><row r='1'><c r='A1'><v>1</v></c><c r='B1'><v>1</v></c></row>" + _cells("B1048576")
        + "</sheetData><mergeCells><mergeCell ref='A1:A1048576'/></mergeCells>"
    ),
    lambda: raw(
        f"<sheetData>{_cells(*[f'A{n}' for n in range(1, 500)], 'B500', 'A90000')}</sheetData><mergeCells>"
        + "".join(f"<mergeCell ref='A{n}:A90000'/>" for n in range(1, 500)) + "</mergeCells>"
    ),
    lambda: raw("<sheetData/>" + " " * (ExcelSource.MAX_UNPACKED + 1)),  # 200 MB in 200 KB
    lambda: "," * (Limit.PLACES + 1),
], ids=["far apart", "one long merge", "merges over each other", "unpacks to gigabytes", "only separators"])
def test_a_file_made_to_hurt_ends_in_a_message_and_quickly(data):
    data = data()
    started = time.monotonic()
    refused(ErrorCode.FILE_TOO_LARGE, csv if isinstance(data, str) else read, data)
    assert time.monotonic() - started < 10


def test_entities_that_grow_and_outside_files_are_not_read():
    bomb = "<!DOCTYPE x [<!ENTITY a '" + "x" * 9999 + "'>" + "".join(
        f"<!ENTITY {b} '{f'&{a};' * 30}'>" for a, b in ["ab", "bc", "cd", "de"]) + "]>"
    refused(ErrorCode.CORRUPT, read, raw("<sheetData><row><c t='str'><v>&e;</v></c></row></sheetData>", head=bomb))
    outside = "<!DOCTYPE x [<!ENTITY f SYSTEM 'file:///etc/hosts'>]>"
    refused(ErrorCode.CORRUPT, read, raw("<sheetData><row><c t='str'><v>&f;</v></c></row></sheetData>", head=outside))


def test_what_a_sheet_does_not_show_as_cells_is_passed_over():
    book, sheet = workbook(["Region", "Amount"], ["North", 1])
    sheet["A1"].comment = Comment("a comment", "Ann Lee")
    chart = openpyxl.chart.BarChart()
    chart.add_data(openpyxl.chart.Reference(sheet, min_col=2, min_row=1, max_row=2))
    sheet.add_chart(chart, "E5")
    assert "comment" not in read(book).model_dump_json() and len(blocks(read(book))) == 2


def test_the_version_follows_the_switches_and_not_the_mode():
    versions = {
        WorkbookReader.version(SpreadsheetConfig(detect_subtables=a, include_hidden=b)) for a in (0, 1) for b in (0, 1)
    }
    assert len(versions) == 4 and all(len(v) == 32 for v in versions)
    assert CsvSource.decoded(b"\xff\xfea\x00") == "a"
