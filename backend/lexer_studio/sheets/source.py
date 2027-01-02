"""Excel and CSV files as sheets of cells, each cell with the text that it shows."""

import csv
import posixpath
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from io import BytesIO, StringIO
from zipfile import BadZipFile, ZipFile

from openpyxl.styles.numbers import BUILTIN_FORMATS
from openpyxl.utils import range_boundaries
from openpyxl.utils.cell import coordinate_to_tuple
from openpyxl.utils.datetime import CALENDAR_MAC_1904, CALENDAR_WINDOWS_1900, to_excel
from openpyxl.utils.escape import unescape

from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.sheets.formats import CellFormat

Range = tuple[int, int]  # first and last, both included


class SheetFile:
    """What kind of spreadsheet an upload is, from its bytes; a CSV file has no mark of its own, so its name says it."""

    XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    XLSM = "application/vnd.ms-excel.sheet.macroEnabled.12"
    CSV = "text/csv"
    TYPES = frozenset({XLSX, XLSM, CSV})
    NOT_FAST = "Fast mode can't read spreadsheets. Choose Standard or Agentic."
    _OLD = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # the container of .xls files, and of every locked Office file
    _PART = b"PK\x01\x02"  # once for each part of a zip file
    _MAX_PARTS = 50_000

    @classmethod
    def type_of(cls, data: bytes, filename: str) -> str | None:
        """None: it is no spreadsheet. Raises ProcessingError, with what to do, for one that can't be read."""
        name = filename.lower()
        if data.startswith(cls._OLD):
            if "EncryptedPackage".encode("utf-16-le") in data:
                raise ProcessingError(ErrorCode.ENCRYPTED, "The file is password-protected.")
            if name.endswith((".xls", ".xlt")):
                raise ProcessingError(
                    ErrorCode.UNSUPPORTED_TYPE, "Old Excel files (.xls) can't be read. Save it as .xlsx and upload that."
                )
            return None
        if data.startswith(b"PK\x03\x04") and data.count(cls._PART) <= cls._MAX_PARTS:
            try:
                parts = ZipFile(BytesIO(data)).namelist()
            except BadZipFile:
                return None
            if "xl/workbook.bin" in parts:
                raise ProcessingError(
                    ErrorCode.UNSUPPORTED_TYPE,
                    "Binary Excel files (.xlsb) can't be read. Save it as .xlsx and upload that.",
                )
            if not any(part.startswith("xl/worksheets/") for part in parts):
                return None
            return cls.XLSM if "xl/vbaProject.bin" in parts else cls.XLSX
        if not name.endswith(".csv"):
            return None
        if CsvSource.decoded(data) is None:
            raise ProcessingError(ErrorCode.UNSUPPORTED_TYPE, "The file is named .csv but holds no text.")
        return cls.CSV

    @classmethod
    def sheet_count(cls, data: bytes, content_type: str) -> int | None:
        """None when the file can't be read: the worker says why when it parses it."""
        try:
            return 1 if content_type == cls.CSV else len(ExcelSource(data).listed)
        except Exception:  # a damaged file fails in many ways
            return None


@dataclass
class RawSheet:
    """Rows and columns are counted from 1, as in Excel. Nothing of what was skipped as hidden is in `cells`."""

    name: str | None  # None: a CSV file's only sheet has none
    cells: dict[tuple[int, int], str] = field(default_factory=dict)  # (row, column): what the cell shows
    merged: list[tuple[int, int, int, int]] = field(default_factory=list)  # first row and column, last row and column
    hidden_rows: list[Range] = field(default_factory=list)
    hidden_columns: list[Range] = field(default_factory=list)
    rows: int = 0  # the last row and column that hold something, hidden or not
    columns: int = 0
    unsaved_formulas: int = 0  # formulas that the file holds no result of

    def used(self, row: int, column: int) -> None:
        self.rows, self.columns = max(self.rows, row), max(self.columns, column)


class Limit:
    """Stops the reading of a file whose result would be too large to show."""

    CELLS = 50_000
    CHARACTERS = 5_000_000
    PLACES = 1_000_000  # in a table, empty ones too: cells far apart make a grid that no one can read

    def __init__(self):
        self._cells = self._characters = 0

    def add(self, text: str) -> str:
        self._cells += 1
        self._characters += len(text)
        if self._cells > self.CELLS:
            raise ProcessingError(
                ErrorCode.FILE_TOO_LARGE, f"The file has more than {self.CELLS:,} filled cells, the most that can be read."
            )
        if self._characters > self.CHARACTERS:
            raise ProcessingError(ErrorCode.FILE_TOO_LARGE, "The file has more text than can be read.")
        return text


class ExcelSource:
    """Reads the sheets of an .xlsx or .xlsm file from its XML parts.

    Only what a sheet shows is read: no macro, picture or link to another file is opened. openpyxl would read more, and gives
    up on the whole file for a fault in a part that Excel passes over.
    """

    MAX_UNPACKED = 200 * 1024 * 1024  # bytes of the parts read: a small file can unpack to gigabytes
    LAST_ROW, LAST_COLUMN = 1_048_576, 16_384  # of any sheet
    _CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

    def __init__(self, data: bytes, include_hidden: bool = False):
        self._zip, self._unpacked, self._include_hidden = ZipFile(BytesIO(data)), 0, include_hidden
        book = next(path for kind, path in self._links("").values() if kind == "officeDocument")
        self._book, self._from_1904 = self._links(book), False
        self.listed: list[tuple[str, str]] = []  # the name and path of each sheet that is read
        self.hidden = 0  # sheets left out
        for kind, element in self._elements(book, "workbookPr", "sheet"):
            if kind == "workbookPr":
                self._from_1904 = self._true(element.get("date1904"))
                continue
            link = next((v for k, v in element.attrib.items() if k.endswith("}id")), "")
            type_, path = self._book.get(link, ("", ""))
            if type_ != "worksheet":  # a sheet that is one chart
                continue
            if element.get("state", "visible") != "visible" and not include_hidden:
                self.hidden += 1
            else:
                self.listed.append((element.get("name", ""), path))
        self._strings: list[str] = []
        self._formats: list[CellFormat] = []

    def sheets(self) -> Iterator[RawSheet]:
        self._strings = [self._text(element) for _, element in self._part("sharedStrings", "si")]
        formats = dict(BUILTIN_FORMATS)
        for kind, element in self._part("styles", "numFmt", "cellXfs"):
            if kind == "numFmt":
                formats[int(element.get("numFmtId"))] = element.get("formatCode", "General")
            else:
                self._formats = [
                    CellFormat.of(formats.get(int(style.get("numFmtId", 0)), "General"), self._from_1904) for style in element
                ]
                break  # the formats after these are of conditional styles
        limit = Limit()
        for name, path in self.listed:
            yield self._sheet(name, path, limit)

    def _sheet(self, name: str, path: str, limit: Limit) -> RawSheet:
        sheet, row = RawSheet(name), 0
        hidden_rows: list[int] = []
        for kind, element in self._elements(path, "col", "row", "mergeCell"):
            if kind == "col":
                if self._hides(element):
                    sheet.hidden_columns.append((int(element.get("min")), int(element.get("max"))))
            elif kind == "mergeCell":
                left, top, right, bottom = range_boundaries(element.get("ref"))
                sheet.merged.append((top, left, bottom, right))
            else:
                row = int(element.get("r", row + 1))
                if self._hides(element):
                    hidden_rows.append(row)
                self._row(sheet, row, element, bool(hidden_rows) and hidden_rows[-1] == row, limit)
        for row in hidden_rows:
            if row > sheet.rows:
                break
            if sheet.hidden_rows and sheet.hidden_rows[-1][1] == row - 1:
                sheet.hidden_rows[-1] = (sheet.hidden_rows[-1][0], row)
            else:
                sheet.hidden_rows.append((row, row))
        sheet.hidden_columns = [(a, min(b, sheet.columns)) for a, b in sorted(sheet.hidden_columns) if a <= sheet.columns]
        return sheet

    def _row(self, sheet: RawSheet, row: int, element: ET.Element, hidden: bool, limit: Limit) -> None:
        column = 0
        for cell in element:
            column = coordinate_to_tuple(cell.get("r"))[1] if cell.get("r") else column + 1
            if row > self.LAST_ROW or column > self.LAST_COLUMN:
                raise ValueError("no such cell")
            if not len(cell):  # a style alone
                continue
            skipped = hidden or any(a <= column <= b for a, b in sheet.hidden_columns)
            value = self._value(cell)
            if value is None:
                sheet.unsaved_formulas += not skipped
                continue
            style = int(cell.get("s", 0))
            shown = (self._formats[style] if style < len(self._formats) else CellFormat.of("General")).show(value)
            if shown:
                sheet.used(row, column)
                if not skipped:
                    sheet.cells[row, column] = limit.add(shown)

    def _value(self, cell: ET.Element) -> str | bool | Decimal | None:
        """The cell's value, a formula's as it was last saved; None: it was never calculated."""
        parts = {self._name(part): part for part in cell}
        kind = cell.get("t", "n")
        if kind == "inlineStr":
            return self._text(parts["is"]) if "is" in parts else ""
        value = (parts["v"].text or "") if "v" in parts else ""
        if not value:
            return None if "f" in parts and kind != "str" else ""
        if kind == "s":
            return self._strings[int(value)]
        if kind == "b":
            return self._true(value)
        try:
            if kind == "d":
                moment = datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
                return Decimal(repr(to_excel(moment, CALENDAR_MAC_1904 if self._from_1904 else CALENDAR_WINDOWS_1900)))
            if kind == "n" and (number := Decimal(value)).is_finite():
                return number
        except (InvalidOperation, ValueError):
            pass
        return self._clean(value)

    @classmethod
    def _text(cls, element: ET.Element) -> str:
        """A text in one piece or several, without the readings that Japanese texts carry beside them."""
        pieces = [part for run in element if cls._name(run) in ("t", "r") for part in ([run] if cls._name(run) == "t" else run)]
        return cls._clean("".join(piece.text or "" for piece in pieces if cls._name(piece) == "t"))

    @classmethod
    def _clean(cls, text: str) -> str:
        if "_x" in text:
            text = unescape(text)
        return cls._CONTROL.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))

    def _hides(self, element: ET.Element) -> bool:
        return not self._include_hidden and self._true(element.get("hidden"))

    @staticmethod
    def _true(value: str | None) -> bool:
        return value in ("1", "true")

    @staticmethod
    def _name(element: ET.Element) -> str:
        """Without its namespace: Excel writes either of two, the older one and that of the strict standard."""
        return element.tag.rpartition("}")[2]

    def _links(self, path: str) -> dict[str, tuple[str, str]]:
        """What a part links to inside the file, by the link's id: the kind of part and its path."""
        folder, name = posixpath.split(path)
        return {
            link.get("Id", ""): (
                link.get("Type", "").rpartition("/")[2],
                posixpath.normpath(posixpath.join("/", folder, link.get("Target", ""))).lstrip("/"),
            )
            for _, link in self._elements(posixpath.join(folder, "_rels", f"{name}.rels"), "Relationship")
            if link.get("TargetMode") != "External"
        }

    def _part(self, kind: str, *names: str) -> Iterator[tuple[str, ET.Element]]:
        """The elements of a part that a workbook may be without."""
        for type_, path in self._book.values():
            if type_ == kind:
                yield from self._elements(path, *names)

    def _elements(self, path: str, *names: str) -> Iterator[tuple[str, ET.Element]]:
        """The part's elements of these names, each forgotten once it has been used."""
        part = self._zip.getinfo(path)
        self._unpacked += part.file_size  # no more than this is unpacked, whatever the part really holds
        if self._unpacked > self.MAX_UNPACKED:
            raise ProcessingError(
                ErrorCode.FILE_TOO_LARGE, f"The workbook unpacks to more than {self.MAX_UNPACKED >> 20} MB."
            )
        with self._zip.open(part) as source:
            for _, element in ET.iterparse(source):
                if (name := self._name(element)) in names:
                    yield name, element
                    element.clear()


class CsvSource:
    """Reads a CSV file's only sheet. Its values are texts and stay as they are written: 007 is no 7."""

    _SEPARATORS = ",;\t|"
    _SAMPLE = 50  # rows that tell the separator

    def __init__(self, data: bytes):
        self._data = data

    @staticmethod
    def decoded(data: bytes) -> str | None:
        """None when it is no text."""
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            encodings = ["utf-16"]
        else:
            encodings = ["utf-8-sig", "cp1252", "latin-1"]  # the last reads anything
        for encoding in encodings:
            try:
                text = data.decode(encoding)
            except UnicodeDecodeError:
                continue
            return None if "\x00" in text else text
        return None

    def sheets(self) -> Iterator[RawSheet]:
        text = self.decoded(self._data)
        if text is None:
            raise ValueError("not a text")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        separator = self._separator(text)
        if text.count(separator) > Limit.PLACES:
            raise ProcessingError(ErrorCode.FILE_TOO_LARGE, "The file has more columns and rows than can be read.")
        sheet, limit = RawSheet(None), Limit()
        for r, row in enumerate(self._rows(text, separator), 1):
            for k, value in enumerate(row, 1):
                if shown := ExcelSource._CONTROL.sub("", value).strip():
                    sheet.used(r, k)
                    sheet.cells[r, k] = limit.add(shown)
        yield sheet

    @staticmethod
    def _rows(text: str, separator: str) -> Iterable[list[str]]:
        return csv.reader(StringIO(text, newline=""), delimiter=separator)

    @classmethod
    def _separator(cls, text: str) -> str:
        """The one that cuts most of the first rows into the same number of values, more than one."""
        def agreement(separator: str) -> tuple[int, int]:
            try:
                widths = [len(row) for _, row in zip(range(cls._SAMPLE), cls._rows(text, separator)) if len(row) > 1]
            except csv.Error:  # a value too long to be one: the file has another separator
                return 0, 0
            most = max(widths, key=lambda width: (widths.count(width), width), default=0)
            return widths.count(most), most

        return max(cls._SEPARATORS, key=agreement)
