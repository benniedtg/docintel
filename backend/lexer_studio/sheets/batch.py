"""A batch's extractions as one workbook."""

from collections import Counter

from lexer_studio.sheets.excel import ExcelFile
from lexer_studio.sheets.extraction import ExtractionBook, Value
from lexer_studio.sheets.names import SheetNames


class TooManyCells(Exception):
    """Its text is for the user."""

    def __init__(self):
        super().__init__(
            f"This batch has over {BatchBook.MAX_CELLS:,} cells, too many for one Excel file. Download the JSON instead."
        )


class BatchBook:
    """Sheet `Files` has one row per document and one column per field; each list has a sheet with the items of every
    document. The file's name comes first in all of them."""

    MAX_CELLS = 500_000
    WAITING = {"queued", "processing"}

    def __init__(self):
        self._files: list[tuple[str, str, dict[str, Value]]] = []  # name, problem ("" for none), fields
        self._lists: dict[str, list[tuple[str, dict[str, Value]]]] = {}
        self._names: Counter[str] = Counter()
        self._cells = 0

    def add(self, item: dict) -> None:
        """A document, as the batch's JSON export has it. Raises TooManyCells."""
        file, extraction = self._name(item["filename"]), item["result"] or {}
        book = ExtractionBook(extraction.get("result") or {})
        self._files.append((file, self._problem(item, extraction), book.fields))
        self._cells += 1 + len(book.fields)
        for path, rows in book.lists.items():
            if rows:
                self._lists.setdefault(path, []).extend((file, row) for row in rows)
                self._cells += sum(1 + len(row) for row in rows)
        if self._cells > self.MAX_CELLS:
            raise TooManyCells

    def _name(self, filename: str | None) -> str:
        """With a number when the batch has another file of this name, so that the lists' rows tell them apart."""
        name = filename or "(deleted)"
        self._names[name] += 1
        return name if self._names[name] == 1 else f"{name} ({self._names[name]})"

    def _problem(self, item: dict, extraction: dict) -> str:
        """Why a document has no values, or not all of them."""
        if item["status"] in self.WAITING:  # first: one that waits for another try has the error of the last
            return "Not finished yet."
        if item["error"]:
            return item["error"]["message"]
        if item["status"] == "unavailable":
            return "The document was deleted."
        cut = [path for path, record in (extraction.get("lists") or {}).items() if record["truncated"]]
        parts = ["Some fields could not be read."] if extraction.get("status") == "partial" else []
        return " ".join(parts + [f"Not every item of {path} was read." for path in cut])

    def file(self) -> ExcelFile:
        names, file = SheetNames(), ExcelFile()
        rows = [fields for _, _, fields in self._files]
        label, reason = self._label("File", rows), self._label("Problem", rows)
        problems = any(problem for _, problem, _ in self._files)
        file.add(names.add("Files"), ExtractionBook.table([
            {label: name, **({reason: problem or None} if problems else {}), **fields}
            for name, problem, fields in self._files
        ]))
        for path, items in self._lists.items():
            label = self._label("File", [row for _, row in items])
            file.add(names.add(path), ExtractionBook.table([{label: name, **row} for name, row in items]))
        return file

    @staticmethod
    def _label(wanted: str, rows: list[dict[str, Value]]) -> str:
        """A column's name that no field of the schema has: one that looks the same."""
        while any(wanted in row for row in rows):
            wanted += " "
        return wanted
