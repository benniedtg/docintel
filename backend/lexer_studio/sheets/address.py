"""Where a box on a spreadsheet's page is, as Excel writes it: Sales!C5."""

import re

from openpyxl.utils import get_column_letter

from lexer_studio.schema import ParseResponse


class SheetAddress:
    """The addresses of a parse result's boxes. A page of a sheet is as wide and high as it has columns and rows
    (sheets/reader.py); other pages have no addresses."""

    PLAIN = re.compile(r"[^\W\d]\w*")  # a sheet's name that needs no quotes

    def __init__(self, response: ParseResponse):
        self._pages = {page.page: page for page in response.pages if page.sheet}

    def of(self, box: dict) -> str | None:
        page = self._pages.get(box["page"])
        if page is None:
            return None
        first = self._cell(box["left"] * page.width + 1, box["top"] * page.height + 1)
        last = self._cell((box["left"] + box["width"]) * page.width, (box["top"] + box["height"]) * page.height)
        area = first if first == last else f"{first}:{last}"
        name = page.sheet.name
        if not name:
            return area
        return f"{name}!{area}" if self.PLAIN.fullmatch(name) else "'{}'!{}".format(name.replace("'", "''"), area)

    def add_to(self, fields: dict[str, dict]) -> None:
        """Gives each place that an extraction's values were read from its `address`."""
        if not self._pages:
            return
        for field in fields.values():
            for evidence in field["evidence"]:
                box = (evidence["cell"] or {}).get("bbox") or evidence["bbox"]
                evidence["address"] = self.of(box) if box else None

    @staticmethod
    def _cell(column: float, row: float) -> str:
        return f"{get_column_letter(round(column))}{round(row)}"
