"""An extraction's values as sheets: one of its fields, and one per list."""

from lexer_studio.sheets.excel import ExcelCell, ExcelFile
from lexer_studio.sheets.names import SheetNames
from lexer_studio.sheets.values import NumberReader

Value = str | int | float | bool | None


class ExtractionBook:
    """The verified values (`result`), named as in the schema. A list inside a list has a sheet of its own, whose first
    column counts the items of the outer one."""

    def __init__(self, result: dict):
        self.fields: dict[str, Value] = {}
        self.lists: dict[str, list[dict[str, Value]]] = {}
        self._walk(result, "", self.fields, "", {})

    def _walk(self, node: dict, prefix: str, row: dict[str, Value], path: str, outer: dict[str, Value]) -> None:
        """Puts the values under `node` in `row`, and its lists' items in `lists`. `prefix`: where the node is in its row;
        `path`: the list the row belongs to; `outer`: the numbers of the items it is in."""
        for key, value in node.items():
            name = f"{prefix}{key}"
            if isinstance(value, dict):
                self._walk(value, f"{name}.", row, path, outer)
            elif isinstance(value, list):
                list_path = f"{path}{name}"
                rows = self.lists.setdefault(list_path, [])
                for n, item in enumerate(value, 1):
                    rows.append(item_row := dict(outer))
                    if isinstance(item, dict):
                        self._walk(item, "", item_row, f"{list_path}.", {**outer, f"{list_path} #": n})
                    else:
                        item_row["value"] = item
            else:
                row[name] = value

    def file(self) -> ExcelFile | None:
        """None when there is nothing to write."""
        sheets = {path: self.table(rows) for path, rows in self.lists.items() if any(rows)}
        if self.fields:
            sheets = {"Fields": self.table([{"Field": k, "Value": v} for k, v in self.fields.items()]), **sheets}
        if not sheets:
            return None
        names, file = SheetNames(), ExcelFile()
        for name, cells in sheets.items():
            file.add(names.add(name), cells)
        return file

    @staticmethod
    def table(rows: list[dict[str, Value]]) -> list[ExcelCell]:
        """The rows under a header of all their names, in the order they first appear."""
        columns = list(dict.fromkeys(name for row in rows for name in row))
        cells = [ExcelCell(0, k, name, header=True) for k, name in enumerate(columns)]
        for r, row in enumerate(rows, 1):
            for k, name in enumerate(columns):
                value = row.get(name)
                if isinstance(value, int) and len(str(abs(value))) > NumberReader.MAX_DIGITS:
                    value = str(value)
                cells.append(ExcelCell(r, k, value))
        return cells
