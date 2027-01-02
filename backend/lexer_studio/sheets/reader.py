"""An Excel or CSV file as a parse result: each sheet a page, and each cell's place on the page its address."""

import hashlib
import time
from collections.abc import Callable
from functools import cache
from importlib import metadata
from pathlib import Path

from lexer_studio import eta
from lexer_studio.config import settings
from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.markdown import markdown
from lexer_studio.parse.budget import Deadline
from lexer_studio.schema import (
    BBox, Block, BlockType, Chunk, FullResult, GranularConfidence, PageInfo, PageScores, ParseResponse, PassInfo, Processing,
    SheetInfo, SpreadsheetConfig, TableCell, Usage,
)
from lexer_studio.sheets.regions import Cell, Regions, SheetTable
from lexer_studio.sheets.source import CsvSource, ExcelSource, RawSheet, SheetFile


class WorkbookReader:
    """parse_document (lexer_studio/parse/pipeline.py) for a spreadsheet: the same result, made from the file's own cells
    without a model, and no files in workdir. Raises ProcessingError when nothing can be read.

    A page is as wide and as high as its sheet has columns and rows, so a cell's box, times the page's size, is its address.
    """

    CODE = ("formats.py", "reader.py", "regions.py", "source.py")  # what makes the result

    def __init__(self, config: SpreadsheetConfig, *, document_id: str, job_id: str, mode: str = "standard"):
        """`mode`: the one that was asked for. It changes nothing but the result's own record of it."""
        self.config, self.mode, self.document_id, self.job_id = config, mode, document_id, job_id

    @classmethod
    @cache
    def _code_version(cls) -> str:
        here = Path(__file__).parent
        digest = hashlib.sha256(f"openpyxl={metadata.version('openpyxl')}\0".encode())
        for path in [*(here / name for name in cls.CODE), here.parent / "schema.py", here.parent / "markdown.py"]:
            digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
        return digest.hexdigest()

    @classmethod
    def version(cls, config: SpreadsheetConfig) -> str:
        """What parse_version is to other files (lexer_studio/parse/version.py). The mode is no part of it: a spreadsheet is
        read the same in each, but not with other switches."""
        return hashlib.sha256(f"sheet\0{cls._code_version()}\0{config.model_dump_json()}".encode()).hexdigest()[:32]

    def parse(
        self, data: bytes, content_type: str, *, deadline_for: Callable[[int], Deadline] | None = None,
        on_progress: Callable[[str, list[tuple[str, int]]], None] | None = None,
    ) -> ParseResponse:
        started = time.monotonic()
        try:
            source = CsvSource(data) if content_type == SheetFile.CSV else ExcelSource(data, self.config.include_hidden)
            count = 1 if isinstance(source, CsvSource) else len(source.listed)
            if count > settings.max_pages:
                raise ProcessingError(
                    ErrorCode.TOO_MANY_PAGES, f"The workbook has {count} sheets; the limit is {settings.max_pages}."
                )
            deadline = deadline_for(count) if deadline_for else Deadline(count, started)
            deadline.check("starting")  # a recovery attempt may inherit a spent cap
            if on_progress:
                on_progress("reading", eta.initial_work(count, False, sheet=True))
            sheets = [*source.sheets()]
        except (ProcessingError, MemoryError):
            raise
        except Exception as e:  # a damaged file fails in many ways
            raise ProcessingError(ErrorCode.CORRUPT, "The file is damaged and can't be read as a spreadsheet.") from e
        if not any(sheet.cells for sheet in sheets):
            raise ProcessingError(
                ErrorCode.NO_TEXT,
                "The file holds formulas without their results. Open it in Excel, save it and upload it again."
                if any(sheet.unsaved_formulas for sheet in sheets) else "The file has no filled cells.",
            )
        blocks = [block for page, sheet in enumerate(sheets, 1) for block in self._blocks(page, sheet)]
        content, duration = markdown(blocks), round(time.monotonic() - started, 2)
        return ParseResponse(
            job_id=self.job_id, document_id=self.document_id, duration=duration,
            result=FullResult(chunks=[Chunk(content=content, embed=content, blocks=blocks)]),
            usage=Usage(num_pages=count), status="succeeded",
            pages=[
                PageInfo(
                    page=page, original_page=page, width=max(sheet.columns, 1), height=max(sheet.rows, 1), rotation=0,
                    text_source="native" if sheet.cells else "none",
                    scores=PageScores(native_text=None, layout=None, ocr=None),
                    sheet=SheetInfo(
                        name=sheet.name, hidden_rows=sheet.hidden_rows, hidden_columns=sheet.hidden_columns,
                        unsaved_formulas=sheet.unsaved_formulas,
                    ),
                )
                for page, sheet in enumerate(sheets, 1)
            ],
            processing=Processing(
                mode=self.mode, budget_s=deadline.budget_s, page_count=count, elapsed_s=round(deadline.elapsed(), 2), preparation_s=0,
                spreadsheet=self.config, hidden_sheets=0 if isinstance(source, CsvSource) else source.hidden,
                timeout_stage=None, passes=[PassInfo(
                    stage="sheet", pages=[1, count], full_page_ocr=False, timeout_s=deadline.budget_s, elapsed_s=duration,
                    completed_pages=count, timed_out=False,
                )],
            ),
        )

    def _blocks(self, page: int, sheet: RawSheet) -> list[Block]:
        rows, columns = max(sheet.rows, 1), max(sheet.columns, 1)
        blocks: list[Block] = []

        def box(top: int, left: int, bottom: int, right: int) -> BBox:
            return BBox(
                left=round((left - 1) / columns, 7), top=round((top - 1) / rows, 7),
                width=round((right - left + 1) / columns, 7), height=round((bottom - top + 1) / rows, 7),
                page=page, original_page=page,
            )

        def add(kind: BlockType, content: str, bbox: BBox, **more: object) -> None:
            blocks.append(Block(
                type=kind, content=content, bbox=bbox, confidence="high", id=f"p{page}-b{len(blocks) + 1}",
                granular_confidence=GranularConfidence(parse_confidence=None, text_source="native"), **more,
            ))

        if sheet.name:
            add("Section Header", sheet.name, box(1, 1, rows, columns), level=1)
        for part in Regions(sheet, self.config.detect_subtables):
            if isinstance(part, Cell):
                add("Text", part.text, box(part.row, part.column, part.last_row, part.last_column))
                continue
            cells = part.cells
            add(
                "Table", part.write(), box(
                    cells[0].row, min(c.column for c in cells), max(c.last_row for c in cells), max(c.last_column for c in cells)
                ),
                table_format=part.format, cells=[self._cell(part, c, box) for c in cells],
            )
        return blocks

    @staticmethod
    def _cell(table: SheetTable, cell: Cell, box: Callable[[int, int, int, int], BBox]) -> TableCell:
        row, column, height, width = table.place(cell)
        return TableCell(
            row=row, col=column, row_span=height, col_span=width, text=cell.text, is_row_header=False,
            is_column_header=row < table.header_rows, bbox=box(cell.row, cell.column, cell.last_row, cell.last_column),
        )
