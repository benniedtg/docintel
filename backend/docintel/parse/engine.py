"""Docling conversion: OCR mode chosen per page, plus a native-text quality gate."""

import logging
import re
import time
import warnings
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from itertools import groupby
from pathlib import Path
from typing import Literal

import numpy as np
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import FailureCategory, InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import (
    HeadingHierarchyOptions,
    OcrMode,
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
    TesseractCliOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from docling_core.types.doc import BoundingBox, DocItemLabel

from docintel.config import settings
from docintel.parse.budget import Deadline

log = logging.getLogger(__name__)

# Docling grades a page's native text POOR below 0.5 (garbage glyphs, U+FFFD, /G12/G34 runs).
POOR_TEXT = 0.5

ENGINE_INFO = {"layout": "docling-layout-heron", "table": "tableformer-accurate", "ocr": "tesseract"}
PDF = InputFormat.PDF

Stage = Literal["primary", "tables", "ocr_fallback"]

# A tables pass also covers up to this many table-free pages between two table pages: one longer pass keeps
# Docling's stages busy, where separate short passes each start up and drain on their own.
TABLE_GAP = 2
# Below this many pages a parse takes seconds, and the extra pass that showing text first needs costs more
# than it saves; such documents get their tables in the primary pass.
TEXT_FIRST_MIN_PAGES = 10


@dataclass
class Run:
    """One conversion pass over pages first..last (source page numbers)."""

    result: ConversionResult
    stage: Stage
    full_page_ocr: bool
    first: int
    last: int
    timeout_s: float
    elapsed_s: float
    tables: bool = True  # whether table structure was recognized
    # Per table (self_ref): the share of its text read in reading order and direction (sideways.upright_tables)
    table_checks: dict[str, float] = field(default_factory=dict)

    @property
    def pages(self) -> range:
        return range(self.first, self.last + 1)

    @property
    def timed_out(self) -> bool:
        return any(e.category == FailureCategory.TIMEOUT for e in self.result.errors)


# Text cells with the same text whose edges are all this close (points) are one string drawn twice.
OVERPRINT_PT = 1.0


def _without_overprints(cells: list) -> list:
    """Keep one of each string drawn more than once at the same place.

    Some publishing tools draw text twice, exactly on top of itself (31% of the text lines in one annual
    report). It looks like one line, but Docling would read both and repeat every such heading and label.
    """
    kept, placed = [], defaultdict(list)
    for cell in cells:
        box = cell.rect.to_bounding_box()
        if any(
            max(abs(box.l - b.l), abs(box.t - b.t), abs(box.r - b.r), abs(box.b - b.b)) <= OVERPRINT_PT
            for b in placed[cell.text]
        ):
            continue
        placed[cell.text].append(box)
        kept.append(cell)
    return kept


# Dot leaders: the dots between a contents entry and its page number. Some fonts draw them as glyphs with no
# Unicode mapping, which read as U+FFFD (sometimes after a control character).
_LEADER = r"[\ufffd.·…‥․∙⋯\x00-\x08\x0b\x0c\x0e-\x1f]"
_LEADERS = re.compile(rf"(?:{_LEADER}\s*){{3,}}")
# A line of a table of contents: its entry, three or more leader characters, and a page number (Arabic or Roman).
_CONTENTS_LINE = re.compile(rf"^(?P<entry>.*?\S)\s*(?:{_LEADER}\s*){{3,}}(?P<page>\d+|[ivxlcdm]+)$", re.IGNORECASE)


def _without_leaders(parsed_page) -> bool:
    """Remove dot leaders from the lines of a table of contents, and from those lines' words. Returns whether any
    were removed.

    Only lines shaped like a contents entry are touched: elsewhere a run of U+FFFD is text the PDF cannot map, and
    must keep the page graded POOR so that it is read with OCR.
    """
    lines = []
    for cell in parsed_page.textline_cells:
        match = _CONTENTS_LINE.match(cell.text.strip())
        if match:
            cell.text = f"{match['entry']} {match['page']}"
            lines.append(cell.rect.to_bounding_box())
    if not lines:
        return False
    words = []
    for word in parsed_page.word_cells:
        box = word.rect.to_bounding_box()
        x, y = (box.l + box.r) / 2, (box.t + box.b) / 2
        if any(min(line.l, line.r) <= x <= max(line.l, line.r) and min(line.t, line.b) <= y <= max(line.t, line.b)
               for line in lines):
            word.text = _LEADERS.sub("", word.text).strip()  # leaders run into the page number: "....237"
            if not word.text:
                continue
        words.append(word)
    parsed_page.word_cells = words
    return True


class _CleanPageText:
    """Wraps Docling's page preprocessing. The parsed page it stores is the page backend's cached one, which
    layout, OCR, TableFormer and heading inference all read, so removing overprints and dot leaders here fixes
    them all."""

    def __init__(self, model):
        self.model = model

    def __call__(self, conv_res: ConversionResult, page_batch):
        for page in self.model(conv_res, page_batch):
            if page.parsed_page is not None:
                page.parsed_page.textline_cells = _without_overprints(page.parsed_page.textline_cells)
                page.parsed_page.word_cells = _without_overprints(page.parsed_page.word_cells)
                if _without_leaders(page.parsed_page):
                    # Grade the page again, as Docling's preprocessing did (the 10th percentile of its lines'
                    # scores): leaders read as U+FFFD would have graded it POOR and sent it to full-page OCR.
                    scores = [self.model.rate_text_quality(c.text) for c in page.cells]
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
                        conv_res.confidence.pages[page.page_no].parse_score = float(np.nanquantile(scores, q=0.10))
            yield page


# A text line with at least this share of its height inside a table's box is part of the table.
TABLE_LINE_INSIDE = 0.5
# ...and at least this share of its width.
TABLE_LINE_WITHIN = 0.9
TABLE_LABELS = (DocItemLabel.TABLE, DocItemLabel.DOCUMENT_INDEX)


def _clipped(line: BoundingBox, table: BoundingBox) -> bool:
    """The table's box cuts through this line: at least half of it is inside, and it lies within the table's width."""
    height = line.b - line.t
    width = line.r - line.l
    inside_y = min(line.b, table.b) - max(line.t, table.t)
    inside_x = min(line.r, table.r) - max(line.l, table.l)
    return height > 0 and width > 0 and inside_y >= TABLE_LINE_INSIDE * height and inside_x >= TABLE_LINE_WITHIN * width


def _grow_tables(page) -> None:
    """Grow each table's box to cover the text lines it cuts through. A text region whose lines are all such lines
    joins the table."""
    clusters = page.predictions.layout.clusters
    height = page.size.height
    joined: set[int] = set()
    for table in (c for c in clusters if c.label in TABLE_LABELS):
        box = table.bbox.to_top_left_origin(height)
        boxes = [box] + [b for c in table.cells if _clipped(b := c.rect.to_bounding_box().to_top_left_origin(height), box)]
        for other in clusters:
            if other.label != DocItemLabel.TEXT or other.id in joined or not other.cells:
                continue
            lines = [c.rect.to_bounding_box().to_top_left_origin(height) for c in other.cells]
            if all(_clipped(line, box) for line in lines):
                boxes += lines
                table.cells = table.cells + other.cells
                joined.add(other.id)
        table.bbox = BoundingBox.enclosing_bbox(boxes)
    page.predictions.layout.clusters = [c for c in clusters if c.id not in joined]


class _WholeTableLines:
    """Wraps Docling's layout postprocessing. The layout model's box for a table sometimes ends inside its last (or
    first) line: TableFormer then reads only what is inside the box, so that row is missing from the table and its
    text becomes a block of its own, or is lost when the page is OCR'd. Tables are grown to whole lines here, before
    TableFormer runs."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, conv_res: ConversionResult, page_batch):
        for page in self.model(conv_res, page_batch):
            if page.predictions.layout is not None:
                _grow_tables(page)
            yield page


class _Pipeline(StandardPdfPipeline):
    """The standard PDF pipeline, with its document timeout and table recognition set per conversion, overprinted
    text and dot leaders removed, and table boxes grown to whole lines.

    Docling caches pipelines by their options, so a different timeout on the converter's options would
    load another copy of every model. This pipeline keeps its own copy of the options and takes the
    timeout from `timeout_s`, and whether to recognize table structure from `tables`, when a conversion
    starts. One conversion at a time per process.
    """

    timeout_s: float | None = None
    tables: bool = True  # False: tables come out as regions without structure (TableFormer is skipped)

    def __init__(self, pipeline_options: PdfPipelineOptions):
        super().__init__(pipeline_options.model_copy())
        self.preprocessing_model = _CleanPageText(self.preprocessing_model)
        self.layout_postprocessing_model = _WholeTableLines(self.layout_postprocessing_model)

    def _build_document(self, conv_res: ConversionResult) -> ConversionResult:
        self.pipeline_options.document_timeout = _Pipeline.timeout_s
        self.table_model.enabled = _Pipeline.tables  # Docling's table stage checks this on every batch
        return super()._build_document(conv_res)


@cache
def converter(full_page_ocr: bool) -> DocumentConverter:
    """full_page_ocr: OCR the whole page and ignore native text. Otherwise OCR only regions without native text."""
    options = PdfPipelineOptions(
        do_ocr=True,
        ocr_options=TesseractCliOcrOptions(lang=["eng"], mode=OcrMode.FULL_PAGE if full_page_ocr else OcrMode.DEFAULT),
        do_table_structure=True,
        table_structure_options=TableStructureOptions(mode=TableFormerMode.ACCURATE),
        heading_hierarchy_options=HeadingHierarchyOptions(enabled=True),
        accelerator_options=AcceleratorOptions(device=settings.device, num_threads=settings.worker_threads),
    )
    return DocumentConverter(format_options={PDF: PdfFormatOption(pipeline_cls=_Pipeline, pipeline_options=options)})


def devices() -> dict[str, dict[str, str]]:
    def device(model, attr: str) -> str:
        # Docling has no public device API; these are its internals as of 2.142 (hence the fallback).
        return str(getattr(getattr(model, attr, None), "_device", "unknown"))

    out = {}
    for full_page_ocr in (False, True):
        pipeline = converter(full_page_ocr)._get_pipeline(PDF)
        out["full_page_ocr" if full_page_ocr else "default"] = {
            "layout": device(pipeline.layout_model, "engine"),
            "table_structure": device(pipeline.table_model, "tf_predictor"),
            "ocr": "cpu (tesseract subprocess)",
        }
    return out


def _ranges(pages: list[int]) -> list[tuple[int, int]]:
    """[1, 2, 3, 7] -> [(1, 3), (7, 7)]"""
    out: list[tuple[int, int]] = []
    for p in sorted(pages):
        if out and p == out[-1][1] + 1:
            out[-1] = (out[-1][0], p)
        else:
            out.append((p, p))
    return out


def convert(
    pdf_path: Path,
    native_text: list[bool],
    deadline: Deadline,
    on_text: Callable[[list[Run]], None] | None = None,
) -> list[Run]:
    """Convert every page; returns the passes in order. A later pass's completed pages replace earlier ones.

    Text first, for documents of TEXT_FIRST_MIN_PAGES or more: the primary pass reads pages with native text
    without recognizing table structure, the slow part, and `on_text` gets those passes (to publish a
    preliminary result). A tables pass then redoes the pages that have tables. Image-only pages get full-page
    OCR, with their tables, in the primary pass: there OCR is the slow part, and doing it twice would cost
    more than showing them early gains. Pages with native text keep it (OCR only fills image regions), unless
    Docling grades that text POOR, in which case they are re-run with full-page OCR and tables.
    Each pass's time limit comes from its page count, capped by what is left of the job's deadline.
    """
    runs: list[Run] = []
    text_first = len(native_text) >= TEXT_FIRST_MIN_PAGES

    def run(first: int, last: int, stage: Stage, full_page_ocr: bool, tables: bool = True) -> None:
        timeout = deadline.pass_timeout(last - first + 1)
        _Pipeline.timeout_s, _Pipeline.tables = timeout, tables
        started = time.monotonic()
        result = converter(full_page_ocr).convert(pdf_path, page_range=(first, last), raises_on_error=False)
        runs.append(Run(result, stage, full_page_ocr, first, last, timeout, time.monotonic() - started, tables))

    page = 1
    for has_text, group in groupby(native_text):
        n = len(list(group))
        run(page, page + n - 1, "primary", not has_text, tables=not (has_text and text_first))
        page += n

    poor = {p for r in runs if not r.full_page_ocr for p, s in r.result.confidence.pages.items() if s.parse_score < POOR_TEXT}
    redo = sorted({p for r in runs if not r.tables for p in _table_pages(r.result)} - poor)
    if redo:
        if on_text:
            on_text(list(runs))
        for first, last in _table_ranges(redo, native_text, poor):
            run(first, last, "tables", False)
    for first, last in _ranges(sorted(poor)):
        log.info("Native text unusable on pages %d-%d; re-running with full-page OCR", first, last)
        run(first, last, "ocr_fallback", True)
    return runs


def _table_pages(res: ConversionResult) -> set[int]:
    """Pages with a region whose structure TableFormer would recognize (tables and tables of contents)."""
    return {prov.page_no for table in res.document.tables for prov in table.prov}


def _table_ranges(pages: list[int], native_text: list[bool], poor: set[int]) -> list[tuple[int, int]]:
    """Ranges covering `pages` (sorted), bridging gaps of up to TABLE_GAP pages that a tables pass may redo
    as well: pages with native text that are not re-run for poor text."""
    out: list[tuple[int, int]] = []
    for p in pages:
        if out:
            first, last = out[-1]
            between = range(last + 1, p)
            if len(between) <= TABLE_GAP and all(native_text[q - 1] and q not in poor for q in between):
                out[-1] = (first, p)
                continue
        out.append((p, p))
    return out
