"""Docling ConversionResult(s) -> ParseResponse"""

import math
from collections import defaultdict
from statistics import mean, median

from docling.datamodel.base_models import Cluster, FailureCategory
from docling.datamodel.document import ConversionResult
from docling_core.transforms.serializer.base import BaseDocSerializer
from docling_core.transforms.serializer.html import HTMLDocSerializer
from docling_core.transforms.serializer.markdown import MarkdownDocSerializer
from docling_core.types.doc.base import BoundingBox
from docling_core.types.doc.common.content_layer import ContentLayer
from docling_core.types.doc.items.node import DocItem
from docling_core.types.doc.labels import DocItemLabel
from docling_core.types.doc.items.picture.picture import PictureItem
from docling_core.types.doc.items.table.table import TableItem

from docintel.errors import ErrorCode, ProcessingError
from docintel.markdown import markdown
from docintel.parse.engine import Run
from docintel.schema import (
    BBox,
    Block,
    BlockType,
    Chunk,
    FullResult,
    GranularConfidence,
    PageError,
    PageInfo,
    PageScores,
    ParseResponse,
    RunError,
    TableCell,
    TableFormat,
    TextSource,
    Usage,
)

# A block is "high" confidence when its weakest signal reaches this. Calibrated in M6 against evals.
HIGH_CONFIDENCE = 0.8
# Tables this small come out as Markdown (readable, few tokens; merged cells flattened); larger ones, or ones with
# more merged cells, as HTML, which keeps every row and column span. Each merged cell counts once.
MARKDOWN_MAX_CELLS = 30
MARKDOWN_MAX_MERGED = 4
# A text line's box height as a multiple of its font size, measured on the fixtures: PDF text boxes span
# ascender to descender (0.92 em); Tesseract boxes hug the glyphs more tightly (~0.78 em).
NATIVE_LINE_EM = 0.92
OCR_LINE_EM = 0.78

_TYPES: dict[DocItemLabel, BlockType] = {
    DocItemLabel.TITLE: "Title",
    DocItemLabel.SECTION_HEADER: "Section Header",
    DocItemLabel.PAGE_HEADER: "Header",
    DocItemLabel.PAGE_FOOTER: "Footer",
    DocItemLabel.TABLE: "Table",
    DocItemLabel.DOCUMENT_INDEX: "Table",
    DocItemLabel.PICTURE: "Figure",
    DocItemLabel.CHART: "Figure",
    DocItemLabel.KEY_VALUE_REGION: "Key Value",
    DocItemLabel.FORM: "Key Value",
    DocItemLabel.LIST_ITEM: "List Item",
    DocItemLabel.CHECKBOX_SELECTED: "Checkbox",
    DocItemLabel.CHECKBOX_UNSELECTED: "Checkbox",
}  # everything else (text, caption, footnote, formula, code, ...) is "Text"


def _score(value: float) -> float | None:
    return None if math.isnan(value) else round(float(value), 3)


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    w = min(a.r, b.r) - max(a.l, b.l)
    h = min(a.b, b.b) - max(a.t, b.t)
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a.r - a.l) * (a.b - a.t) + (b.r - b.l) * (b.b - b.t) - inter)


def _bbox(box: BoundingBox, width: float, height: float, page: int) -> BBox:
    clamp = lambda v: min(max(v, 0.0), 1.0)  # noqa: E731
    left, top = clamp(box.l / width), clamp(box.t / height)
    return BBox(
        left=round(left, 4),
        top=round(top, 4),
        width=round(clamp(box.r / width) - left, 4),
        height=round(clamp(box.b / height) - top, 4),
        page=page,
        original_page=page,
    )


def _table_format(item: TableItem) -> TableFormat:
    cells = item.data.table_cells
    merged = sum(1 for c in cells if c.row_span > 1 or c.col_span > 1)
    return "markdown" if len(cells) <= MARKDOWN_MAX_CELLS and merged <= MARKDOWN_MAX_MERGED else "html"


def _content(
    item: DocItem,
    res: ConversionResult,
    prov_index: int,
    serializers: dict[TableFormat, BaseDocSerializer] | None,
    region: Cluster | None = None,
    tables: bool = True,
) -> str:
    """tables: whether the pass recognized table structure. Without it, a table's content is its region's text."""
    doc = res.document
    if isinstance(item, TableItem) and not tables:
        return " ".join(c.text for c in region.cells if c.text.strip()) if region else ""
    if isinstance(item, TableItem):
        # What item.export_to_markdown / export_to_html(doc=doc) return, without building (and so revalidating
        # the whole document) a new serializer for every table.
        return serializers[_table_format(item)].serialize(item=item).text
    if isinstance(item, PictureItem):
        return item.caption_text(doc)
    text = getattr(item, "text", None)
    if text is None:  # key-value / form regions keep their text in a graph
        graph = getattr(item, "graph", None)
        text = " ".join(c.text for c in graph.cells) if graph else ""
    if len(item.prov) > 1:
        start, end = item.prov[prov_index].charspan
        text = text[start:end]
    if item.label == DocItemLabel.CHECKBOX_SELECTED:
        return f"[x] {text}".strip()
    if item.label == DocItemLabel.CHECKBOX_UNSELECTED:
        return f"[ ] {text}".strip()
    return text


def _cells(item: TableItem, width: float, height: float, page: int) -> list[TableCell]:
    cells = []
    for c in item.data.table_cells:
        box = c.bbox.to_top_left_origin(height) if c.bbox else None
        cells.append(
            TableCell(
                row=c.start_row_offset_idx,
                col=c.start_col_offset_idx,
                row_span=c.row_span,
                col_span=c.col_span,
                text=c.text,
                is_column_header=c.column_header,
                is_row_header=c.row_header,
                bbox=_bbox(box, width, height, page) if box else None,
            )
        )
    return cells


def _elements_by_page(res: ConversionResult) -> dict[int, list]:
    """Layout elements grouped by page, in Docling's order. Docling 2.142 does not record which element a
    document item came from, so blocks are matched to elements on their page by overlap."""
    by_page = defaultdict(list)
    for e in res.assembled.elements if res.assembled else []:
        by_page[e.page_no].append(e)
    return by_page


def _region(candidates: list, box: BoundingBox) -> Cluster | None:
    """The layout region (with its text cells) a block came from, among its page's elements."""
    best = max(candidates, key=lambda e: _iou(e.cluster.bbox, box), default=None)
    return best.cluster if best is not None and _iou(best.cluster.bbox, box) > 0.3 else None


def _parse_confidence(
    res: ConversionResult, page: int, region: Cluster | None, table_check: float | None = None
) -> float | None:
    """Weakest of: layout confidence of the region, OCR confidence of its cells, page native-text score, and for a
    table, the share of its text read in reading order and direction. The first three say a region is what it is
    and that its page's text is legible, not that a table's cells were read right: a sideways table read as if
    upright scores 0.98 on them."""
    if region is None:
        return None
    parts = [region.confidence] + ([table_check] if table_check is not None else [])
    ocr = [c.confidence for c in region.cells if c.from_ocr]
    if ocr:
        parts.append(mean(ocr))
    elif region.cells:
        native = res.confidence.pages[page].parse_score
        if not math.isnan(native):
            parts.append(native)
    return round(min(parts), 3)


def _font_size(region: Cluster | None) -> float | None:
    """Estimated font size in points, from the median text-line height of the region's cells."""
    sizes = [
        c.rect.height / (OCR_LINE_EM if c.from_ocr else NATIVE_LINE_EM) for c in region.cells if c.text.strip()
    ] if region else []
    return round(median(sizes), 1) if sizes else None


def _in_table(item: DocItem, doc) -> bool:
    parent = item.parent
    while parent is not None:
        node = parent.resolve(doc)
        if isinstance(node, TableItem):
            return True
        parent = node.parent
    return False


def _blocks(
    res: ConversionResult, pages: set[int], tables: bool = True, table_checks: dict[str, float] | None = None
) -> list[tuple[int, int, Block]]:
    """Blocks on the given pages, keyed for sorting by (page, layer rank).

    tables: whether the pass recognized table structure. Without it, Docling nests a table's text items in it
    (one cell holding them all); the table block carries that text, so they are not blocks of their own.
    """
    doc = res.document
    elements = _elements_by_page(res)
    serializers: dict[TableFormat, BaseDocSerializer] | None = (
        {"markdown": MarkdownDocSerializer(doc=doc), "html": HTMLDocSerializer(doc=doc)} if doc.tables and tables else None
    )
    out = []
    layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
    for item, _ in doc.iterate_items(included_content_layers=layers):
        if not isinstance(item, DocItem) or (not tables and _in_table(item, doc)):
            continue
        rank = 1
        if item.content_layer == ContentLayer.FURNITURE:
            rank = 0 if item.label == DocItemLabel.PAGE_HEADER else 2
        for k, prov in enumerate(item.prov):
            if prov.page_no not in pages:
                continue
            size = doc.pages[prov.page_no].size
            box = prov.bbox.to_top_left_origin(size.height)
            region = _region(elements[prov.page_no], box)
            conf = _parse_confidence(res, prov.page_no, region, (table_checks or {}).get(item.self_ref))
            block_type = _TYPES.get(item.label, "Text")
            out.append((prov.page_no, rank, Block(
                id="",
                type=block_type,
                content=_content(item, res, k, serializers, region, tables),
                bbox=_bbox(box, size.width, size.height, prov.page_no),
                confidence="high" if conf is not None and conf >= HIGH_CONFIDENCE else "low",
                granular_confidence=GranularConfidence(parse_confidence=conf),
                level=getattr(item, "level", None) if block_type == "Section Header" else None,
                cells=_cells(item, size.width, size.height, prov.page_no) if isinstance(item, TableItem) and tables else None,
                table_format=_table_format(item) if isinstance(item, TableItem) and tables else None,
                font_size=_font_size(region) if block_type not in ("Table", "Figure") else None,
            )))
    return out


def _completed(res: ConversionResult) -> set[int]:
    """Pages Docling finished. It keeps exactly those in res.pages, in whatever order they completed."""
    return {p.page_no for p in res.pages}


def _page_error(run: Run, page: int, kept: Run | None) -> PageError:
    own = [e for e in run.result.errors if e.page_no == page]
    if own:
        code = ErrorCode.TIMEOUT if own[0].category == FailureCategory.TIMEOUT else ErrorCode.PAGE_FAILED
        message = own[0].error_message
    else:  # at most a run-wide error: don't guess a page-specific cause
        code = ErrorCode.INCOMPLETE
        message = (
            f"The page did not finish in the {run.stage} pass over pages {run.first}-{run.last}, "
            "and no page-specific cause was reported. See the document-level errors."
        )
    if kept is not None:
        message += f" Kept the result of the earlier {kept.stage} pass."
    return PageError(code=code, message=message)


def _outcomes(runs: list[Run], n_pages: int) -> tuple[dict[int, Run], dict[int, PageError]]:
    """Each page's source is the last pass that completed it. A page has an error when the last pass that
    tried it did not complete it; content from an earlier pass is kept."""
    done = [(r, _completed(r.result)) for r in runs]
    sources: dict[int, Run] = {}
    errors: dict[int, PageError] = {}
    for page in range(1, n_pages + 1):
        tried = [(r, page in pages) for r, pages in done if page in r.pages]
        finished = [r for r, ok in tried if ok]
        if finished:
            sources[page] = finished[-1]
        last, ok = tried[-1]
        if not ok:
            errors[page] = _page_error(last, page, kept=sources.get(page))
    return sources, errors


def _run_errors(runs: list[Run]) -> list[RunError]:
    """Errors Docling reports without a page number, e.g. its timeout summary for a pass."""
    return [
        RunError(
            code=ErrorCode.TIMEOUT if e.category == FailureCategory.TIMEOUT else ErrorCode.INTERNAL,
            message=e.error_message,
            stage=r.stage,
            pages=[r.first, r.last],
        )
        for r in runs
        for e in r.result.errors
        if e.page_no is None
    ]


def _text_source(res: ConversionResult, page: int, full_page_ocr: bool) -> TextSource:
    if full_page_ocr:
        return "ocr"
    scores = res.confidence.pages.get(page)
    native = scores is not None and not math.isnan(scores.parse_score)
    ocr = scores is not None and not math.isnan(scores.ocr_score)
    if native and ocr:
        return "mixed"
    if native:
        return "native"
    if ocr:
        return "ocr"
    return "none"


def _native_text_score(runs: list[Run], page: int) -> float | None:
    """The score that decided the page's OCR mode: the first run that measured its native text."""
    for r in runs:
        scores = r.result.confidence.pages.get(page)
        if scores is not None and not math.isnan(scores.parse_score):
            return _score(scores.parse_score)
    return None


def build_response(
    runs: list[Run],
    page_sizes: list[tuple[float, float]],
    rotations: list[int],
    *,
    document_id: str,
    job_id: str,
    duration: float,
    phase: str = "final",
) -> ParseResponse:
    """runs: conversion passes in order; a later pass's completed pages replace earlier ones."""
    n_pages = len(page_sizes)
    sources, errors = _outcomes(runs, n_pages)
    run_errors = _run_errors(runs)
    if not sources:
        first = run_errors[0] if run_errors else errors[1]
        raise ProcessingError(ErrorCode(first.code), f"No page could be processed: {first.message}")

    keyed = []
    for run in {id(r): r for r in sources.values()}.values():
        keyed += _blocks(run.result, {p for p, r in sources.items() if r is run}, run.tables, run.table_checks)
    keyed.sort(key=lambda k: (k[0], k[1]))  # stable: keeps reading order within a page
    blocks = [b for _, _, b in keyed]
    counters: dict[int, int] = {}
    for b in blocks:
        counters[b.bbox.page] = counters.get(b.bbox.page, 0) + 1
        b.id = f"p{b.bbox.page}-b{counters[b.bbox.page]}"

    pages = []
    for p in range(1, n_pages + 1):
        run = sources.get(p)
        scores = run.result.confidence.pages.get(p) if run else None
        pages.append(PageInfo(
            page=p,
            width=round(page_sizes[p - 1][0], 2),
            height=round(page_sizes[p - 1][1], 2),
            rotation=rotations[p - 1],
            text_source=_text_source(run.result, p, run.full_page_ocr) if run else "none",
            error=errors.get(p),
            scores=PageScores(
                native_text=_native_text_score(runs, p),
                layout=_score(scores.layout_score) if scores else None,
                ocr=_score(scores.ocr_score) if scores else None,
            ),
        ))

    content = markdown(blocks)
    return ParseResponse(
        job_id=job_id,
        duration=round(duration, 2),
        result=FullResult(chunks=[Chunk(content=content, embed=content, blocks=blocks)]),
        usage=Usage(num_pages=n_pages),
        document_id=document_id,
        status="partial" if errors else "succeeded",
        phase=phase,
        pages=pages,
        errors=run_errors,
    )
