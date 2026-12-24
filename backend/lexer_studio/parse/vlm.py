"""Read eligible parse regions with the configured VLM and keep the base reading as provenance."""

import io
import json
import math
import re
from contextlib import closing

import httpx
import pypdfium2 as pdfium
from docling.utils.locks import pypdfium2_lock
from docling_core.transforms.serializer.html import HTMLDocSerializer
from docling_core.transforms.serializer.markdown import MarkdownDocSerializer
from docling_core.types.doc import BoundingBox, CoordOrigin, DoclingDocument, TableData
from docling_core.types.doc import TableCell as DoclingCell
from docling_core.utils.settings import settings as docling_settings
from lxml import etree, html
from pydantic_core import from_json
from rapidfuzz.distance import Levenshtein

from lexer_studio.config import settings
from lexer_studio.gpu import models
from lexer_studio.parse import sideways
from lexer_studio.parse.adapter import HIGH_CONFIDENCE, _cells, _table_format
from lexer_studio.schema import (
    BBox,
    Block,
    ChartData,
    EnhanceConfig,
    EnhanceScope,
    ParseResponse,
    VLMReading,
)

AGREE_MIN = 0.8
CONTEXT_TOKENS = 8192
READ_TOKENS_PER_S = 20  # the slowest reply speed measured (docs/m2c-eval.md): how long a read may take
CROP_SCALE = 2
CROP_PADDING = 0.15
SKIP_FIGURES = frozenset({"logo", "icon", "bar_code", "barcode", "qr_code", "qrcode", "signature", "stamp"})
CHARTS = frozenset({"line_chart", "bar_chart", "pie_chart", "scatter_plot", "box_plot"})
MATH = re.compile(r"\\\(.*?\\\)|\$\$.*?\$\$", re.DOTALL)


def _figure_label(block: Block) -> str:
    return re.sub(r"[\s-]+", "_", (block.figure_class or "").strip().casefold())


def _scope(block: Block, config: EnhanceConfig) -> EnhanceScope | None:
    if (
        block.type == "Figure" and _figure_label(block) not in SKIP_FIGURES
        and (config.summarize_figures or (block.confidence == "low" and "figure" in config.correct))
    ):
        return "figure"
    if block.confidence != "low":
        return None
    quality = block.granular_confidence
    if block.type == "Text" and "text" in config.correct and quality.weakest_source == "text":
        return "text"
    if block.type == "Table" and "table" in config.correct and (
        quality.weakest_source == "table" or (quality.weakest_source == "text" and quality.text_source == "ocr")
    ):
        return "table"
    return None


def candidates(result: ParseResponse, config: EnhanceConfig) -> list[Block]:
    return [
        block for chunk in result.result.chunks for block in chunk.blocks
        if block.bbox.width > 0 and block.bbox.height > 0 and _scope(block, config) is not None
    ]


def crop_png(pdf: pdfium.PdfDocument, bbox: BBox) -> bytes:
    """A padded crop in the processed page's display orientation. PDFium's crop applies after rotation."""
    with pypdfium2_lock, closing(pdf.get_page(bbox.page - 1)) as page:
        width, height = page.get_size()
        dx, dy = bbox.width * CROP_PADDING, bbox.height * CROP_PADDING
        cuts = (
            (bbox.left - dx) * width,
            (1 - bbox.top - bbox.height - dy) * height,
            (1 - bbox.left - bbox.width - dx) * width,
            (bbox.top - dy) * height,
        )
        # Round outward so that even a block smaller than a pixel still gets a crop.
        crop = tuple(max(0, math.floor(c * CROP_SCALE)) / CROP_SCALE for c in cuts)
        with closing(page.render(scale=CROP_SCALE, crop=crop)) as bitmap:
            image = bitmap.to_pil().copy()
    data = io.BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


def native_region_text(pdf: pdfium.PdfDocument, bbox: BBox) -> str | None:
    """Read the native characters by position, even if the table is sideways or saved out of order."""
    with pypdfium2_lock, closing(pdf.get_page(bbox.page - 1)) as page:
        width, height = page.get_size()
    box = BoundingBox(
        l=bbox.left * width, t=bbox.top * height, r=(bbox.left + bbox.width) * width,
        b=(bbox.top + bbox.height) * height, coord_origin=CoordOrigin.TOPLEFT,
    )
    groups = [
        (direction, inside) for direction, chars in sideways._page_chars(pdf, bbox.page).items()
        if (inside := sideways._inside(chars, box))
    ]
    # When headings run in a different direction than the body, retain the base table text for comparison.
    if len(groups) != 1:
        return None
    direction, chars = groups[0]
    if sideways._right_to_left(chars):
        return None
    turn = (360 - direction) % 360
    return sideways._text([(sideways._rotate(b, turn, width, height), t) for b, t in chars]) or None


def _chat(
    image_png: bytes, prompt: str, max_tokens: int, timeout_s: float | None, json_schema=None,
    *, allow_truncated: bool = False,
) -> models.Reply | None:
    read_s = max_tokens / READ_TOKENS_PER_S
    try:
        reply = models.chat(image_png, prompt, json_schema=json_schema, max_tokens=max_tokens,
                            timeout_s=read_s if timeout_s is None else min(read_s, timeout_s))
    except httpx.HTTPStatusError as exc:
        if exc.response.is_client_error:  # this crop or prompt is rejected (its shape, its length): leave the block
            return None
        raise
    finish_reasons = ("stop", "length") if allow_truncated else ("stop",)
    if reply.finish_reason not in finish_reasons or reply.prompt_tokens + reply.completion_tokens > CONTEXT_TOKENS:
        return None
    return reply


def _agreement(before: str, after: str) -> float:
    return Levenshtein.normalized_similarity(" ".join(before.casefold().split()), " ".join(after.casefold().split()))


def _record(block: Block, scope: EnhanceScope, before: str, reply: models.Reply, agreement: float | None) -> None:
    logprob = reply.mean_logprob
    if logprob is not None and not math.isfinite(logprob):
        logprob = None
    block.vlm = VLMReading(
        scope=scope, model=settings.vlm_model, revision=settings.vlm_revision, before=before,
        agreement=agreement, mean_logprob=logprob,
    )
    if agreement is not None:
        score = min(math.exp(min(logprob, 0.0)), agreement) if logprob is not None else None
        block.granular_confidence.parse_confidence = score
        block.confidence = "high" if score is not None and score >= HIGH_CONFIDENCE else "low"


def _figure(block: Block, image_png: bytes, config: EnhanceConfig, reference: str | None, timeout_s: float | None) -> bool:
    chart_requested = "figure" in config.correct and _figure_label(block) in CHARTS
    properties = {
        "description": {"type": "string", "maxLength": 600} if config.summarize_figures else {"type": "null"},
        "figure_text": {"type": "string", "maxLength": 768},
        "chart": {"type": "null"},
    }
    prompt = (
        "Read this figure. Transcribe readable labels inside the figure as figure_text, at most 768 characters. "
        "Keep only distinct labels if the figure is dense. Ignore the caption and any text outside the figure."
    )
    if config.summarize_figures:
        prompt += " Describe what it shows in one to three sentences."
    if chart_requested:
        properties["chart"] = {"anyOf": [ChartData.model_json_schema(), {"type": "null"}]}
        prompt += " Extract visible chart data as columns and rows. Use null when the values cannot be read."
    reply = _chat(
        image_png, prompt, 1536, timeout_s, {
            "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False,
        },
        allow_truncated=True,
    )
    if reply is None:
        return False
    try:
        truncated = reply.finish_reason == "length"
        # The model may finish the string fields and spend the remaining tokens on whitespace.
        data = from_json(reply.text, allow_partial=truncated)
        if not isinstance(data, dict):
            return False
        d, t = data.get("description"), data.get("figure_text")
        description = d.strip() if isinstance(d, str) and config.summarize_figures else None
        figure_text = t.strip() if isinstance(t, str) else None
        chart = (
            ChartData.model_validate(data["chart"])
            if chart_requested and not truncated and data.get("chart") is not None else None
        )
    except ValueError:
        return False
    if chart is not None and (not chart.columns or not chart.rows or any(len(r) != len(chart.columns) for r in chart.rows)):
        chart = None
    if (config.summarize_figures and not description) or not (description or figure_text or chart):
        return False

    before = block.content
    if figure_text and " ".join(figure_text.split()).casefold() == " ".join(before.split()).casefold():
        figure_text = None
    reference = block.figure_text or reference
    agreement = _agreement(reference, figure_text) if (
        "figure" in config.correct and block.confidence == "low" and reference and figure_text
    ) else None
    block.description, block.figure_text, block.chart = description, figure_text, chart
    if description:
        block.content = description
    _record(block, "figure", before, reply, agreement)
    return True


def _table_data(markup: str) -> TableData | None:
    """Extract a single occupied grid, discarding all markup except cell coordinates and header roles."""
    try:
        trees = html.fromstring(markup, parser=html.HTMLParser(no_network=True)).xpath("descendant-or-self::table")
    except (etree.ParserError, ValueError):
        return None
    if len(trees) != 1:
        return None
    rows = trees[0].xpath("./tr|./thead/tr|./tbody/tr|./tfoot/tr")
    limit = min(CONTEXT_TOKENS, docling_settings.max_table_cells)
    if not 0 < len(rows) <= limit:
        return None

    cells, occupied, width = [], set(), 0
    for row, tr in enumerate(rows):
        col = 0
        tags = tr.xpath("./td|./th")
        column_headers = tr.getparent().tag == "thead" or all(tag.tag == "th" for tag in tags)
        for tag in tags:
            while (row, col) in occupied:
                col += 1
            try:
                rowspan, colspan = int(tag.get("rowspan", "1")), int(tag.get("colspan", "1"))
            except ValueError:
                return None
            end_row, end_col = row + rowspan, col + colspan
            if not (1 <= rowspan <= len(rows) - row and colspan > 0 and end_col * len(rows) <= limit):
                return None
            slots = {(r, c) for r in range(row, end_row) for c in range(col, end_col)}
            if occupied.intersection(slots):
                return None
            occupied.update(slots)
            width = max(width, end_col)
            scope = tag.get("scope", "").casefold()
            is_col_header = scope in {"col", "colgroup"} or (not scope and column_headers)
            cells.append(DoclingCell(
                start_row_offset_idx=row, end_row_offset_idx=end_row, start_col_offset_idx=col,
                end_col_offset_idx=end_col, row_span=rowspan, col_span=colspan, text=" ".join(tag.text_content().split()),
                column_header=tag.tag == "th" and is_col_header, row_header=tag.tag == "th" and not is_col_header,
            ))
            col = end_col
    if not cells or len(occupied) != width * len(rows):
        return None
    return TableData(num_rows=len(rows), num_cols=width, table_cells=cells)


def read_block(
    block: Block, image_png: bytes, config: EnhanceConfig, *, region_text: str | None = None, timeout_s: float | None = None,
) -> bool:
    """Read and update one eligible block. Transport outages propagate to the attempt's retry path."""
    scope = _scope(block, config)
    if scope is None:
        return False
    if scope == "figure":
        return _figure(block, image_png, config, region_text, timeout_s)

    before = block.content
    if scope == "text":
        prompt = "Transcribe the crop exactly as plain text, with no corrections or explanation."
        reference, tokens = before, 2048
    else:
        prompt = "Read the table in this crop. Return one HTML table with its rows, columns, rowspan and colspan."
        cell_text = " ".join(c.text for c in sorted(block.cells or [], key=lambda c: (c.row, c.col)))
        reference, tokens = region_text or cell_text or before, 3072
    prompt += " Use this existing text only as context for what's printed: " + json.dumps(reference, ensure_ascii=False)
    reply = _chat(image_png, prompt, tokens, timeout_s)
    if reply is None or not reply.text.strip():
        return False
    content = reply.text.strip()
    if scope == "text":
        if MATH.findall(before) != MATH.findall(content):
            return False
        agreement = _agreement(before, content)
        if agreement < AGREE_MIN:
            return False
        # Keep source whitespace and capitalization when the transcription agrees after normalization.
        block.content = before if agreement == 1 else content
    else:
        data = _table_data(content)
        if data is None:
            return False
        agreement = _agreement(reference, " ".join(c.text for c in data.table_cells))
        if not reference.strip() or agreement < AGREE_MIN:
            return False
        doc = DoclingDocument(name="vlm-table")
        table = doc.add_table(data)
        format_ = _table_format(table)
        serializer = MarkdownDocSerializer(doc=doc) if format_ == "markdown" else HTMLDocSerializer(doc=doc)
        content = serializer.serialize(item=table).text
        # The model supplies a table grid, without source page coordinates for individual cells.
        block.cells = _cells(table, 1, 1, block.bbox.page)
        block.table_format, block.content = format_, content
    _record(block, scope, before, reply, agreement)
    return True
