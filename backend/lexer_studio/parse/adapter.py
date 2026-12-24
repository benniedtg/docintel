"""Docling ConversionResult(s) -> ParseResponse"""

import math
import re
from collections import defaultdict
from statistics import mean, median
from typing import Literal

from docling.datamodel.base_models import Cluster, FailureCategory
from docling.datamodel.document import ConversionResult
from docling.models.stages.heading_hierarchy.heading_hierarchy_model import HeadingHierarchyModel
from docling.utils.pdf_outline import _PdfOutlineItem
from docling_core.transforms.serializer.base import BaseDocSerializer
from docling_core.transforms.serializer.html import HTMLDocSerializer
from docling_core.transforms.serializer.markdown import MarkdownDocSerializer
from docling_core.types.doc.base import BoundingBox
from docling_core.types.doc.common.content_layer import ContentLayer
from docling_core.types.doc.document import DoclingDocument, SectionHeaderItem
from docling_core.types.doc.items.group import GroupItem
from docling_core.types.doc.items.node import DocItem
from docling_core.types.doc.labels import DocItemLabel, GroupLabel
from docling_core.types.doc.items.picture.picture import PictureItem
from docling_core.types.doc.items.table.table import TableItem

from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.markdown import markdown
from lexer_studio.parse.engine import HEADINGS, Run
from lexer_studio.schema import (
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
# ascender to descender (0.92 em); RapidOCR's line boxes are padded well beyond the glyphs (~1.44 em), and its
# detector does not tell apart sizes within about 1.5 pt of each other.
NATIVE_LINE_EM = 0.92
OCR_LINE_EM = 1.44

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

# Docling renames every title a section header. The document's title is the first page's section header that the
# layout model scored highest as a title, among regions it called one: this overlap with a title region.
TITLE_OVERLAP = 0.5
# Checkbox characters in a PDF's own text, and whether each is ticked. A line of text, a list item or a heading (a
# statement in bold) holding one is a checkbox, whatever the layout model called it.
BOXES = {"☒": True, "☑": True, "☐": False}
# In a form region (Docling's form_area), a text line pairing a label with a value is a key-value:
# "Registry File Number: 000-12345", "For the fiscal year ended March 31, 2026". English labels: at most
# KEY_WORDS words, not a sentence; then a colon and a value of at most VALUE_WORDS words, or a date.
KEY_WORDS = 10
VALUE_WORDS = 12
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
_DATE = rf"(?:{_MONTH} \d{{1,2}},? \d{{4}}|\d{{1,2}} {_MONTH},? \d{{4}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}|\d{{4}}-\d{{2}}-\d{{2}})"
_COLON_PAIR = re.compile(r"(?P<key>[^:]+):\s+(?P<value>\S.*)")
_DATED = re.compile(rf"(?P<key>.+?)\s+(?P<value>{_DATE})\.?")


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
) -> str:
    """A block's text: a table serialized (markdown or HTML), a figure's caption, otherwise the item's own text."""
    doc = res.document
    if isinstance(item, TableItem):
        # What item.export_to_markdown / export_to_html(doc=doc) return, without building (and so revalidating
        # the whole document) a new serializer for every table.
        return serializers[_table_format(item)].serialize(item=item).text
    if isinstance(item, PictureItem):
        return item.caption_text(doc)
    text = getattr(item, "text", None)
    if item.label == DocItemLabel.FORMULA:
        # The formula model's LaTeX (engine.py), as display math. Docling leaves the text empty when the model gives
        # nothing, and keeps the characters it read in orig: those then, as for a formula split over regions, whose
        # character spans are orig's (docs/symbol-benchmark.md).
        if text and len(item.prov) == 1:
            return f"$${well_formed_latex(compact_latex(text))}$$"
        text = item.orig
    if text is None:  # key-value / form regions keep their text in a graph
        graph = getattr(item, "graph", None)
        text = " ".join(c.text for c in graph.cells) if graph else ""
    if len(item.prov) > 1:
        start, end = item.prov[prov_index].charspan
        text = text[start:end]
    # A checkbox's state: its own characters when the text has them (a line may hold several: "Yes ☐ No ☒"),
    # otherwise the layout model's label.
    if item.label == DocItemLabel.CHECKBOX_SELECTED and not _has_box(text):
        return f"[x] {text}".strip()
    if item.label == DocItemLabel.CHECKBOX_UNSELECTED and not _has_box(text):
        return f"[ ] {text}".strip()
    return text


# Text groups, whose spaces are printed; and LaTeX tokens: control words, control symbols ("\ ", "\\"), whitespace,
# one character.
_TEXT_GROUP = re.compile(r"(\\(?:text|textrm|textit|textbf|textsf|texttt|mbox))\s*(\{[^{}]*\})")
_LATEX_TOKEN = re.compile(r"\\[A-Za-z]+|\\.|\s+|.", re.S)
_CONTROL_WORD = re.compile(r"\\[A-Za-z]+")


def compact_latex(latex: str) -> str:
    """The formula model writes a space between every token ("M u l t i H e a d ( Q , K )", "h e a d _ { 1 }"). Math
    mode ignores them, so they change nothing rendered; read raw, or searched, they get in the way. Removed, except
    inside text groups ("\\text{where head}") and between a control word and a letter ("\\alpha x")."""
    out: list[str] = []
    for k, part in enumerate(_TEXT_GROUP.split(latex)):
        if k % 3:  # a text group's command, then its braced text: kept as they are
            out.append(part)
            continue
        space = False
        for token in _LATEX_TOKEN.findall(part):
            if token.isspace():
                space = True
                continue
            if space and out and _CONTROL_WORD.fullmatch(out[-1]) and token[0].isalpha():
                out.append(" ")
            out.append(token)
            space = False
    return "".join(out)


_ENVIRONMENT = re.compile(r"\\(begin|end)\{[^{}]*\}")


def well_formed_latex(latex: str) -> str:
    """The formula model's LaTeX made into a formula a renderer takes, by rules that hold for any formula (on 362
    formulas from 12 arXiv papers, KaTeX rejected 94 as the model wrote them, docs/symbol-benchmark.md):
    - An unmatched closing brace is dropped; groups and \\left delimiters left open (the model stopped early) are
      closed at the end, with \\right. (no delimiter).
    - A \\left ... \\right pair around a row break (the model's cases and piecewise definitions) loses \\left and
      \\right and keeps its plain delimiters: a delimiter cannot stretch across rows.
    - Rows (&, \\\\) outside every group and environment, as the model writes a multi-line equation, go into an
      `aligned` environment (`gathered` when nothing is aligned): bare, they are not a formula."""
    tokens, depth, lefts = [], 0, 0
    for token in _LATEX_TOKEN.findall(latex):
        if token == "}" and depth == 0:
            continue
        depth += (token == "{") - (token == "}")
        lefts += (token == "\\left") - (token == "\\right")
        tokens.append(token)
    tokens += ["\\right", "."] * max(lefts, 0) + ["}"] * depth
    latex = "".join(_unstretched(tokens))
    rows = _top_level_rows(latex)
    if rows:
        env = "aligned" if "&" in rows else "gathered"
        latex = f"\\begin{{{env}}}{latex}\\end{{{env}}}"
    return latex


def _unstretched(tokens: list[str]) -> list[str]:
    """Tokens without the \\left/\\right of pairs that hold a row break (& or \\\\) of their own environment level;
    a "." delimiter (none) goes with them."""
    opened: list[tuple[int, int, list[bool]]] = []  # each open \left: its token index, environment level, broken
    plain: set[int] = set()
    level = 0
    for k, token in enumerate(tokens):
        if token in ("\\begin", "\\end"):
            level += 1 if token == "\\begin" else -1
        elif token == "\\left":
            opened.append((k, level, [False]))
        elif token in ("&", "\\\\"):
            for _, at, broken in opened:
                if at == level:
                    broken[0] = True
        elif token == "\\right" and opened:
            start, _, broken = opened.pop()
            if broken[0]:
                plain |= {start, k}
    out = []
    for k, token in enumerate(tokens):
        if k in plain or (k - 1 in plain and token == "."):
            continue
        out.append(token)
    return out


def _top_level_rows(latex: str) -> set[str]:
    """Which of & and \\\\ appear outside every brace group and environment."""
    found: set[str] = set()
    depth = envs = i = 0
    while i < len(latex):
        if m := _ENVIRONMENT.match(latex, i):
            envs += 1 if m.group(1) == "begin" else -1
            i = m.end()
            continue
        c = latex[i]
        top = depth == 0 and envs == 0
        if c == "\\":
            if top and latex.startswith("\\\\", i):
                found.add("\\\\")
            i += 2  # an escaped character (\{, \&, \\) or a control word's first letter
            continue
        if c == "&" and top:
            found.add("&")
        depth += (c == "{") - (c == "}")
        i += 1
    return found


def _has_box(text: str) -> bool:
    return any(c in BOXES for c in text)


def _labelled_value(text: str) -> bool:
    """A label and its value on one line (see KEY_WORDS)."""
    text = " ".join(text.split())
    pair = _COLON_PAIR.fullmatch(text)
    if pair and len(pair["value"].split()) <= VALUE_WORDS:
        key = pair["key"]
    elif dated := _DATED.fullmatch(text):
        key = dated["key"]
    else:
        return False
    return len(key.split()) <= KEY_WORDS and not re.search(r"[.?!;](\s|$)", key)


def _block_type(item: DocItem, doc) -> BlockType:
    text = getattr(item, "text", "") or ""
    if item.label in (DocItemLabel.TEXT, DocItemLabel.LIST_ITEM, DocItemLabel.SECTION_HEADER) and _has_box(text):
        return "Checkbox"
    if item.label == DocItemLabel.TEXT and _in_group(item, doc, GroupLabel.FORM_AREA) and _labelled_value(text):
        return "Key Value"
    return _TYPES.get(item.label, "Text")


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
) -> GranularConfidence:
    """Weakest of: layout confidence of the region, OCR confidence of its cells, page native-text score, and for a
    table, the share of its text read in reading order and direction. The first three say a region is what it is
    and that its page's text is legible, not that a table's cells were read right: a sideways table read as if
    upright scores 0.98 on them."""
    if region is None:
        return GranularConfidence(parse_confidence=None)
    parts = {"layout": region.confidence}
    if table_check is not None:
        parts["table"] = table_check
    ocr = [c.confidence for c in region.cells if c.from_ocr]
    text_source = None
    if ocr:
        parts["text"], text_source = mean(ocr), "ocr"
    elif region.cells:
        native = res.confidence.pages[page].parse_score
        if not math.isnan(native):
            parts["text"], text_source = native, "native"
    weakest = min(parts, key=parts.__getitem__)
    return GranularConfidence(parse_confidence=round(parts[weakest], 3), weakest_source=weakest,
                              text_source=text_source if weakest == "text" else None)


def _confidence_label(score: GranularConfidence) -> Literal["high", "low"]:
    return "high" if score.parse_confidence is not None and score.parse_confidence >= HIGH_CONFIDENCE else "low"


def _font_size(region: Cluster | None) -> float | None:
    """Estimated font size in points, from the median text-line height of the region's cells."""
    sizes = [
        c.rect.height / (OCR_LINE_EM if c.from_ocr else NATIVE_LINE_EM) for c in region.cells if c.text.strip()
    ] if region else []
    return round(median(sizes), 1) if sizes else None


def _ancestors(item: DocItem, doc):
    parent = item.parent
    while parent is not None:
        node = parent.resolve(doc)
        yield node
        parent = node.parent


def _in_table(item: DocItem, doc) -> bool:
    return any(isinstance(node, TableItem) for node in _ancestors(item, doc))


def _in_group(item: DocItem, doc, label: GroupLabel) -> bool:
    return any(isinstance(node, GroupItem) and node.label == label for node in _ancestors(item, doc))


def _key_value_area(
    group: GroupItem, res: ConversionResult, elements: dict[int, list], pages: set[int]
) -> tuple[list[tuple[int, Block]], set[str]]:
    """A key-value region (Docling's key_value_area) as one Key Value block per page, from its text items. Returns
    the blocks and the items they took in; tables and figures in the region stay blocks of their own."""
    doc = res.document
    parts: dict[int, list[tuple[BoundingBox, str]]] = defaultdict(list)
    taken = set()
    for item, _ in doc.iterate_items(root=group, included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}):
        if not isinstance(item, DocItem) or isinstance(item, (TableItem, PictureItem)) or _in_table(item, doc):
            continue
        taken.add(item.self_ref)
        for k, prov in enumerate(item.prov):
            if prov.page_no in pages:
                box = prov.bbox.to_top_left_origin(doc.pages[prov.page_no].size.height)
                parts[prov.page_no].append((box, _content(item, res, k, None)))
    out = []
    for page, found in parts.items():
        size = doc.pages[page].size
        box = BoundingBox.enclosing_bbox([b for b, _ in found])
        region = _region(elements[page], box)
        conf = _parse_confidence(res, page, region)
        out.append((page, Block(
            id="",
            type="Key Value",
            content="\n".join(text for _, text in found if text.strip()),
            bbox=_bbox(box, size.width, size.height, page),
            confidence=_confidence_label(conf),
            granular_confidence=conf,
            font_size=_font_size(region),
        )))
    return out, taken


def _title_score(titles: list[tuple[BoundingBox, float]], box: BoundingBox) -> float | None:
    """The layout model's title score for a heading at `box` (see TITLE_OVERLAP)."""
    return max((score for title, score in titles if _iou(title, box) >= TITLE_OVERLAP), default=None)


def _heading_levels(sources: dict[int, Run], outline: list[_PdfOutlineItem] | None) -> dict[int, int]:
    """Section header levels ranked once over the whole document, as one conversion ranks them: id(item) -> level.
    Docling ranks them per conversion, from the PDF's bookmarks and the headings' numbering ("PART I" > "1." >
    "1.1"), compressed to the levels present. A chunk sees only its own headings, so in a chunk without "PART I",
    "1." would come out at level 1. (Docling's third signal, the headings' font styles, reads parsed pages that
    the pipeline has already dropped by then, in one conversion as in chunks.)"""
    found = []
    for run in {id(r): r for r in sources.values()}.values():
        doc = run.result.document
        for i, item in enumerate(doc.texts):
            if isinstance(item, SectionHeaderItem) and item.prov and sources.get(item.prov[0].page_no) is run:
                found.append((item.prov[0].page_no, i, item, doc))
    found.sort(key=lambda f: (f[0], f[1]))  # pages come from one run each: document order
    whole = DoclingDocument(name="headings")
    ranked = []
    for page, _, item, doc in found:
        if page not in whole.pages:
            whole.add_page(page_no=page, size=doc.pages[page].size)
        ranked.append((item, whole.add_heading(text=item.text, prov=item.prov[0])))
    HeadingHierarchyModel(HEADINGS).assign_heading_levels(whole, outline=outline)
    return {id(item): heading.level for item, heading in ranked}


def _blocks(
    res: ConversionResult,
    pages: set[int],
    table_checks: dict[str, float] | None = None,
    titles: dict[int, list[tuple[BoundingBox, float]]] | None = None,
    levels: dict[int, int] | None = None,
    figure_regions: dict[str, PictureItem | None] | None = None,
) -> list[tuple[int, int, Block, float | None]]:
    """Blocks on the given pages, keyed for sorting by (page, layer rank), each with its title score: the layout
    model's, for a section header on page 1 that it also called a title (see TITLE_OVERLAP), else None."""
    doc = res.document
    elements = _elements_by_page(res)
    serializers: dict[TableFormat, BaseDocSerializer] | None = (
        {"markdown": MarkdownDocSerializer(doc=doc), "html": HTMLDocSerializer(doc=doc)} if doc.tables else None
    )
    out = []
    taken: set[str] = set()  # items a key-value block took in
    layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
    for item, _ in doc.iterate_items(included_content_layers=layers, with_groups=True):
        if isinstance(item, GroupItem) and item.label == GroupLabel.KEY_VALUE_AREA:
            found, more = _key_value_area(item, res, elements, pages)
            out += [(page, 1, block, None) for page, block in found]
            taken |= more
            continue
        if not isinstance(item, DocItem) or item.self_ref in taken:
            continue
        if figure_regions and item.self_ref in figure_regions:
            item = figure_regions[item.self_ref]
            if item is None:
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
            table_check = (table_checks or {}).get(item.self_ref) if isinstance(item, TableItem) else None
            conf = _parse_confidence(res, prov.page_no, region, table_check)
            block_type = _block_type(item, doc)
            classification = (
                item.meta.classification
                if isinstance(item, PictureItem) and item.meta is not None else None
            )
            title = (
                _title_score((titles or {}).get(1, []), box)
                if block_type == "Section Header" and prov.page_no == 1
                else None
            )
            out.append((prov.page_no, rank, Block(
                id="",
                type=block_type,
                content=_content(item, res, k, serializers),
                bbox=_bbox(box, size.width, size.height, prov.page_no),
                confidence=_confidence_label(conf),
                granular_confidence=conf,
                level=(levels or {}).get(id(item), getattr(item, "level", None)) if block_type == "Section Header" else None,
                cells=_cells(item, size.width, size.height, prov.page_no) if isinstance(item, TableItem) else None,
                table_format=_table_format(item) if isinstance(item, TableItem) else None,
                font_size=_font_size(region) if block_type not in ("Table", "Figure") else None,
                figure_class=classification.get_main_prediction().class_name if classification else None,
            ), title))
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
    source_pages: list[int] | None = None,
    outline: list[_PdfOutlineItem] | None = None,
) -> ParseResponse:
    """runs: conversion passes in order; a later pass's completed pages replace earlier ones. source_pages: each
    page's page in the source document (ingest.split_spreads), when they differ. outline: the PDF's bookmarks, for
    heading levels."""
    n_pages = len(page_sizes)
    sources, errors = _outcomes(runs, n_pages)
    run_errors = _run_errors(runs)
    if not sources:
        first = run_errors[0] if run_errors else errors[1]
        raise ProcessingError(ErrorCode(first.code), f"No page could be processed: {first.message}")

    levels = _heading_levels(sources, outline)
    keyed = []
    for run in {id(r): r for r in sources.values()}.values():
        pages_of_run = {p for p, r in sources.items() if r is run}
        keyed += _blocks(run.result, pages_of_run, run.table_checks, run.titles, levels, run.figure_regions)
    keyed.sort(key=lambda k: (k[0], k[1]))  # stable: keeps reading order within a page
    blocks = [b for _, _, b, _ in keyed]
    scored = [(score, b) for _, _, b, score in keyed if score is not None]
    if scored:  # the document's one title (TITLE_OVERLAP)
        title = max(scored, key=lambda s: s[0])[1]
        title.type, title.level = "Title", None
    source = source_pages or list(range(1, n_pages + 1))
    counters: dict[int, int] = {}
    for b in blocks:
        counters[b.bbox.page] = counters.get(b.bbox.page, 0) + 1
        b.id = f"p{b.bbox.page}-b{counters[b.bbox.page]}"
        for box in [b.bbox] + [c.bbox for c in b.cells or [] if c.bbox]:
            box.original_page = source[box.page - 1]

    pages = []
    for p in range(1, n_pages + 1):
        run = sources.get(p)
        scores = run.result.confidence.pages.get(p) if run else None
        pages.append(PageInfo(
            page=p,
            original_page=source[p - 1],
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
