"""Regions as the blocks today's parser writes (lexer_studio/parse/adapter.py): types, levels, content, table cells,
confidence. A page with a text layer is read twice: the PDF's own characters win where the model agrees (R3)."""

import re

from lexer_studio.parse.adapter import HIGH_CONFIDENCE, compact_latex, well_formed_latex
from lexer_studio.parse.vlm import AGREE_MIN
from lexer_studio.schema import (
    BBox,
    Block,
    BlockType,
    GranularConfidence,
    TableCell,
    VLMReading,
)
from lexer_studio.vlmparse import cells, tables, words
from lexer_studio.vlmparse.agree import agreement as _agreement
from lexer_studio.vlmparse.agree import spaced
from lexer_studio.vlmparse.regions import Box, Region
from lexer_studio.vlmparse.words import NativePage, Word

# How alike the model's text and the page's own (the text layer's, or for a scan the model's word spotting) must be for
# the text to count as read twice. Tuned in B3.
TEXT_AGREE = 0.98
# Lines of loose text (outside every region) are one paragraph when no farther apart than this many line heights.
LINE_JOIN = 0.5

BLOCK_TYPES: dict[str, BlockType] = {
    "doc_title": "Title",
    "paragraph_title": "Section Header",
    "header": "Header",
    "header_image": "Header",
    "footer": "Footer",
    "footer_image": "Footer",
    "number": "Footer",  # the page number
    "table": "Table",
    "image": "Figure",
    "chart": "Figure",
    "seal": "Figure",
}  # everything else (text, abstract, footnotes, captions, formulas, aside and vertical text, ...) is "Text"
FIGURES = frozenset({"image", "chart", "seal"})
FORMULAS = frozenset({"display_formula", "inline_formula"})
RANK = {"Header": 0, "Footer": 2}  # the parser puts a page's headers first and its footers last
_IMAGE_TAG = re.compile(r"^\s*<img\b[^>]*>\s*$", re.IGNORECASE)
_MATH_DELIMITERS = re.compile(r"^\s*(?:\$\$(.*?)\$\$|\\\[(.*?)\\\]|\\\((.*?)\\\)|\$(.*?)\$)\s*$", re.DOTALL)


def block_type(region: Region) -> BlockType:
    return BLOCK_TYPES.get(region.kind, "Text")


def bbox(box: Box | tuple[float, float, float, float], page: int, corners: bool = False) -> BBox:
    """A BBox from (left, top, width, height), or from (left, top, right, bottom) when `corners`."""
    left, top, third, fourth = box
    width, height = (third - left, fourth - top) if corners else (third, fourth)
    return BBox(left=round(left, 4), top=round(top, 4), width=round(width, 4), height=round(height, 4), page=page, original_page=page)


def _model_signal(region: Region) -> GranularConfidence:
    """What the model alone says: PP-DocLayoutV3's box score as the layout score the parser uses; OvisOCR3 gives none."""
    if region.score is None:
        return GranularConfidence(parse_confidence=None)
    return GranularConfidence(parse_confidence=round(region.score, 3), weakest_source="layout")


def _label(score: GranularConfidence) -> str:
    return "high" if score.parse_confidence is not None and score.parse_confidence >= HIGH_CONFIDENCE else "low"


def _latex(text: str) -> str:
    found = _MATH_DELIMITERS.match(text)
    body = next((g for g in found.groups() if g is not None), "") if found else text
    return f"$${well_formed_latex(compact_latex(body.strip()))}$$"


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _vlm_reading(scope, model: str, revision: str, before: str, agreement: float) -> VLMReading:
    return VLMReading(scope=scope, model=model, revision=revision, before=before, agreement=round(agreement, 3))


def _within(word: Word, box: Box) -> bool:
    """The word's centre lies inside the box (with the same slack as the text found in a box)."""
    left, top, right, bottom = box
    x, y = (word.box[0] + word.box[2]) / 2, (word.box[1] + word.box[3]) / 2
    return left - words.BOX_PAD <= x <= right + words.BOX_PAD and top - words.BOX_PAD <= y <= bottom + words.BOX_PAD


def _paragraphs(found: list[Word]) -> list[list[list[Word]]]:
    """Words as paragraphs of lines: the words of one line of one reading direction, and consecutive lines no farther
    apart than half a line's height, together."""
    lines: dict[tuple[int, int], list[Word]] = {}
    for w in found:
        lines.setdefault((w.group, w.line), []).append(w)
    out: list[list[list[Word]]] = []
    previous: tuple[int, float] | None = None  # the last line's group and bottom
    for (group, _), line in sorted(lines.items()):
        line.sort(key=lambda w: w.up[0])
        top, bottom = min(w.up[1] for w in line), max(w.up[3] for w in line)
        if previous is not None and previous[0] == group and top - previous[1] <= LINE_JOIN * (bottom - top):
            out[-1].append(line)
        else:
            out.append([line])
        previous = (group, bottom)
    return out


class Reader:
    """A page's second readings and the model that produced the regions."""

    def __init__(self, page: int, model: str, revision: str, native: NativePage | None, spotted: list[Word] | None):
        self.page, self.model, self.revision, self.native, self.spotted = page, model, revision, native, spotted or []

    def block(self, region: Region) -> Block:
        kind = block_type(region)
        if kind == "Table":
            return self._table(region)
        if kind == "Figure":
            return self._figure(region)
        if region.kind in FORMULAS:
            return self._plain(region, kind, _latex(region.text))
        return self._text(region, kind)

    def _plain(self, region: Region, kind: BlockType, content: str) -> Block:
        signal = _model_signal(region)
        return Block(
            id="", type=kind, content=content, bbox=bbox(region.box, self.page), confidence=_label(signal),
            granular_confidence=signal, level=(region.level or 1) if kind == "Section Header" else None,
        )

    def _figure(self, region: Region) -> Block:
        found = region.text and not _IMAGE_TAG.match(region.text)
        block = self._plain(region, "Figure", "")
        block.figure_text = region.text if found else None
        return block

    def _text(self, region: Region, kind: BlockType) -> Block:
        text = "\n".join(_lines(tables.plain_marks(region.text))) if not _IMAGE_TAG.match(region.text) else ""
        block = self._plain(region, kind, text)
        if not text:
            return block
        box = (region.box[0], region.box[1], region.box[0] + region.box[2], region.box[1] + region.box[3])
        if self.native is not None and (pdf := words.lines_in(self.native, box)):
            return self._against_text_layer(block, pdf, box)
        if spotted := words.spotted_in(self.spotted, box):
            agreement = _agreement(words.words_text(spotted), text)
            block.granular_confidence = GranularConfidence(parse_confidence=round(agreement, 3), weakest_source="text", text_source="ocr")
            block.confidence = "high" if agreement >= TEXT_AGREE else "low"
        return block

    def _against_text_layer(self, block: Block, pdf: list[str], box: Box) -> Block:
        """R3: the text layer's characters, where the model's text agrees; where it differs the model's text stays,
        low, with the text layer's reading kept in `vlm`."""
        ours = " ".join(_lines(block.content))
        before = words.join_lines(pdf)
        agreement = _agreement(before, ours)
        block.granular_confidence = GranularConfidence(parse_confidence=round(agreement, 3), weakest_source="text", text_source="native")
        if agreement >= TEXT_AGREE:
            lines = _lines(block.content)
            block.content = (
                "\n".join(spaced(p, m) for p, m in zip(pdf, lines)) if len(pdf) == len(lines) else spaced(before, ours)
            )
            block.confidence = "high"
        else:
            block.confidence = "low"
            block.vlm = _vlm_reading("text", self.model, self.revision, before, agreement)
        if agreement >= AGREE_MIN and (tight := words.chars_box(self.native, box)) is not None:
            block.bbox = bbox(tight, self.page, corners=True)
        return block

    def loose_blocks(self, regions: list[Region], blocks: list[Block]) -> list[Block]:
        """Text blocks for the page's words that lie outside every region the model read: a layout model that boxes
        only part of the page (a form, a header) leaves the rest unread, and the text must not vanish. The words are
        the text layer's (high: the page's own characters) or, for a scan, the OCR's (low: one reading). A region
        covers its box when the model gave it text, and always when it is a figure."""
        page = words.words_in(self.native, (0.0, 0.0, 1.0, 1.0)) if self.native is not None else self.spotted
        boxes = [
            (r.box[0], r.box[1], r.box[0] + r.box[2], r.box[1] + r.box[3])
            for r, b in zip(regions, blocks) if b.type == "Figure" or b.content.strip()
        ]
        left = [w for w in page if not any(_within(w, box) for box in boxes)]
        source, label = ("native", "high") if self.native is not None else ("ocr", "low")
        out = []
        for lines in _paragraphs(left):
            text = "\n".join(" ".join(w.text for w in line) for line in lines)
            around = [w.box for line in lines for w in line]
            corners = (min(b[0] for b in around), min(b[1] for b in around), max(b[2] for b in around), max(b[3] for b in around))
            out.append(Block(
                id="", type="Text", content=text, bbox=bbox(corners, self.page, corners=True), confidence=label,
                granular_confidence=GranularConfidence(parse_confidence=None, weakest_source="layout", text_source=source),
            ))
        return out

    def _table(self, region: Region) -> Block:
        box = (region.box[0], region.box[1], region.box[0] + region.box[2], region.box[1] + region.box[3])
        base = Block(
            id="", type="Table", content=region.text, bbox=bbox(region.box, self.page), confidence="low",
            granular_confidence=GranularConfidence(parse_confidence=None),
        )
        if region.table is None:
            return base
        data = tables.with_split_group_rows(tables.with_header_rows(region.table))
        ordered = sorted(data.table_cells, key=lambda c: (c.start_row_offset_idx, c.start_col_offset_idx))
        on_page = self.native is not None and bool(found := words.words_in(self.native, box))
        source = found if on_page else words.spotted_in(self.spotted, box)
        reads = cells.match_cells(ordered, source)
        final, out, verified, filled = [], [], 0, 0
        for cell, read in zip(ordered, reads):
            agreement = _agreement(read.text, cell.text) if read else None
            ok = agreement is not None and agreement >= TEXT_AGREE
            text = spaced(read.text, cell.text) if ok and on_page else cell.text
            filled += bool(cell.text.strip())
            verified += ok and bool(cell.text.strip())
            final.append(cell.model_copy(update={"text": text}))
            out.append(TableCell(
                row=cell.start_row_offset_idx, col=cell.start_col_offset_idx, row_span=cell.row_span,
                col_span=cell.col_span, text=text, is_column_header=cell.column_header, is_row_header=cell.row_header,
                bbox=bbox(read.box, self.page, corners=True) if read else None,
            ))
        data = data.model_copy(update={"table_cells": final})
        base.content, base.table_format = tables.serialize(data)
        base.cells = out
        share = verified / filled if filled else 0.0
        base.granular_confidence = GranularConfidence(
            parse_confidence=round(share, 3), weakest_source="table",
            text_source=("native" if on_page else "ocr") if source else None,
        )
        base.confidence = "high" if filled and verified == filled else "low"
        if on_page and base.confidence == "low":
            before = words.join_lines(words.lines_in(self.native, box)) or words.words_text(found)
            base.vlm = _vlm_reading("table", self.model, self.revision, before, _agreement(before, " ".join(c.text for c in ordered)))
        return base


def order_blocks(blocks: list[Block]) -> list[Block]:
    """Headers first, footers last, the model's order otherwise (the order the parser's blocks come in)."""
    return sorted(blocks, key=lambda b: RANK.get(b.type, 1))
