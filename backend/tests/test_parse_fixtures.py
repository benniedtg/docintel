"""End-to-end parse of the generated fixture set against its ground truth (SPEC.md §4, M1 DoD 2 and 3)."""

import io
import math
import re
import time

import numpy as np
import pypdfium2 as pdfium
import pytest
from docling_core.transforms.serializer.html import HTMLDocSerializer
from docling_core.transforms.serializer.markdown import MarkdownDocSerializer
from docling_core.types.doc import DocItemLabel, TableData
from docling_core.types.doc import TableCell as DoclingTableCell
from docling_core.types.doc.items.table.table import TableItem
from PIL import Image

from lexer_studio.parse import engine
from lexer_studio.parse.adapter import HIGH_CONFIDENCE, _content, _table_format
from lexer_studio.config import settings
from lexer_studio.parse.budget import Deadline
from lexer_studio.parse.ingest import has_native_text
from tests.fixtures.make_fixtures import (
    CONTENTS,
    COVER_CHECKBOXES,
    COVER_KEY_VALUES,
    COVER_TITLE,
    OUT,
    ground_truth,
)

GT = ground_truth()
NAMES = sorted(n for n in GT if n != "long.pdf")  # long.pdf repeats digital.pdf; used for restart tests

BLOCK_IOU = 0.8
# Single lines are a few points tall, so layout padding swamps IoU; instead every edge must sit
# within this distance of the true edge (1.5% of the page: ~9 pt across, ~12 pt down on Letter).
LINE_EDGE_TOLERANCE = 0.015
INK_COVERAGE = 0.9
MARGIN = 0.005  # normalized slack around block boxes for the ink check
RULE_PX = 40  # straight ink runs this long (20 pt at 2x render) are rules/borders, not content


def _words(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _tokens(text: str) -> set[str]:
    return set(_words(text).split())


def _box(block) -> tuple[float, float, float, float]:
    b = block.bbox
    return b.left, b.top, b.left + b.width, b.top + b.height


def _iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _edges_match(a, b, tol: float) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def _rules(ink: np.ndarray) -> np.ndarray:
    """Pixels on straight horizontal or vertical runs of at least RULE_PX (table grids, frames, underlines)."""
    out = np.zeros_like(ink)
    for axis in (0, 1):
        runs = np.lib.stride_tricks.sliding_window_view(ink, RULE_PX, axis=axis).all(axis=-1)
        for offset in range(RULE_PX):
            if axis == 1:
                out[:, offset : offset + runs.shape[1]] |= runs
            else:
                out[offset : offset + runs.shape[0], :] |= runs
    return out


def _text(block) -> str:
    return " ".join(c.text for c in block.cells) if block.cells else block.content


def _blocks(response, page: int):
    return [b for b in response.result.chunks[0].blocks if b.bbox.page == page]


def _recall(expected: str, found: str) -> float:
    want = _tokens(expected)
    return len(want & _tokens(found)) / len(want) if want else 1.0


@pytest.mark.parametrize("name", NAMES)
def test_pages_rotation_and_text_source(parsed, name):
    response, _ = parsed(name)
    gt = GT[name]

    assert response.status == "succeeded"
    assert [p.rotation for p in response.pages] == [p["rotation"] for p in gt["pages"]]
    expected = gt.get("text_source") or (
        [gt["all_text_source"]] * len(gt["pages"]) if "all_text_source" in gt else None
    )
    if expected:
        assert [p.text_source for p in response.pages] == expected
    content = _words(response.result.chunks[0].content)
    for phrase in gt.get("contains", []):
        assert _words(phrase) in content


@pytest.mark.parametrize("name", NAMES)
def test_blocks_align_with_ground_truth(parsed, name):
    response, _ = parsed(name)
    failures = []
    for n, page_gt in enumerate(GT[name]["pages"], start=1):
        blocks = _blocks(response, n)
        for g in page_gt["boxes"]:
            if g["kind"] == "region":  # raster region: its text must be OCR'd from blocks inside it
                found = " ".join(_text(b) for b in blocks if _iou(_box(b), g["bbox"]) > 0)
                if _recall(g["text"], found) < 0.8:
                    failures.append(f"p{n} region {g['text'][:30]!r}: text not recovered")
                continue
            best = max(blocks, key=lambda b: _iou(_box(b), g["bbox"]))
            iou = _iou(_box(best), g["bbox"])
            if g["kind"] == "line":
                aligned = _edges_match(_box(best), g["bbox"], LINE_EDGE_TOLERANCE)
            else:
                aligned = iou >= BLOCK_IOU
            if not aligned:
                failures.append(f"p{n} {g['kind']} {g['text'][:30]!r}: {_box(best)} vs {g['bbox']} (IoU {iou:.2f})")
            elif _recall(g["text"], _text(best)) < 0.8:
                failures.append(f"p{n} {g['kind']} {g['text'][:30]!r}: text mismatch in {best.id}")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("name", NAMES)
def test_ink_is_covered_by_blocks(parsed, name):
    """Ground-truth-free alignment: text ink on each rendered page must fall inside some block."""
    response, workdir = parsed(name)
    for page in response.pages:
        ink = np.asarray(Image.open(workdir / "pages" / f"{page.page}.webp").convert("L")) < 128
        ink &= ~_rules(ink)
        h, w = ink.shape
        covered = np.zeros_like(ink)
        for b in _blocks(response, page.page):
            l, t, r, btm = _box(b)
            covered[
                max(0, math.floor((t - MARGIN) * h)) : math.ceil((btm + MARGIN) * h),
                max(0, math.floor((l - MARGIN) * w)) : math.ceil((r + MARGIN) * w),
            ] = True
        coverage = (ink & covered).sum() / max(ink.sum(), 1)
        assert coverage >= INK_COVERAGE, f"page {page.page}: only {coverage:.1%} of ink inside blocks"


def test_tables_keep_shape_and_column_spans(parsed):
    response, _ = parsed("tables.pdf")
    tables = [b for b in response.result.chunks[0].blocks if b.type == "Table"]
    expected = [b for p in GT["tables.pdf"]["pages"] for b in p["boxes"] if b["kind"] == "table"]

    assert len(tables) == len(expected)
    for block, gt in zip(tables, expected):
        rows = max(c.row + c.row_span for c in block.cells)
        cols = max(c.col + c.col_span for c in block.cells)
        assert (rows, cols) == (gt["n_rows"], gt["n_cols"]), gt["name"]
        assert block.content.startswith("<table" if block.table_format == "html" else "|")
    merged = {c.text: c for c in tables[0].cells}
    assert merged["2025"].col_span == 2 and merged["2026"].col_span == 2
    assert merged["2025"].is_column_header


@pytest.mark.xfail(reason="TableFormer misses the vertical span of 'Region' (row_span 1, expected 2); M6 eval item")
def test_tables_keep_row_spans(parsed):
    response, _ = parsed("tables.pdf")
    first = next(b for b in response.result.chunks[0].blocks if b.type == "Table")
    assert {c.text: c for c in first.cells}["Region"].row_span == 2


def test_quality_gate_reruns_only_unusable_pages(parsed):
    out = pdfium.PdfDocument.new()
    for name in ("digital.pdf", "broken_text.pdf"):
        src = pdfium.PdfDocument(OUT / name)
        out.import_pages(src, [0])
    buf = io.BytesIO()
    out.save(buf)

    response, _ = parsed("digital+broken", buf.getvalue())

    assert [p.text_source for p in response.pages] == ["native", "ocr"]
    assert [p.scores.native_text for p in response.pages] == [1.0, 0.0]
    page2 = " ".join(_text(b) for b in _blocks(response, 2))
    assert _recall("Northwind moved 18.4 million parcels this year", page2) == 1.0

    processing = response.processing
    assert [(p.stage, p.pages, p.full_page_ocr) for p in processing.passes] == [
        ("primary", [1, 2], False),
        ("ocr_fallback", [2, 2], True),
    ]
    assert (processing.page_count, processing.budget_s) == (2, settings.max_timeout_s)
    primary, fallback = processing.passes
    assert primary.timeout_s == fallback.timeout_s == settings.guard_min_s  # short chunks: the guard's minimum
    assert processing.timeout_stage is None and response.errors == []


@pytest.mark.parametrize("name", ["digital.pdf", "scanned.pdf"])
def test_font_size_estimates_track_the_source(parsed, name):
    """Known sizes: title 18 pt, headings 13 / 11.5 pt, body 10.5 pt, footer 9 pt (native and OCR text)."""
    response, _ = parsed(name)
    sizes = {}
    for b in _blocks(response, 1):
        for prefix, true_size in [("Northwind Logistics", 18), ("1. Executive", 13), ("2.1 Key", 11.5),
                                  ("Northwind moved", 10.5), ("Page 1 of 2", 9)]:
            if b.content.startswith(prefix):
                sizes[prefix] = b.font_size
                assert abs(b.font_size - true_size) / true_size <= 0.15, (prefix, b.font_size, true_size)
    assert list(sizes) and sizes["Northwind Logistics"] > sizes["1. Executive"] > sizes["Northwind moved"]
    # OCR line boxes do not resolve the 1.5 pt between the two heading levels (adapter.OCR_LINE_EM)
    if name == "digital.pdf":
        assert sizes["1. Executive"] > sizes["2.1 Key"] > sizes["Northwind moved"]
    else:
        assert sizes["1. Executive"] >= sizes["2.1 Key"] > sizes["Northwind moved"]


def test_blocks_carry_ids_and_confidence(parsed):
    response, _ = parsed("digital.pdf")
    blocks = response.result.chunks[0].blocks

    assert len({b.id for b in blocks}) == len(blocks)
    assert all(re.fullmatch(r"p\d+-b\d+", b.id) for b in blocks)
    for b in blocks:
        score = b.granular_confidence.parse_confidence
        assert score is not None and 0 <= score <= 1
        assert b.confidence == ("high" if score >= HIGH_CONFIDENCE else "low")
    assert all(b.confidence == "high" for b in blocks)  # clean digital text
    assert {b.bbox.page for b in blocks} == {1, 2}
    assert all(b.bbox.original_page == b.bbox.page for b in blocks)



def test_each_model_stage_reports_the_device_it_runs_on():
    for mode, stages in engine.devices().items():
        for stage in ("layout", "table_structure"):
            assert stages[stage] in ("cpu", "mps") or stages[stage].startswith("cuda"), (mode, stages)


def test_tables_are_markdown_when_simple_and_html_otherwise():
    """Markdown for 30 cells or fewer and 4 merged or fewer, HTML otherwise; each exactly what Docling's own export
    gives. (The adapter reuses one serializer per document instead of building one per table: each build
    revalidates the whole document.)"""
    pdf = pdfium.PdfDocument(OUT / "tables.pdf")
    native = [has_native_text(p) for p in pdf]
    pdf.close()
    runs = engine.convert(OUT / "tables.pdf", native, Deadline(len(native), time.monotonic()))
    tables = [(run, t) for run in runs for t in run.result.document.tables]
    seen = set()
    for run, table in tables:
        doc = run.result.document
        cells = table.data.table_cells
        merged = sum(1 for c in cells if c.row_span > 1 or c.col_span > 1)
        expected = "markdown" if len(cells) <= 30 and merged <= 4 else "html"
        serializers = {"markdown": MarkdownDocSerializer(doc=doc), "html": HTMLDocSerializer(doc=doc)}
        export = table.export_to_markdown(doc=doc) if expected == "markdown" else table.export_to_html(doc=doc)
        assert (_table_format(table), _content(table, run.result, 0, serializers)) == (expected, export)
        seen.add(expected)
    assert seen == {"markdown", "html"}  # the fixture has both kinds


def _table(cells: int, merged: int) -> TableItem:
    """A one-row table of `cells` cells, the first `merged` of them spanning two columns."""
    out, col = [], 0
    for i in range(cells):
        span = 2 if i < merged else 1
        out.append(DoclingTableCell(text=str(i), start_row_offset_idx=0, end_row_offset_idx=1, start_col_offset_idx=col,
                                    end_col_offset_idx=col + span, row_span=1, col_span=span))
        col += span
    return TableItem(self_ref="#/tables/0", label=DocItemLabel.TABLE,
                     data=TableData(num_rows=1, num_cols=col, table_cells=out))


@pytest.mark.parametrize(
    ("cells", "merged", "expected"),
    [(30, 4, "markdown"), (31, 0, "html"), (30, 5, "html"), (5, 0, "markdown")],
)
def test_table_format_limits(cells, merged, expected):
    assert _table_format(_table(cells, merged)) == expected


def test_parsed_tables_say_how_their_content_is_written(parsed):
    response, _ = parsed("tables.pdf")
    tables = [b for b in response.result.chunks[0].blocks if b.type == "Table"]
    assert {b.table_format for b in tables} == {"markdown", "html"}
    for b in tables:
        assert b.content.startswith("|") if b.table_format == "markdown" else b.content.startswith("<table")


def test_text_drawn_twice_on_the_same_spot_is_read_once(parsed):
    """overprint.pdf is digital.pdf with every string drawn twice, exactly on top of itself."""
    overprinted, _ = parsed("overprint.pdf")
    original, _ = parsed("digital.pdf")

    content = lambda r: [(b.type, b.content) for b in r.result.chunks[0].blocks]  # noqa: E731
    assert content(overprinted) == content(original)


def test_contents_page_with_unmapped_leaders_keeps_every_entry(parsed):
    """contents.pdf draws its dot leaders in a font with no Unicode mapping, so every dot reads as U+FFFD. Graded on
    those, the page would be OCR'd, and its table would keep the leaders and lose its last row."""
    response, _ = parsed("contents.pdf")

    assert [p.text_source for p in response.pages] == ["native"]
    blocks = response.result.chunks[0].blocks
    (table,) = [b for b in blocks if b.type == "Table"]
    rows = sorted({c.row for c in table.cells})
    text = {(c.row, c.col): c.text for c in table.cells}
    assert [(text[r, 0], text[r, 1]) for r in rows] == CONTENTS
    assert not any("\ufffd" in b.content for b in blocks)


def test_cover_form_has_its_title_key_values_and_checkboxes(parsed):
    """cover_form.pdf: Docling calls every title a section header and nests the form's lines in a group; the title,
    the label-value lines and the ticked or unticked statements must still come out as such."""
    response, _ = parsed("cover_form.pdf")
    blocks = response.result.chunks[0].blocks

    assert [b.content for b in blocks if b.type == "Title"] == [COVER_TITLE]
    assert [b.content for b in blocks if b.type == "Key Value"] == COVER_KEY_VALUES
    assert [b.content for b in blocks if b.type == "Checkbox"] == COVER_CHECKBOXES


def test_spreads_are_parsed_as_their_pages(parsed):
    """spread.pdf: two sheets of facing pages, cut into four pages, then two landscape pages left whole. Each cut page
    reads as its source page does on its own (the generic tests above check its blocks against that page's truth);
    pages and boxes name the sheet they came from."""
    response, _ = parsed("spread.pdf")
    digital, _ = parsed("digital.pdf")

    assert [p.original_page for p in response.pages] == GT["spread.pdf"]["original_pages"]
    assert [(p.width, p.height) for p in response.pages] == [(612, 792)] * 4 + [(792, 612)] * 2
    assert response.processing.spreads_split == 2
    assert (response.processing.page_count, response.processing.budget_s) == (6, settings.max_timeout_s)
    blocks = response.result.chunks[0].blocks
    assert {b.bbox.original_page for b in blocks if b.bbox.page == 2} == {1}
    for page in (1, 2):
        assert [(b.type, b.content) for b in _blocks(response, page)] == [
            (b.type, b.content) for b in _blocks(digital, page)
        ]
