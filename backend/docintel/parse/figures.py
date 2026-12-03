"""Tables the layout model calls figures. Its detector labels some tables (ruled and merged-cell ones mostly) as
pictures, and TableFormer never sees those. A figure region whose text forms a grid, or that is ruled into a grid,
is relabelled a table before table recognition runs; tools/table_bench.py measures the rules (tables found, and false
tables on charts)."""

import re
import statistics

import numpy as np
from docling_core.types.doc import DocItemLabel
from PIL import Image

# A grid: at least this many rows holding this many text boxes or more, and this many columns lined up across them.
GRID_ROWS = 3
GRID_COLS = 2
# A chart's legend or axis labels can form a grid too, but they leave most of the region to graphics: a grid is a
# table when its text covers this share of the region. (A grid of 6 rows or more was one whatever its share, until
# 2026-12-03: that made 26 figures of the 12 benchmark papers tables, for 8 of 1,000 RD-TableBench tables;
# docs/label-benchmark.md.)
TABLE_TEXT_SHARE = 0.2
# A figure region whose nearest caption is numbered as a figure's stays a figure, whatever its text or ruling.
FIGURE_CAPTION = re.compile(r"^\s*(?:Figure|Fig\.)\s+\d+\s*[.:]", re.IGNORECASE)
# Prose in a figure (a boxed note, a bulleted list, a picture of a page in two columns) lines up in rows and columns
# too, but a table's cells are short: a grid is not a table when phrases of PROSE_WORDS words or more hold
# PROSE_SHARE of its text. Phrases: text boxes in a row less than PHRASE_GAP line heights apart (as in grid.py).
PROSE_WORDS = 5
PROSE_SHARE = 0.8
PHRASE_GAP = 0.45
# The layout model sometimes gives a table both a table region and a figure region over the same area. Relabelling
# the figure then made the table twice, each read separately (RD-TableBench dev: 20 of 492 pages, mean TEDS 0.62
# against 0.75 elsewhere): a figure region this much covered by a table region stays a figure.
TABLE_COVERED = 0.5
# A ruled table with too little text for the grid rule (empty or coloured cells, short codes; RD-TableBench dev: 12
# of the 17 tables lost as figures): RULED_LINES or more thin lines across RULED_SPAN of the region each way, with
# RULED_TEXT of its text boxes (two at least) between the outer ones. Ink: darker than RULED_INK (light chart
# gridlines are not). Thin: RULED_THIN of the region's height (width) at most, RULED_MIN_PX pixels at least, which
# leaves out a bar chart's bars. Read from the page image at RULED_SCALE, the one TableFormer reads (cached).
RULED_LINES = 3
RULED_SPAN = 0.6
RULED_TEXT = 0.5
RULED_INK = 160
RULED_THIN = 0.02
RULED_MIN_PX = 6
RULED_SCALE = 2.0


def text_rows(boxes: list[tuple[float, float, float, float]]) -> list[list[tuple]]:
    """Groups text boxes (left, top, right, bottom; top-left origin) into rows: boxes whose centres are within half
    a line height."""
    height = statistics.median(b[3] - b[1] for b in boxes) if boxes else 0
    rows: list[list[tuple]] = []
    for b in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        middle = (b[1] + b[3]) / 2
        if rows and abs(middle - statistics.fmean((x[1] + x[3]) / 2 for x in rows[-1])) <= height / 2:
            rows[-1].append(b)
        else:
            rows.append([b])
    return rows


def looks_like_grid(
    boxes: list[tuple[float, float, float, float]], min_rows: int = GRID_ROWS, min_cols: int = GRID_COLS
) -> bool:
    """Text boxes form a grid: at least min_rows rows holding min_cols or more boxes each, and min_cols columns
    whose left edges, right edges or centres line up across min_rows of those rows, within a line height."""
    if len(boxes) < min_rows * min_cols:
        return False
    height = statistics.median(b[3] - b[1] for b in boxes)
    if height <= 0:
        return False
    rows = [r for r in text_rows(boxes) if len(r) >= min_cols]
    if len(rows) < min_rows:
        return False

    def columns(edge) -> int:
        points = sorted((edge(b), i) for i, row in enumerate(rows) for b in row)
        groups: list[list[tuple[float, int]]] = []
        for x, i in points:
            if groups and x - groups[-1][-1][0] <= height:
                groups[-1].append((x, i))
            else:
                groups.append([(x, i)])
        return sum(len({i for _, i in g}) >= min_rows for g in groups)

    return max(columns(lambda b: b[0]), columns(lambda b: b[2]), columns(lambda b: (b[0] + b[2]) / 2)) >= min_cols


def prose_share(items: list[tuple[tuple[float, float, float, float], str]]) -> float:
    """The share of the text (by characters) in phrases of PROSE_WORDS words or more. items: (box, text)."""
    text = dict(items)
    boxes = list(text)
    height = statistics.median(b[3] - b[1] for b in boxes) if boxes else 0
    phrases: list[list[tuple]] = []
    for row in text_rows(boxes):
        row = sorted(row)
        phrases.append([row[0]])
        for b in row[1:]:
            if b[0] - phrases[-1][-1][2] <= PHRASE_GAP * height:
                phrases[-1].append(b)
            else:
                phrases.append([b])
    sizes = [(sum(len(text[b]) for b in p), sum(len(text[b].split()) for b in p)) for p in phrases]
    return sum(chars for chars, words in sizes if words >= PROSE_WORDS) / (sum(chars for chars, _ in sizes) or 1)


def figure_checks(page) -> list[tuple]:
    """Each figure region on the page, with its text and how that text fares against the table rule: (cluster,
    text cells inside it, checks). A PDF's own text comes as lines, which can hold a whole table row, so its words
    are checked; OCR'd text is checked as RapidOCR read it. checks: boxes, grid, share (of the region the text
    covers), prose (prose_share) and ruled (ruled_grid)."""
    height = page.size.height
    words = page.parsed_page.word_cells if page.parsed_page is not None and page.parsed_page.word_cells else page.cells
    out = []
    for cluster in page.predictions.layout.clusters:
        if cluster.label != DocItemLabel.PICTURE:
            continue
        box = cluster.bbox.to_top_left_origin(height)
        found = _inside(words, box, height)
        boxes = [b for _, b in found]
        checks = {
            "boxes": len(boxes),
            "grid": looks_like_grid(boxes),
            "share": sum((r - l) * (b - t) for l, t, r, b in boxes) / ((box.r - box.l) * (box.b - box.t) or 1),
            "prose": prose_share([(b, cell.text.strip()) for cell, b in found]),
            "ruled": ruled_grid(page.get_image(scale=RULED_SCALE, cropbox=box), boxes, box.l, box.t),
        }
        out.append((cluster, _inside(page.cells, box, height), checks))
    return out


def is_table(checks: dict) -> bool:
    """A figure region is a table's: its text is (see TABLE_TEXT_SHARE and PROSE_SHARE), or it is ruled into one."""
    return checks["ruled"] or (
        checks["grid"] and checks["share"] >= TABLE_TEXT_SHARE and checks["prose"] < PROSE_SHARE
    )


def figure_captioned(cluster, clusters, height: float) -> bool:
    """The caption nearest above or below the region, across its width, is numbered as a figure's (FIGURE_CAPTION)."""
    box = cluster.bbox.to_top_left_origin(height)
    nearest = None
    for other in clusters:
        b = other.bbox.to_top_left_origin(height)
        if other.label != DocItemLabel.CAPTION or min(b.r, box.r) <= max(b.l, box.l):
            continue
        gap = max(b.t - box.b, box.t - b.b, 0.0)
        if nearest is None or gap < nearest[0]:
            nearest = (gap, other)
    if nearest is None:
        return False
    words = sorted(nearest[1].cells, key=lambda c: (round(c.rect.to_bounding_box().to_top_left_origin(height).t / 2),
                                                    c.rect.to_bounding_box().l))
    return bool(FIGURE_CAPTION.match(" ".join(c.text for c in words)))


def ruled_grid(image: Image.Image | None, boxes: list[tuple[float, float, float, float]], left: float,
               top: float) -> bool:
    """A region's image (at RULED_SCALE; its top-left corner at left, top on the page) is ruled into a grid of
    RULED_LINES lines or more each way, with most of the region's text boxes (page coordinates) between them."""
    if image is None:
        return False
    ink = np.asarray(image.convert("L")) < RULED_INK
    rows, cols = _lines(ink), _lines(ink.T)
    if len(rows) < RULED_LINES or len(cols) < RULED_LINES:
        return False
    t, b = top + rows[0] / RULED_SCALE, top + rows[-1] / RULED_SCALE
    l, r = left + cols[0] / RULED_SCALE, left + cols[-1] / RULED_SCALE
    inside = sum(l <= (x0 + x1) / 2 <= r and t <= (y0 + y1) / 2 <= b for x0, y0, x1, y1 in boxes)
    return inside >= 2 and inside >= RULED_TEXT * len(boxes)


def _lines(ink: np.ndarray) -> list[float]:
    """The middles of the thin lines across the image (rows with ink across RULED_SPAN of it, in runs no thicker
    than RULED_THIN), top to bottom."""
    across = np.append(ink.mean(axis=1) >= RULED_SPAN, False)
    thin = max(RULED_MIN_PX, RULED_THIN * ink.shape[0])
    out, start = [], None
    for i, full in enumerate(across):
        if full and start is None:
            start = i
        elif not full and start is not None:
            if i - start <= thin:
                out.append((start + i - 1) / 2)
            start = None
    return out


def relabel_tables(page) -> int:
    """Relabels as tables the figure regions whose text is a table's (is_table), giving each the page's text cells
    inside it: TableFormer reads an OCR'd table's text from its region's cells. A region a table region already
    covers (TABLE_COVERED), or captioned as a figure (figure_captioned), is left alone. Returns how many."""
    tables = [c.bbox for c in page.predictions.layout.clusters if c.label == DocItemLabel.TABLE]
    relabelled = 0
    for cluster, cells, checks in figure_checks(page):
        if any(cluster.bbox.intersection_over_self(t) >= TABLE_COVERED for t in tables):
            continue
        if is_table(checks) and not figure_captioned(cluster, page.predictions.layout.clusters, page.size.height):
            cluster.label = DocItemLabel.TABLE
            cluster.cells = [cell for cell, _ in cells]
            relabelled += 1
    return relabelled


def _inside(cells, box, height: float) -> list:
    out = []
    for cell in cells:
        b = cell.rect.to_bounding_box().to_top_left_origin(height)
        if cell.text.strip() and box.l <= (b.l + b.r) / 2 <= box.r and box.t <= (b.t + b.b) / 2 <= box.b:
            out.append((cell, (b.l, b.t, b.r, b.b)))
    return out
