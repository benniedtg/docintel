"""Tables the layout model calls figures. Its detector labels some tables (ruled and merged-cell ones mostly) as
pictures, and TableFormer never sees those. A figure region whose text forms a grid is relabelled a table before
table recognition runs; tools/table_bench.py measures the rule (tables found, and false tables on charts)."""

import statistics

from docling_core.types.doc import DocItemLabel

# A grid: at least this many rows holding this many text boxes or more, and this many columns lined up across them.
GRID_ROWS = 3
GRID_COLS = 2
# A chart's legend or axis labels can form a grid too, but they leave most of the region to graphics and make few
# rows: a grid is a table when its text covers this share of the region, or when it has this many rows.
TABLE_TEXT_SHARE = 0.2
TABLE_MANY_ROWS = 6
# Prose in a figure (a boxed note, a bulleted list, a picture of a page in two columns) lines up in rows and columns
# too, but a table's cells are short: a grid is not a table when phrases of PROSE_WORDS words or more hold
# PROSE_SHARE of its text. Phrases: text boxes in a row less than PHRASE_GAP line heights apart (as in grid.py).
PROSE_WORDS = 5
PROSE_SHARE = 0.8
PHRASE_GAP = 0.45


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


def relabel_tables(page) -> int:
    """Relabels as tables the figure regions whose text is a table's (see TABLE_TEXT_SHARE and PROSE_SHARE), giving
    each the page's text cells inside it: TableFormer reads an OCR'd table's text from its region's cells. A PDF's
    own text comes as lines, which can hold a whole table row, so its words are checked; OCR'd text is checked as
    RapidOCR read it. Returns how many."""
    height = page.size.height
    words = page.parsed_page.word_cells if page.parsed_page is not None and page.parsed_page.word_cells else page.cells

    def inside(cells, box) -> list:
        out = []
        for cell in cells:
            b = cell.rect.to_bounding_box().to_top_left_origin(height)
            if cell.text.strip() and box.l <= (b.l + b.r) / 2 <= box.r and box.t <= (b.t + b.b) / 2 <= box.b:
                out.append((cell, (b.l, b.t, b.r, b.b)))
        return out

    relabelled = 0
    for cluster in page.predictions.layout.clusters:
        if cluster.label != DocItemLabel.PICTURE:
            continue
        box = cluster.bbox.to_top_left_origin(height)
        found = inside(words, box)
        boxes = [b for _, b in found]
        share = sum((r - l) * (b - t) for l, t, r, b in boxes) / ((box.r - box.l) * (box.b - box.t) or 1)
        rows = sum(len(r) >= GRID_COLS for r in text_rows(boxes))
        if (
            looks_like_grid(boxes)
            and (share >= TABLE_TEXT_SHARE or rows >= TABLE_MANY_ROWS)
            and prose_share([(b, cell.text.strip()) for cell, b in found]) < PROSE_SHARE
        ):
            cluster.label = DocItemLabel.TABLE
            cluster.cells = [cell for cell, _ in inside(page.cells, box)]
            relabelled += 1
    return relabelled
