from types import SimpleNamespace

from docling.datamodel.base_models import Cluster
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel
from docling_core.types.doc.page import BoundingRectangle, TextCell
from PIL import Image, ImageDraw

from lexer_studio.parse.figures import (
    RULED_SCALE,
    looks_like_grid,
    relabel_tables,
    ruled_grid,
)


def box(l, t, r, b) -> BoundingBox:
    return BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.TOPLEFT)


def cell(l, t, r, b, text="1,200") -> TextCell:
    return TextCell(rect=BoundingRectangle.from_bounding_box(box(l, t, r, b)), text=text, orig=text, from_ocr=True)


def page(cells, *clusters, words=None, image=None):
    return SimpleNamespace(
        size=SimpleNamespace(height=800),
        get_image=lambda scale, cropbox: image,
        cells=cells,
        parsed_page=SimpleNamespace(word_cells=words) if words is not None else None,
        predictions=SimpleNamespace(layout=SimpleNamespace(clusters=list(clusters))),
    )


def picture(l, t, r, b) -> Cluster:
    return Cluster(id=1, label=DocItemLabel.PICTURE, bbox=box(l, t, r, b), confidence=0.9, cells=[])


def caption(l, t, r, b, text) -> Cluster:
    return Cluster(id=3, label=DocItemLabel.CAPTION, bbox=box(l, t, r, b), confidence=0.9, cells=[cell(l, t, r, b, text)])


def grid_cells(rows=4) -> list[TextCell]:
    # a label column and two number columns, 4 rows, filling a fair share of a 300 x 90 region
    out = []
    for i in range(rows):
        y = 105 + i * 20
        out += [cell(60, y, 140, y + 12, "Revenue"), cell(200, y, 260, y + 12), cell(290, y, 350, y + 12)]
    return out


def test_text_lines_in_rows_and_columns_look_like_a_grid():
    # a label column on the left, two columns of right-aligned numbers of different widths
    boxes = []
    for i in range(4):
        y = 100 + i * 20
        boxes += [(50, y, 120, y + 10), (200 - (i % 2) * 8, y, 240, y + 10), (300 - (i % 3) * 6, y, 340, y + 10)]
    assert looks_like_grid(boxes)


def test_chart_labels_do_not_look_like_a_grid():
    boxes = [(60 + i * 50, 300, 90 + i * 50, 310) for i in range(6)]  # category labels under the x axis
    boxes += [(20, 100 + i * 40, 40, 110 + i * 40) for i in range(5)]  # ticks beside the y axis
    boxes += [(400, 100 + i * 15, 460, 110 + i * 15) for i in range(3)]  # legend entries
    assert not looks_like_grid(boxes)


def test_a_figure_whose_text_is_a_grid_becomes_a_table_with_that_text():
    cells = grid_cells()
    region = picture(50, 100, 360, 190)
    assert relabel_tables(page(cells, region)) == 1
    assert region.label == DocItemLabel.TABLE
    assert region.cells == cells


def test_a_figure_over_a_table_region_stays_a_figure():
    """The layout model gave the table a table region too: relabelling the figure would make the table twice."""
    region = picture(50, 100, 360, 190)
    table = Cluster(id=2, label=DocItemLabel.TABLE, bbox=box(55, 98, 365, 185), confidence=0.9, cells=[])
    assert relabel_tables(page(grid_cells(), region, table)) == 0
    assert region.label == DocItemLabel.PICTURE


def test_a_chart_legend_keeps_its_figure():
    # marker and label per entry: a small grid in a large region that is mostly graphics
    legend = [cell(400, 120 + i * 20, 410, 130 + i * 20, "■") for i in range(3)]
    legend += [cell(415, 120 + i * 20, 470, 130 + i * 20, "Grants") for i in range(3)]
    region = picture(50, 100, 500, 400)
    assert relabel_tables(page(legend, region)) == 0
    assert region.label == DocItemLabel.PICTURE


def test_a_panelled_charts_axis_labels_keep_its_figure():
    # two charts side by side: their y-axis ticks line up in 8 rows of 2, but cover little of the region
    ticks = []
    for i in range(8):
        y = 110 + i * 45
        ticks += [cell(60, y, 80, y + 8, "0.5"), cell(310, y, 330, y + 8, "0.5")]
    region = picture(50, 100, 550, 480)
    assert relabel_tables(page(ticks, region)) == 0
    assert region.label == DocItemLabel.PICTURE


def test_a_figure_captioned_as_a_figure_keeps_its_figure():
    region = picture(50, 100, 360, 190)
    assert relabel_tables(page(grid_cells(), region, caption(50, 196, 360, 208, "Figure 2. Revenue by year"))) == 0
    assert region.label == DocItemLabel.PICTURE


def test_a_figure_captioned_as_a_table_still_becomes_a_table():
    region = picture(50, 100, 360, 190)
    assert relabel_tables(page(grid_cells(), region, caption(50, 84, 360, 96, "Table 2. Revenue by year"))) == 1


def test_a_figure_without_text_keeps_its_figure():
    region = picture(50, 100, 360, 190)
    assert relabel_tables(page([], region)) == 0
    assert region.label == DocItemLabel.PICTURE


def test_a_pdfs_own_text_is_checked_by_word():
    # the PDF's text lines hold whole rows (one box each, no grid); its words make the grid
    lines = [cell(60, 105 + i * 20, 350, 117 + i * 20, "Revenue 1,200 1,200") for i in range(4)]
    region = picture(50, 100, 360, 190)
    assert relabel_tables(page(lines, region, words=grid_cells())) == 1
    assert region.cells == lines


def test_a_picture_of_a_page_in_two_columns_keeps_its_figure():
    # OCR'd lines of prose side by side: rows and aligned columns, but every line is a run of words
    lines = []
    for i in range(8):
        y = 105 + i * 12
        lines += [cell(60, y, 200, y + 9, "harbour survey depot route freight"),
                  cell(220, y, 360, y + 9, "season network ledger quarter station")]
    region = picture(50, 100, 370, 205)
    assert relabel_tables(page(lines, region)) == 0
    assert region.label == DocItemLabel.PICTURE


def test_a_bulleted_note_keeps_its_figure():
    # a PDF's words: a column of bullets beside sentences, the words of each sentence a phrase
    words = []
    for i in range(5):
        y = 105 + i * 14
        words.append(cell(60, y, 64, y + 10, "•"))
        words += [cell(74 + j * 40, y, 110 + j * 40, y + 10, "route") for j in range(7)]
    region = picture(50, 100, 360, 180)
    assert relabel_tables(page(words, region, words=words)) == 0
    assert region.label == DocItemLabel.PICTURE


# Ruled grids, drawn at RULED_SCALE: a 300 x 120 point region, its top-left corner at (50, 100) on the page


def drawing(lines=(), bars=()) -> Image.Image:
    image = Image.new("RGB", (int(300 * RULED_SCALE), int(120 * RULED_SCALE)), "white")
    draw = ImageDraw.Draw(image)
    for x0, y0, x1, y1 in (*lines, *bars):
        draw.rectangle([v * RULED_SCALE for v in (x0, y0, x1, y1)], fill="black")
    return image


def ruled(rows=3, cols=4) -> list[tuple]:
    """Lines of a ruled table filling the region, 1 point thick (region coordinates)."""
    out = [(10, 10 + i * 100 / (rows - 1), 290, 11 + i * 100 / (rows - 1)) for i in range(rows)]
    return out + [(10 + j * 280 / (cols - 1), 10, 11 + j * 280 / (cols - 1), 111) for j in range(cols)]


def page_boxes(*cells) -> list[tuple]:
    return [(50 + l, 100 + t, 50 + r, 100 + b) for l, t, r, b in cells]


def test_a_ruled_table_with_little_text_is_a_grid():
    codes = page_boxes((20, 20, 40, 30), (110, 20, 130, 30), (200, 70, 220, 80))  # most cells empty
    assert ruled_grid(drawing(ruled()), codes, 50, 100)
    region = picture(50, 100, 350, 220)
    cells = [cell(*b, text="A1") for b in codes]
    assert relabel_tables(page(cells, region, image=drawing(ruled()))) == 1


def test_a_bar_chart_with_gridlines_is_not_a_grid():
    gridlines = [(10, 10 + i * 25, 290, 11 + i * 25) for i in range(5)]
    bars = [(40 + i * 60, 30, 70 + i * 60, 111) for i in range(4)]  # 30 points wide: not lines
    labels = page_boxes(*[(45 + i * 60, 112, 65 + i * 60, 119) for i in range(4)])
    assert not ruled_grid(drawing(gridlines, bars), labels, 50, 100)


def test_a_chart_ruled_both_ways_with_its_labels_outside_is_not_a_grid():
    grid = [(30, 10 + i * 30, 290, 11 + i * 30) for i in range(4)]
    grid += [(30 + j * 65, 10, 31 + j * 65, 101) for j in range(5)]
    labels = page_boxes(*[(5, 8 + i * 30, 25, 14 + i * 30) for i in range(4)], *[(25 + j * 65, 104, 40 + j * 65, 112)
                                                                               for j in range(5)])
    assert not ruled_grid(drawing(grid), labels, 50, 100)


def test_a_boxed_note_is_not_a_grid():
    frame = [(10, 10, 290, 11), (10, 110, 290, 111), (10, 10, 11, 111), (289, 10, 290, 111)]
    text = page_boxes(*[(20, 20 + i * 15, 280, 30 + i * 15) for i in range(5)])
    assert not ruled_grid(drawing(frame), text, 50, 100)
