from types import SimpleNamespace

from docling.datamodel.base_models import Cluster
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docintel.parse.figures import looks_like_grid, relabel_tables


def box(l, t, r, b) -> BoundingBox:
    return BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.TOPLEFT)


def cell(l, t, r, b, text="1,200") -> TextCell:
    return TextCell(rect=BoundingRectangle.from_bounding_box(box(l, t, r, b)), text=text, orig=text, from_ocr=True)


def page(cells, *clusters, words=None):
    return SimpleNamespace(
        size=SimpleNamespace(height=800),
        cells=cells,
        parsed_page=SimpleNamespace(word_cells=words) if words is not None else None,
        predictions=SimpleNamespace(layout=SimpleNamespace(clusters=list(clusters))),
    )


def picture(l, t, r, b) -> Cluster:
    return Cluster(id=1, label=DocItemLabel.PICTURE, bbox=box(l, t, r, b), confidence=0.9, cells=[])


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


def test_a_chart_legend_keeps_its_figure():
    # marker and label per entry: a small grid in a large region that is mostly graphics
    legend = [cell(400, 120 + i * 20, 410, 130 + i * 20, "■") for i in range(3)]
    legend += [cell(415, 120 + i * 20, 470, 130 + i * 20, "Grants") for i in range(3)]
    region = picture(50, 100, 500, 400)
    assert relabel_tables(page(legend, region)) == 0
    assert region.label == DocItemLabel.PICTURE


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
