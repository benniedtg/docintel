"""Page text cleanup before Docling's models run: dot leaders (engine._without_leaders) and table boxes grown to
whole lines (engine._grow_tables). End to end: test_parse_fixtures.test_contents_page_with_unmapped_leaders_*."""

from types import SimpleNamespace

from docling.datamodel.base_models import Cluster
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel
from docling_core.types.doc.page import BoundingRectangle, TextCell

from lexer_studio.parse import engine

HEIGHT = 792.0


def _cell(text: str, l: float, t: float, r: float, b: float) -> TextCell:
    box = BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.TOPLEFT)
    return TextCell(rect=BoundingRectangle.from_bounding_box(box), text=text, orig=text, from_ocr=False)


def _page(lines: list[TextCell], words: list[TextCell]) -> SimpleNamespace:
    return SimpleNamespace(textline_cells=lines, word_cells=words)


def test_leaders_go_from_contents_lines_and_their_words():
    page = _page(
        [_cell("Our network ���� 12", 72, 100, 470, 112),
         _cell("Appendices \x08����xi", 72, 124, 470, 136),
         _cell("Glossary . . . . . 121", 72, 148, 470, 160)],
        [_cell("Our", 72, 100, 92, 112), _cell("network", 95, 100, 140, 112),
         _cell("����", 146, 100, 450, 112), _cell("12", 456, 100, 470, 112),
         _cell("Appendices", 72, 124, 130, 136), _cell("\x08����xi", 136, 124, 470, 136),
         _cell("Glossary", 72, 148, 120, 160), _cell(". . . . .", 126, 148, 450, 160), _cell("121", 452, 148, 470, 160)],
    )

    assert engine._without_leaders(page)

    assert [c.text for c in page.textline_cells] == ["Our network 12", "Appendices xi", "Glossary 121"]
    assert [c.text for c in page.word_cells] == ["Our", "network", "12", "Appendices", "xi", "Glossary", "121"]


def test_unmapped_text_elsewhere_is_left_to_grade_the_page_poor():
    lines = [_cell("Revenue �����", 72, 100, 300, 112),  # no page number: not a contents line
             _cell("��� 2026 ����", 72, 124, 300, 136)]
    words = [_cell("Revenue", 72, 100, 120, 112), _cell("�����", 126, 100, 300, 112)]
    page = _page(lines, list(words))

    assert not engine._without_leaders(page)
    assert [c.text for c in page.textline_cells] == ["Revenue �����", lines[1].text]
    assert page.word_cells == words


def _cluster(id_: int, label: DocItemLabel, box: tuple[float, float, float, float], cells: list[TextCell]) -> Cluster:
    l, t, r, b = box
    bbox = BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.TOPLEFT)
    return Cluster(id=id_, label=label, bbox=bbox, confidence=0.9, cells=cells)


def _layout(clusters: list[Cluster]) -> SimpleNamespace:
    return SimpleNamespace(size=SimpleNamespace(height=HEIGHT),
                           predictions=SimpleNamespace(layout=SimpleNamespace(clusters=clusters)))


def test_a_table_box_that_cuts_its_last_line_grows_to_hold_it():
    rows = [_cell(f"Entry {i} {i * 10}", 72, 100 + i * 24, 470, 112 + i * 24) for i in range(5)]
    table = _cluster(1, DocItemLabel.DOCUMENT_INDEX, (70, 98, 472, 205), rows)  # the last row is 196-208
    page = _layout([table])

    engine._grow_tables(page)

    assert table.bbox.b == 208 and (table.bbox.l, table.bbox.t, table.bbox.r) == (70, 98, 472)


def test_text_regions_cut_by_a_table_join_it_and_others_stay():
    rows = [_cell(f"Entry {i} {i * 10}", 72, 100 + i * 24, 470, 112 + i * 24) for i in range(4)]
    cut = _cell("Index 128", 72, 196, 470, 208)  # 7 of its 12 points inside the table's box
    below = _cell("Footer text", 72, 230, 300, 242)
    narrow = _cell("A margin note beside the table", 400, 196, 560, 208)  # inside the box's height, not its width
    table = _cluster(1, DocItemLabel.TABLE, (70, 98, 472, 203), rows)
    clusters = [table, _cluster(2, DocItemLabel.TEXT, (72, 196, 470, 208), [cut]),
                _cluster(3, DocItemLabel.TEXT, (72, 230, 300, 242), [below]),
                _cluster(4, DocItemLabel.TEXT, (400, 196, 560, 208), [narrow])]
    page = _layout(clusters)

    engine._grow_tables(page)

    assert [c.id for c in page.predictions.layout.clusters] == [1, 3, 4]
    assert table.cells[-1] is cut and table.bbox.b == 208
