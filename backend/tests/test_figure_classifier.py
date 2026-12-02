import io

from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel, DoclingDocument, ProvenanceItem, Size
from docling_core.types.doc import TableData
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.pdfgen import canvas

from docintel.parse.pipeline import parse_document


def test_numbered_figures_join_panels_and_recover_figure_captioned_tables():
    from docintel.parse import figure_classifier

    doc = DoclingDocument(name="captioned visuals")
    doc.add_page(page_no=1, size=Size(width=600, height=800))

    def box(l, t, r, b):
        return ProvenanceItem(page_no=1, charspan=(0, 0),
                              bbox=BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.TOPLEFT))

    left = doc.add_picture(prov=box(100, 55, 200, 160))
    left_caption = doc.add_text(DocItemLabel.CAPTION, "Figure 1: Two panels", prov=box(90, 185, 510, 200))
    right = doc.add_picture(prov=box(320, 50, 500, 170), caption=left_caption)
    strip = doc.add_picture(prov=box(110, 207, 260, 226))
    attention_caption = doc.add_text(DocItemLabel.CAPTION, "Figure 2. Attention heads", prov=box(90, 500, 510, 515))
    data = TableData(num_rows=0, num_cols=0, table_cells=[])
    attention = doc.add_table(data, prov=box(95, 240, 500, 489), caption=attention_caption)
    table_caption = doc.add_text(DocItemLabel.CAPTION, "Table 1. Measurements", prov=box(90, 700, 510, 710))
    table = doc.add_table(data, prov=box(95, 552, 500, 691), caption=table_caption)
    # The caption nodes are separate reading-order items after their visuals.
    doc.body.children = [node.get_ref() for node in (left, right, left_caption, strip, attention, attention_caption,
                                                      table, table_caption)]

    changes = figure_classifier.captioned_regions(doc, {1}, set())

    assert changes[left.self_ref].caption_text(doc) == left_caption.text
    assert changes[left.self_ref].prov[0].bbox == box(100, 50, 500, 170).bbox
    assert changes[right.self_ref] is None
    assert changes[strip.self_ref].caption_text(doc) == attention_caption.text
    assert changes[strip.self_ref].prov[0].bbox == box(95, 207, 500, 489).bbox
    assert changes[attention.self_ref] is None
    assert table.self_ref not in changes


def _chart_pdf() -> bytes:
    output = io.BytesIO()
    pdf = canvas.Canvas(output)
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(72, 720, "Freight volume by quarter")
    chart = VerticalBarChart()
    chart.x, chart.y, chart.width, chart.height = 40, 32, 365, 195
    chart.data = [[12, 24, 18, 30]]
    chart.categoryAxis.categoryNames = ["Q1", "Q2", "Q3", "Q4"]
    drawing = Drawing(420, 250)
    drawing.add(chart)
    drawing.drawOn(pdf, 74, 415)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(74, 400, "Figure 1. Freight volumes for four quarters.")
    pdf.save()
    return output.getvalue()


def test_the_pipeline_reads_a_preinstalled_bar_chart_classifier(tmp_path):
    from docintel.parse.figure_classifier import artifacts

    if artifacts() is None:
        import pytest

        pytest.skip("install the pinned figure model with python -m docintel.parse.figure_classifier")

    pdf = _chart_pdf()
    parsed = parse_document(
        pdf, "application/pdf", tmp_path, document_id="doc_test", job_id="job_test", classify_figures=True,
    )

    figures = [b for b in parsed.result.chunks[0].blocks if b.type == "Figure"]
    assert [b.figure_class for b in figures] == ["bar_chart"]


def test_a_figure_caption_decides_unless_the_table_reads_confidently():
    from docling_core.types.doc import TableCell

    from docintel.parse import figure_classifier

    doc = DoclingDocument(name="captioned table")
    doc.add_page(page_no=1, size=Size(width=600, height=800))

    def box(l, t, r, b):
        return ProvenanceItem(page_no=1, charspan=(0, 0),
                              bbox=BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.TOPLEFT))

    caption = doc.add_text(DocItemLabel.CAPTION, "Figure 4. Revenue by region", prov=box(90, 40, 510, 60))
    cells = [TableCell(text=f"{r}{c}", start_row_offset_idx=r, end_row_offset_idx=r + 1, start_col_offset_idx=c,
                       end_col_offset_idx=c + 1) for r in range(2) for c in range(2)]
    table = doc.add_table(TableData(num_rows=2, num_cols=2, table_cells=cells), prov=box(90, 70, 510, 400),
                          caption=caption)

    assert figure_classifier.captioned_regions(doc, {1}, {table.self_ref}) == {}
    figure = figure_classifier.captioned_regions(doc, {1}, set())[table.self_ref]
    assert figure.caption_text(doc) == caption.text
    assert figure.prov[0].bbox == table.prov[0].bbox
