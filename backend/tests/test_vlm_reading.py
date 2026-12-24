import io
import json
from contextlib import closing

import httpx
import pypdfium2 as pdfium
import pytest
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from lexer_studio import schema
from lexer_studio.gpu import models


@pytest.fixture
def vlm():
    from lexer_studio.parse import vlm

    return vlm


def _block(kind, content, source=None, text_source=None, figure_class=None, confidence="low"):
    return schema.Block(
        id=f"p1-{kind.lower()}", type=kind, content=content, confidence=confidence, figure_class=figure_class,
        granular_confidence=schema.GranularConfidence(
            parse_confidence=0.6, weakest_source=source, text_source=text_source,
        ),
        bbox=schema.BBox(left=0.1, top=0.2, width=0.2, height=0.15, page=1, original_page=1),
    )


def test_selects_text_and_table_weakness_independently(vlm):
    text = _block("Text", "Br0ken", "text", "native")
    layout = _block("Text", "Valid", "layout")
    native_table = _block("Table", "Native", "text", "native")
    ocr_table = _block("Table", "OCR", "text", "ocr")
    order_table = _block("Table", "Scrambled", "table")
    chart = _block("Figure", "Chart caption", figure_class="bar_chart", confidence="high")
    logo = _block("Figure", "Logo caption", figure_class="QR code")
    result = schema.ParseResponse.model_construct(result=schema.FullResult(chunks=[schema.Chunk(
        content="", embed="", blocks=[text, layout, native_table, ocr_table, order_table, chart, logo],
    )]))
    assert vlm.candidates(result, schema.EnhanceConfig(correct=["text", "table"])) == [
        text, ocr_table, order_table, chart,
    ]
    assert vlm.candidates(result, schema.EnhanceConfig(summarize_figures=False, correct=["figure"])) == []


def test_text_reread_keeps_original_and_scores_agreement(vlm, model_server):
    text = _block("Text", "The plarmed date", "text", "ocr")
    model_server.reply = lambda body: "The planned date"
    assert vlm.read_block(text, b"crop", schema.EnhanceConfig(correct=["text"]))
    assert text.content == "The planned date"
    assert text.vlm.before == "The plarmed date"
    assert text.vlm.agreement == pytest.approx(0.875)
    assert text.granular_confidence.parse_confidence == pytest.approx(0.6065, abs=0.0005)
    assert text.confidence == "low"


def test_text_reread_cannot_erase_inline_math(vlm, model_server):
    text = _block("Text", r"The plarmed value is \(x^{2}\)", "text", "ocr")
    model_server.reply = lambda body: "The planned value is x²"
    before = text.model_copy(deep=True)
    assert not vlm.read_block(text, b"crop", schema.EnhanceConfig(correct=["text"]))
    assert text == before


@pytest.mark.parametrize("summarize", [False, True])
def test_figure_reread_keeps_caption_in_provenance(vlm, model_server, summarize):
    figure = _block("Figure", "Figure 1. Quarterly results", figure_class="Bar Chart")
    model_server.reply = lambda body: json.dumps({
        "description": "Revenue rises in the second quarter." if summarize else None,
        "figure_text": "Revenue",
        "chart": {"columns": ["Quarter", "Revenue"], "rows": [["Q1", "4"], ["Q2", "6"]]},
    })
    assert vlm.read_block(
        figure, b"crop", schema.EnhanceConfig(summarize_figures=summarize, correct=["figure"]),
    )
    assert figure.content == ("Revenue rises in the second quarter." if summarize else "Figure 1. Quarterly results")
    assert figure.vlm.before == "Figure 1. Quarterly results"
    assert figure.vlm.agreement is None
    assert figure.figure_text == "Revenue"
    assert figure.chart.rows == [["Q1", "4"], ["Q2", "6"]]


def test_figure_transcription_uses_a_bounded_schema_and_excludes_its_caption(vlm, model_server):
    caption = "Figure 1. Lines of text and highlighted links."
    figure = _block("Figure", caption)

    def reply(body):
        schema = body["structured_outputs"]["json"]["properties"]
        assert schema["description"]["maxLength"] > 0
        assert schema["figure_text"]["maxLength"] < body["max_tokens"]
        return json.dumps({"description": "Colored lines connect words.", "figure_text": caption, "chart": None})

    model_server.reply = reply
    assert vlm.read_block(figure, b"crop", schema.EnhanceConfig())
    assert figure.description == "Colored lines connect words."
    assert not figure.figure_text


def test_token_limit_keeps_complete_figure_fields_only(vlm, monkeypatch):
    figure = _block("Figure", "Figure 1. Quarterly results", figure_class="bar_chart")
    reply = models.Reply(
        text='{"description":"Four bars compare quarterly results.","figure_text":"Quarter",'
             '"chart":{"columns":["Quarter","Value"],"rows":[["Q1","4"],',
        mean_logprob=-0.2, finish_reason="length", prompt_tokens=500, completion_tokens=1536,
    )
    monkeypatch.setattr(models, "chat", lambda *args, **kwargs: reply)

    assert vlm.read_block(figure, b"crop", schema.EnhanceConfig(correct=["figure"]))
    assert figure.description == "Four bars compare quarterly results."
    assert figure.figure_text == "Quarter"
    assert figure.chart is None
    assert figure.vlm.before == "Figure 1. Quarterly results"


def test_rotated_table_reread_accepts_grid_only_with_region_agreement(vlm, model_server):
    table = _block("Table", "Key 9 Name North", "table")
    model_server.reply = lambda body: (
        '<table><tr><th colspan="2">Name</th></tr><tr><td>North</td><td>9</td></tr></table>'
    )
    assert vlm.read_block(
        table, b"crop", schema.EnhanceConfig(correct=["table"]), region_text="Name North 9",
    )
    assert [(cell.row, cell.col, cell.col_span, cell.text, cell.bbox) for cell in table.cells] == [
        (0, 0, 2, "Name", None), (1, 0, 1, "North", None), (1, 1, 1, "9", None),
    ]
    assert table.table_format == "markdown"
    assert "| North" in table.content
    assert table.vlm.before == "Key 9 Name North"
    assert table.vlm.agreement == 1


@pytest.mark.parametrize("reply", [
    "North 9",
    '<table><tr><td colspan="2">North 9</td></tr><tr><td></td></tr></table>',
    "<table><tr><td>West</td><td>184</td></tr></table>",
])
def test_invalid_or_disagreeing_table_keeps_base_grid(vlm, model_server, reply):
    table = _block("Table", "North 9", "table")
    before = table.model_copy(deep=True)
    model_server.reply = lambda body: reply
    assert not vlm.read_block(table, b"crop", schema.EnhanceConfig(correct=["table"]))
    assert table == before


def test_context_limit_skips_table_but_outages_escape(vlm, model_server, monkeypatch):
    table = _block("Table", "North 9", "table")
    before = table.model_copy(deep=True)
    config = schema.EnhanceConfig(correct=["table"])
    monkeypatch.setattr(models, "transport", httpx.MockTransport(lambda request: httpx.Response(
        400, json={"error": {"message": "This model's maximum context length is 8192 tokens."}},
    )))
    assert not vlm.read_block(table, b"crop", config)
    assert table == before

    monkeypatch.setattr(models, "transport", httpx.MockTransport(lambda request: httpx.Response(503)))
    with pytest.raises(models.ModelServerUnavailable):
        vlm.read_block(table, b"crop", config)


def test_crop_uses_rotated_page_display_bbox(vlm):
    source = io.BytesIO()
    canvas = Canvas(source, pagesize=(120, 80))
    canvas.setFillColorRGB(1, 0, 0)
    canvas.rect(20, 40, 24, 24, stroke=0, fill=1)
    canvas.save()
    bbox = schema.BBox(left=0.5, top=20 / 120, width=0.3, height=0.2, page=1, original_page=1)
    with pdfium.PdfDocument(source.getvalue()) as pdf, closing(pdf.get_page(0)) as page:
        page.set_rotation(90)
        crop = vlm.crop_png(pdf, bbox)
    with Image.open(io.BytesIO(crop)) as image:
        assert 60 <= image.width <= 64 and 60 <= image.height <= 64
        assert image.getpixel((0, 0)) == (255, 255, 255)
        assert image.getpixel((image.width // 2, image.height // 2)) == (255, 0, 0)


def test_native_region_uses_printed_reading_order(vlm):
    source = io.BytesIO()
    canvas = Canvas(source, pagesize=(200, 200))
    canvas.translate(125, 20)
    canvas.rotate(90)
    canvas.drawString(70, 40, "9")
    canvas.drawString(0, 60, "Name")
    canvas.drawString(0, 40, "North")
    canvas.drawString(70, 60, "Count")
    canvas.save()
    bbox = schema.BBox(left=0.25, top=0.35, width=0.25, height=0.6, page=1, original_page=1)
    with pdfium.PdfDocument(source.getvalue()) as pdf:
        assert vlm.native_region_text(pdf, bbox) == "Name Count North 9"


def test_a_text_reread_that_disagrees_keeps_the_original(vlm, model_server):
    text = _block("Text", "Total due 4,210.55 by 30 June", "text", "ocr")
    before = text.model_copy(deep=True)
    model_server.reply = lambda body: "I cannot read this image."
    assert not vlm.read_block(text, b"crop", schema.EnhanceConfig(correct=["text"]))
    assert text == before


def test_a_read_may_take_as_long_as_its_reply_needs(vlm, monkeypatch):
    waits = []

    def chat(*args, timeout_s, max_tokens, **kwargs):
        waits.append((max_tokens, timeout_s))
        return models.Reply(text="", mean_logprob=None, finish_reason="stop", prompt_tokens=1, completion_tokens=1)

    monkeypatch.setattr(models, "chat", chat)
    table = _block("Table", "North 9", "table")
    config = schema.EnhanceConfig(correct=["table"])
    vlm.read_block(table, b"crop", config)
    vlm.read_block(table, b"crop", config, timeout_s=5.0)  # what is left of the chunk's guard
    assert waits == [(3072, 3072 / vlm.READ_TOKENS_PER_S), (3072, 5.0)]
