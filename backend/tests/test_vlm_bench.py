import json
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from reportlab.pdfgen.canvas import Canvas


def test_text_scores_use_reference_totals_and_count_regressions():
    from tools.vlm_bench import TextScores

    scores = TextScores()
    scores.add("aa  bb", "aa\nxx", "aa bb")
    scores.add("cc", "cc", "c")

    assert scores.summary() == {
        "scored": 2,
        "cer_before": 2 / 7,
        "cer_after": 1 / 7,
        "wer_before": 1 / 3,
        "wer_after": 1 / 3,
        "cer_regression_rate": 0.5,
        "wer_regression_rate": 0.5,
    }


def test_rasterized_pdf_preserves_page_geometry_and_has_no_native_text(tmp_path: Path):
    from tools.vlm_bench import rasterize

    source, scanned = tmp_path / "source.pdf", tmp_path / "scanned.pdf"
    canvas = Canvas(str(source), pagesize=(43.2, 88.4))
    canvas.drawString(3, 48, "Test")
    canvas.save()
    rasterize(source, scanned)

    with pdfium.PdfDocument(scanned) as pdf:
        page = pdf[0]
        assert page.get_size() == pytest.approx((43.2, 88.4))
        assert page.get_textpage().count_chars() == 0


def test_failed_benchmark_prints_only_failure_count(monkeypatch, capsys):
    from tools import vlm_bench

    def failed(_):
        print("fixture content")
        raise ValueError("model reply could contain document text")

    monkeypatch.setattr(vlm_bench, "benchmark", failed)
    assert vlm_bench.main(["--papers", "/public/papers"]) == 1
    output = capsys.readouterr()
    assert json.loads(output.out) == {"errors": 1}
    assert not output.err
