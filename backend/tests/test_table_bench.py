from types import SimpleNamespace

import pypdfium2 as pdfium
import pytest

from docintel.parse import ingest
from tests.fixtures.make_fixtures import OUT, ground_truth
from tools.table_bench import (
    fast_orient_pages,
    script_of,
    split_of,
    summarize,
    teds,
    tree_from_cells,
    tree_from_html,
)

REFERENCE = """<table>
<tr><td></td><th>2024</th><th>2025</th></tr>
<tr><td colspan="3">Income</td></tr><tr></tr>
<tr><td>Sales</td><td>1,200</td><td>1,350</td></tr>
</table>"""


def cell(row, col, text, col_span=1):
    return SimpleNamespace(row=row, col=col, row_span=1, col_span=col_span, text=text)


def test_cells_matching_the_reference_score_one():
    # the empty top-left cell is not emitted, as a parse leaves it out
    cells = [cell(0, 1, "2024"), cell(0, 2, "2025"), cell(1, 0, "Income", col_span=3),
             cell(2, 0, "Sales"), cell(2, 1, "1,200"), cell(2, 2, " 1,350\n")]
    assert teds(tree_from_cells(cells), tree_from_html(REFERENCE)) == 1.0


def test_text_errors_cost_less_than_structure_errors():
    reference = tree_from_html(REFERENCE)
    typo = [cell(0, 1, "2024"), cell(0, 2, "2025"), cell(1, 0, "Incone", col_span=3),
            cell(2, 0, "Sales"), cell(2, 1, "1,200"), cell(2, 2, "1,350")]
    split = [cell(0, 1, "2024"), cell(0, 2, "2025"), cell(1, 0, "Income"),
             cell(2, 0, "Sales"), cell(2, 1, "1,200"), cell(2, 2, "1,350")]
    assert teds(tree_from_cells(typo), reference, structure_only=True) == 1.0
    assert 0.9 < teds(tree_from_cells(typo), reference) < 1.0
    assert teds(tree_from_cells(split), reference, structure_only=True) < 1.0
    assert teds(tree_from_cells(split), reference) < teds(tree_from_cells(typo), reference)


def test_html_without_a_table_gives_none():
    assert tree_from_html("<p>no table</p>") is None


def test_split_is_stable_and_about_half():
    names = [f"table-{i}" for i in range(1000)]
    dev = [n for n in names if split_of(n) == "dev"]
    assert 400 < len(dev) < 600
    assert [split_of(n) for n in names] == [split_of(n) for n in names]


def test_script_of_reference_text():
    assert script_of("Total revenue 2025") == "latin"
    assert script_of("Выручка всего 2025") == "cyrillic"
    assert script_of("営業収益 合計") == "cjk"
    assert script_of("2025 1,200") == "none"


# Speed summary


def _row(seconds: float, **profile: float) -> dict:
    return {"seconds": seconds, "table_s": 1.0, "profile": profile, "cpu_s": seconds * 2, "rss_mb": 900 + seconds}


def test_summary_gives_the_median_seconds_and_each_steps_mean_and_median():
    rows = [_row(60.0, ocr=30), _row(4.0, ocr=1.0, osd=0.5), _row(6.0, ocr=2.0), _row(12.0, ocr=6.0)]

    out = summarize(rows)

    assert out["seconds_median"] == 6.0  # the first file loads the models and is left out
    assert out["pages_within_5s"] == 1
    assert out["profile"]["ocr"] == {"mean": 3.0, "median": 2.0}
    assert out["profile"]["osd"] == {"mean": round(0.5 / 3, 3), "median": 0.0}  # a step a page skipped counts as 0
    assert out["cpu_s_per_page"] == round((8 + 12 + 24) / 3, 4)
    assert out["peak_rss_mb"] == 960.0  # the first file counts here


def test_summary_without_a_profile_has_no_profile_keys():
    out = summarize([{"seconds": 3.0, "table_s": 1.0}, {"seconds": 5.0, "table_s": 2.0}])

    assert out["seconds_median"] == 5.0 and out["pages_within_5s"] == 1
    assert "profile" not in out and "peak_rss_mb" not in out


# --prep fast (a prototype for ingest.py): same pages as orient_pages followed by deskew_pages


@pytest.mark.parametrize(
    ("name", "rotations"),
    [("digital.pdf", [0, 0]), ("rotated.pdf", [0, 0]), ("rotated_scans.pdf", [90, 180, 270]), ("sideways.pdf", [90, 270])],
)
def test_fast_prep_turns_pages_as_orient_pages_does(name, rotations):
    ground_truth()
    pdf = pdfium.PdfDocument((OUT / name).read_bytes())
    expected = ingest.orient_pages(pdfium.PdfDocument((OUT / name).read_bytes()))

    assert fast_orient_pages(pdf) == expected
    assert [p.get_rotation() for p in pdf] == rotations


def test_fast_prep_straightens_a_skewed_scan():
    ground_truth()
    pdf = pdfium.PdfDocument((OUT / "skewed.pdf").read_bytes())

    fast_orient_pages(pdf)

    assert len(pdf) == 1
    assert abs(ingest._skew_angle(pdf[0].render(scale=1).to_pil().convert("L"))) < ingest.MIN_SKEW_DEGREES


def test_fast_prep_leaves_straight_scans_and_digital_pages_alone():
    ground_truth()
    for name in ("digital.pdf", "scanned.pdf"):
        pdf = pdfium.PdfDocument((OUT / name).read_bytes())
        objects = [len(list(p.get_objects())) for p in pdf]
        fast_orient_pages(pdf)
        assert [len(list(p.get_objects())) for p in pdf] == objects
