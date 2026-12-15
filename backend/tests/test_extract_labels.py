"""tools/extract_labels.py: Tier B labels, placed through the text layer of generated PDFs. Everything in tmp_path."""

import json
from pathlib import Path

import pytest
from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from tests.inherited_box import page_tree_sized_pdf
from tools.eval_extract import score_document
from tools.extract_labels import ABOUT, ABOUT_HAND, Pdf, run

W, H = letter
SCHEMA = {
    "type": "object",
    "properties": {
        "total": {"type": "number"},
        "name": {"type": "string"},
        "address": {"type": "string"},
        "date": {"type": ["string", "null"], "format": "date"},
        "count": {"type": "integer"},
        "paid": {"type": "boolean"},
        "memo": {"type": ["string", "null"]},
        "other": {"type": ["string", "null"]},
    },
}
Page = list[tuple[float, float, str]]  # x, y (pdf points, bottom left), text


def make_pdf(path: Path, pages: list[Page], rotate: tuple[int, ...] = ()) -> None:
    c = Canvas(str(path), pagesize=letter, invariant=1)
    for i, page in enumerate(pages):
        for x, y, text in page:
            c.setFont("Helvetica", 10)
            c.drawString(x, y, text)
        if i in rotate:
            c.setPageRotation(90)
        c.showPage()
    c.save()


def make_docx(path: Path, paragraphs=(), cells=(), header: str = "") -> None:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if cells:
        table = doc.add_table(rows=1, cols=len(cells))
        for cell, text in zip(table.rows[0].cells, cells):
            cell.text = text
    if header:
        doc.sections[0].header.paragraphs[0].text = header
    doc.save(str(path))


def field(value, printed, quote, **kw) -> dict:
    return {"value": value, "printed": printed, "quote": quote, **kw}


def setup(tmp_path: Path, pages: list[Page], fields: dict, decoys=None, absent=(), why=None, doc_id="d1",
          docx=("Total is 1,234.50 and Acme Pty Ltd",), cells=(), rotate=(), split="dev", kind="accounting",
          raw_sources=None, unlabelled=None) -> Path:
    for sub in ("pdfs", "structured", "schemas", "sources", "labels"):
        (tmp_path / sub).mkdir(exist_ok=True)
    make_pdf(tmp_path / "pdfs" / f"{doc_id}.pdf", pages, rotate)
    make_docx(tmp_path / "structured" / f"{doc_id}.docx", docx, cells)
    entry = {"id": doc_id, "field": kind, "split": split, "title": "t", "pages": len(pages),
             "pdf": {"url": "u", "bytes": 1}, "structured": [{"url": "u", "kind": "docx", "bytes": 1}]}
    manifest = tmp_path / "manifest.json"
    entries = json.loads(manifest.read_text()) if manifest.exists() else []
    manifest.write_text(json.dumps(entries + [entry]))
    (tmp_path / "schemas" / f"{kind}.json").write_text(json.dumps(SCHEMA))
    unlabelled = unlabelled or {}
    absent = list(absent) + [p for p in SCHEMA["properties"] if p not in fields and p not in absent
                             and p not in unlabelled]
    sources = {"version": 1, "doc": doc_id, "fields": fields, "decoys": decoys or {}, "absent": absent,
               "absent_why": {p: (why or {}).get(p, "not stated") for p in absent}, "unlabelled": unlabelled}
    if raw_sources:
        sources.update(raw_sources)
    (tmp_path / "sources" / f"{doc_id}.json").write_text(json.dumps(sources))
    return tmp_path


def labels(tmp_path: Path, doc_id="d1") -> dict | None:
    f = tmp_path / "labels" / f"{doc_id}.json"
    return json.loads(f.read_text()) if f.exists() else None


def built(tmp_path: Path, doc_id="d1") -> dict | None:
    run(tmp_path)
    return labels(tmp_path, doc_id)


def one(tmp_path: Path, doc_id="d1"):
    return next(r for r in run(tmp_path, [doc_id]) if r["entry"]["id"] == doc_id)


# ---- placement ----


def test_placed_at_known_coordinates(tmp_path):
    setup(tmp_path, [[(72, 600, "Total 1,234.50")]], {"total": field(1234.5, "1,234.50", "1,234.50")})
    f = built(tmp_path)["fields"]["total"]
    left = (72 + stringWidth("Total ", "Helvetica", 10)) / W
    right = (72 + stringWidth("Total 1,234.50", "Helvetica", 10)) / W
    assert f["page"] == 1
    assert f["bbox"][0] == pytest.approx(left, abs=0.01) and f["bbox"][2] == pytest.approx(right, abs=0.01)
    assert (f["bbox"][1] + f["bbox"][3]) / 2 == pytest.approx((H - 603) / H, abs=0.01)


def test_two_line_address(tmp_path):
    page = [(72, 700, "12 Harbour Road"), (72, 688, "Northwind NSW 2000"), (300, 688, "Northwind NSW 2000 elsewhere")]
    setup(tmp_path, [page], {"address": field("12 Harbour Road, Northwind NSW 2000",
                                              "12 Harbour Road\nNorthwind NSW 2000", "12 Harbour Road")},
          docx=("12 Harbour Road, Northwind",))
    f = built(tmp_path)["fields"]["address"]
    assert f["bbox"][1] < (H - 700) / H and f["bbox"][3] > (H - 690) / H  # spans both lines
    assert f["bbox"][2] < 0.5  # the line on the left, not the one at x=300


def test_page_and_anchor_tell_equal_numbers_apart(tmp_path):
    pages = [[(72, 700, "Revenue 500.00"), (72, 650, "Costs 500.00")], [(72, 700, "Revenue 500.00")]]
    fields = {"total": field(500.0, "500.00", "500.00", page=2),
              "count": field(500, "500.00", "500.00", anchor="Costs")}
    setup(tmp_path, pages, fields, docx=("500.00",))
    result = built(tmp_path)["fields"]
    assert result["total"]["page"] == 2
    assert result["count"]["page"] == 1 and result["count"]["bbox"][1] == pytest.approx((H - 650 - 9) / H, abs=0.01)


def test_ambiguous_counted_and_still_placed(tmp_path):
    setup(tmp_path, [[(72, 700, "500.00"), (72, 600, "500.00")]], {"total": field(500.0, "500.00", "500.00")},
          docx=("500.00",))
    r = one(tmp_path)
    assert r["info"]["counts"]["ambiguous"] == 1 and r["info"]["counts"]["fields_placed"] == 1
    assert labels(tmp_path)["fields"]["total"]["bbox"][1] < (H - 650) / H  # the first, upper one


def test_rotated_page_dropped(tmp_path):
    setup(tmp_path, [[(72, 700, "Hello 1,234.50")]], {"total": field(1234.5, "1,234.50", "1,234.50")}, rotate=(0,))
    r = one(tmp_path)
    assert r["info"]["counts"]["unplaced"] == 1 and labels(tmp_path) is None


# ---- sourcing ----


def test_docx_paragraph_and_table_cell_and_header(tmp_path):
    fields = {
        "total": field(1234.5, "1,234.50", "Total  IS 1,234.50"),
        "name": field("Acme Pty Ltd", "Acme Pty Ltd", "acme pty ltd in a cell"),
        "memo": field("Ref-9", "Ref-9", "Header Ref-9"),
    }
    setup(tmp_path, [[(72, 700, "1,234.50 Acme Pty Ltd Ref-9")]], fields, docx=("Total is 1,234.50",),
          cells=("Acme Pty Ltd in a cell",))
    make_docx(tmp_path / "structured" / "d1.docx", ["Total is 1,234.50"], ("Acme Pty Ltd in a cell",), "Header Ref-9")
    c = one(tmp_path)["info"]["counts"]
    assert c["fields_placed"] == 3 and c["unsourced"] == 0


def test_multi_part_docx(tmp_path):
    setup(tmp_path, [[(72, 700, "1,234.50 Acme Pty Ltd")]],
          {"total": field(1234.5, "1,234.50", "second part total 1,234.50"),
           "name": field("Acme Pty Ltd", "Acme Pty Ltd", "first part Acme Pty Ltd")})
    for n, text in ((1, "first part Acme Pty Ltd"), (2, "second part total 1,234.50")):
        make_docx(tmp_path / "structured" / f"d1-part{n:02d}.docx", [text])
    (tmp_path / "structured" / "d1.docx").unlink()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest[0]["structured"] = [{"url": "u", "kind": "docx", "bytes": 1}] * 2
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert one(tmp_path)["info"]["counts"]["fields_placed"] == 2


def test_latex_quote_with_markup(tmp_path):
    tex = tmp_path / "paper"
    tex.mkdir()
    (tex / "main.tex").write_text("We report \\textbf{accuracy of 91.5} on the test set.\n")
    setup(tmp_path, [[(72, 700, "accuracy 91.5 %")]], {"total": field(91.5, "91.5", "accuracy of 91.5 on the test")})
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest[0]["pdf"] = {"path": str(tmp_path / "pdfs" / "d1.pdf")}
    manifest[0]["structured"] = [{"path": str(tex), "kind": "latex"}]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert one(tmp_path)["info"]["counts"]["fields_placed"] == 1  # only the converted text holds the quote


def test_json_part_beside_latex(tmp_path):
    tex = tmp_path / "paper"
    tex.mkdir()
    (tex / "main.tex").write_text("We report results.\n")
    meta = tmp_path / "chosen.json"
    meta.write_text(json.dumps([{"id": "2401.00001", "year": 2024}]))
    fields = {"count": field(2024, "2024", '"year": 2024'), "total": field(91.5, "91.5", "never in either")}
    setup(tmp_path, [[(72, 700, "published 2024 91.5")]], fields)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest[0]["pdf"] = {"path": str(tmp_path / "pdfs" / "d1.pdf")}
    manifest[0]["structured"] = [{"path": str(tex), "kind": "latex"}, {"path": str(meta), "kind": "json"}]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    c = one(tmp_path)["info"]["counts"]
    assert c["fields_placed"] == 1 and c["unsourced"] == 1  # the year is found only in the json


def test_pdf_kind_checks_quotes_against_the_text_layer(tmp_path):
    fields = {"total": field(1234.5, "1,234.50", "Total 1,234.50"),
              "name": field("Acme Pty Ltd", "Acme Pty Ltd", "never written anywhere")}
    setup(tmp_path, [[(72, 700, "Total 1,234.50"), (72, 650, "Acme Pty Ltd")]], fields)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest[0]["structured"] = [{"kind": "pdf", "note": "no structured version"}]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "structured" / "d1.docx").unlink()  # a pdf entry has no structured file
    r = one(tmp_path)
    assert r["info"]["counts"]["unsourced"] == 1 and r["info"]["counts"]["fields_placed"] == 1
    setup(tmp_path, [[(72, 700, "Total 1,234.50")]], {"total": fields["total"]}, doc_id="d2")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest[1]["structured"] = [{"kind": "pdf"}]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert built(tmp_path, "d2")["about"] == ABOUT_HAND


def test_docx_entry_keeps_the_structured_about(tmp_path):
    setup(tmp_path, [[(72, 700, "1,234.50")]], {"total": field(1234.5, "1,234.50", "1,234.50")}, docx=("1,234.50",))
    assert built(tmp_path)["about"] == ABOUT != ABOUT_HAND


# ---- drops ----


def test_drops_are_counted_by_reason(tmp_path):
    fields = {
        "total": field(1234.5, "1,234.50", "1,234.50"),
        "name": field("Acme Pty Ltd", "Acme Pty Ltd", "never written in the document"),
        "count": field(77, "88", "Total"),  # printed text does not hold the value
        "memo": field("Ref-9", "Ref-9", "Total"),  # not in the PDF
    }
    setup(tmp_path, [[(72, 700, "1,234.50 Acme Pty Ltd 88")]], fields, docx=("Total is 1,234.50",))
    c = one(tmp_path)["info"]["counts"]
    assert (c["fields"], c["fields_placed"], c["unsourced"], c["inconsistent"], c["unplaced"]) == (4, 1, 1, 1, 1)


def test_document_under_ninety_percent_has_no_labels(tmp_path):
    fields = {"total": field(1234.5, "1,234.50", "1,234.50"), "name": field("Zed", "Zed", "Total")}
    setup(tmp_path, [[(72, 700, "1,234.50")]], fields, docx=("Total is 1,234.50",))
    r = one(tmp_path)
    assert not r["info"]["kept"] and labels(tmp_path) is None


def test_decoy_placed_and_equal_decoy_skipped(tmp_path):
    decoys = {"total": [{**field(900.0, "900.00", "900.00"), "label": "prior year"},
                        {**field(1234.5, "1,234.50", "1,234.50"), "label": "same"}]}
    setup(tmp_path, [[(72, 700, "1,234.50 and 900.00")]], {"total": field(1234.5, "1,234.50", "1,234.50")},
          decoys, docx=("1,234.50 and 900.00",))
    g = built(tmp_path)
    assert [d["label"] for d in g["decoys"]["total"]] == ["prior year"]
    assert set(g["decoys"]["total"][0]) == {"value", "printed", "label", "page", "bbox"}


# ---- tags ----


def test_tags(tmp_path):
    page = [(72, 700, "1,234.50"), (72, 680, "Acme Pty Ltd"), (72, 660, "3/4/2026"), (72, 640, "Ref-9"),
            (72, 620, "900.00"), (72, 600, "Line one of a memo"), (72, 588, "line two")]
    fields = {
        "total": field(1234.5, "1,234.50", "1,234.50", tags=["table-cell"]),
        "name": field("Acme Pty Ltd", "Acme Pty Ltd", "Acme Pty Ltd"),
        "date": field("2026-04-03", "3/4/2026", "3/4/2026"),
        "other": field("Ref-9", "Ref-9", "Ref-9"),
        "memo": field("Line one of a memo line two", "Line one of a memo\nline two", "Line one"),
    }
    decoys = {"total": [{**field(900.0, "900.00", "900.00"), "label": "budget"}]}
    setup(tmp_path, [page], fields, decoys,
          docx=("1,234.50 Acme Pty Ltd 3/4/2026 Ref-9 900.00 Line one of a memo",))
    f = built(tmp_path)["fields"]
    assert f["total"]["tags"] == ["exact-token", "table-cell", "decoy"]
    assert f["name"]["tags"] == []
    assert f["date"]["tags"] == ["exact-token", "ambiguous-date"]
    assert f["other"]["tags"] == ["exact-token"]
    assert f["memo"]["tags"] == ["long-string"]


def test_unknown_tag_rejected(tmp_path):
    setup(tmp_path, [[(72, 700, "1,234.50")]], {"total": field(1234.5, "1,234.50", "1,234.50", tags=["bogus"])})
    with pytest.raises(ValueError, match="unknown tags"):
        run(tmp_path)


# ---- twins ----


def test_twin_is_byte_identical_and_labelled_scan(tmp_path):
    setup(tmp_path, [[(72, 700, "Total 1,234.50")], [(72, 700, "page two")]],
          {"total": field(1234.5, "1,234.50", "1,234.50", tags=["table-cell"])})
    run(tmp_path, twins=["d1"])
    twin = tmp_path / "pdfs" / "d1_scan.pdf"
    first = twin.read_bytes()
    run(tmp_path, twins=["d1"])
    assert twin.read_bytes() == first
    g, t = labels(tmp_path), labels(tmp_path, "d1_scan")
    assert t["doc"] == "d1_scan.pdf" and t["fields"]["total"]["tags"] == ["exact-token", "table-cell", "scan"]
    assert {**t, "doc": g["doc"], "fields": g["fields"]} == g


# ---- format compatibility ----


def test_scorer_accepts_a_kept_file(tmp_path):
    fields = {"total": field(1234.5, "1,234.50", "1,234.50"), "name": field("Acme Pty Ltd", "Acme Pty Ltd", "Acme")}
    setup(tmp_path, [[(72, 700, "Total 1,234.50"), (72, 650, "Acme Pty Ltd")]], fields, absent=["memo"],
          docx=("1,234.50 Acme Pty Ltd",))
    golden = built(tmp_path)
    blocks, result_fields = [], {}
    for i, (path, f) in enumerate(golden["fields"].items()):
        l, t, r, b = f["bbox"]
        box = {"left": l, "top": t, "width": r - l, "height": b - t, "page": f["page"], "original_page": f["page"]}
        blocks.append({"id": f"b{i}", "type": "Text", "content": f["printed"], "bbox": box, "cells": None})
        evidence = [{"block_id": f"b{i}", "row": None, "type": "Text", "quote": f["printed"], "match": "exact",
                     "value_check": "match", "bbox": box, "cell": None}]
        result_fields[path] = {"value": f["value"], "status": "verified", "confidence": "high",
                               "evidence": evidence, "repaired": False}
    for path in golden["absent"]:
        result_fields[path] = {"value": None, "status": "not_found", "confidence": None, "evidence": [],
                               "repaired": False}
    result = {"fields": result_fields, "result": {p: f["value"] for p, f in golden["fields"].items()}}
    scored = score_document(golden, result, blocks)
    assert scored["contract_errors"] == []
    present = [r for r in scored["records"] if r["item"] == "present"]
    assert len(present) == 2 and all(r["covered"] and r["evidence_ok"] for r in present)


# ---- review page ----


def test_review_page_entry_count(tmp_path):
    fields = {"total": field(1234.5, "1,234.50", "1,234.50"), "name": field("Acme Pty Ltd", "Acme Pty Ltd", "Acme")}
    setup(tmp_path, [[(72, 700, "1,234.50 Acme Pty Ltd")]], fields, absent=["memo", "other"],
          why={"memo": "not stated"}, docx=("1,234.50 Acme Pty Ltd",))
    setup(tmp_path, [[(72, 700, "1,234.50")]], {"total": field(1234.5, "1,234.50", "1,234.50")}, doc_id="d2",
          kind="legal", docx=("1,234.50",))
    run(tmp_path, review=True)
    page = (tmp_path / "review" / "index.html").read_text()
    # accounting: 2 placed labels and 6 absent fields; legal: 1 placed label and 7 absent
    assert page.count("<div>") == 2 + 6 + 1 + 7 and "not stated" in page
    assert len(list((tmp_path / "review").glob("*.png"))) == 3


def test_output_has_numbers_only(tmp_path, capsys):
    setup(tmp_path, [[(72, 700, "Acme Pty Ltd 1,234.50")]], {"total": field(1234.5, "1,234.50", "1,234.50")},
          docx=("Acme Pty Ltd 1,234.50",))
    run(tmp_path)
    out = capsys.readouterr().out
    assert "1,234.50" not in out and "Acme" not in out and "kept" in out
    assert "  name field unsourced" not in out  # nothing dropped here, so no problem lines


def test_problem_lines_name_paths_only(tmp_path, capsys):
    fields = {"total": field(1234.5, "1,234.50", "1,234.50"), "name": field("Secret Name", "Secret Name", "nowhere")}
    decoys = {"total": [{**field(900.0, "900.00", "900.00"), "label": "budget"}]}
    setup(tmp_path, [[(72, 700, "1,234.50 500.00 500.00 Secret Name")]], fields, decoys, docx=("1,234.50",))
    run(tmp_path)
    out = capsys.readouterr().out
    assert "  name field unsourced" in out and "  total decoy 0 unsourced" in out
    assert "Secret" not in out and "nowhere" not in out and "budget" not in out
    setup(tmp_path, [[(72, 700, "500.00"), (72, 600, "500.00")]], {"total": field(500.0, "500.00", "500.00")},
          doc_id="d2", docx=("500.00",))
    run(tmp_path, ["d2"])
    assert "  total field ambiguous 2" in capsys.readouterr().out


# ---- whole tokens ----


def test_value_not_placed_inside_longer_token(tmp_path):
    fields = {"total": field(1234.0, "1,234", "1,234")}
    setup(tmp_path, [[(72, 700, "11,234"), (72, 680, "1,234.5"), (72, 660, "2025-26")]], fields, docx=("1,234",))
    assert one(tmp_path)["info"]["counts"]["unplaced"] == 1
    setup(tmp_path, [[(72, 700, "11,234"), (72, 660, "total 1,234 ok")]], fields, doc_id="d2", docx=("1,234",))
    g = built(tmp_path, "d2")
    assert g["fields"]["total"]["bbox"][1] == pytest.approx((H - 660 - 9) / H, abs=0.01)


def test_phone_after_label_still_placed(tmp_path):
    fields = {"name": field("(08) 5550 6100", "(08) 5550 6100", "(08) 5550 6100")}
    setup(tmp_path, [[(72, 700, "phone:(08) 5550 6100")]], fields, docx=("(08) 5550 6100",))
    assert one(tmp_path)["info"]["counts"]["fields_placed"] == 1


# ---- complete sources ----


def test_uncovered_leaf_rejected(tmp_path):
    setup(tmp_path, [[(72, 700, "1,234.50")]], {"total": field(1234.5, "1,234.50", "1,234.50")},
          docx=("1,234.50",), raw_sources={"absent": ["memo"], "absent_why": {"memo": "x"}})
    with pytest.raises(ValueError, match="none of fields.*address"):
        run(tmp_path)


def test_absent_without_reason_rejected(tmp_path):
    setup(tmp_path, [[(72, 700, "1,234.50")]], {"total": field(1234.5, "1,234.50", "1,234.50")},
          docx=("1,234.50",), raw_sources={"absent_why": {}})
    with pytest.raises(ValueError, match="absent_why"):
        run(tmp_path)


# ---- occurrence and unlabelled ----


def test_occurrence_picks_the_kth_candidate(tmp_path):
    page = [(72, 700, "500.00 and 500.00"), (72, 600, "500.00")]
    fields = {"total": field(500.0, "500.00", "500.00", occurrence=2),
              "count": field(500, "500.00", "500.00", occurrence=3)}
    setup(tmp_path, [page], fields, docx=("500.00",))
    f = built(tmp_path)["fields"]
    assert f["total"]["bbox"][0] > 0.2 and f["total"]["bbox"][1] < (H - 650) / H  # second, on the first line
    assert f["count"]["bbox"][1] > (H - 650) / H  # the third, on the lower line
    setup(tmp_path, [page], {"memo": field("500.00", "500.00", "500.00", occurrence=4)}, doc_id="d2", docx=("500.00",))
    c = one(tmp_path, "d2")["info"]["counts"]
    assert c["unplaced"] == 1 and c["ambiguous"] == 0


def test_unlabelled_is_retired_counted_and_reviewed(tmp_path, capsys):
    fields = {"total": field(1234.5, "1,234.50", "1,234.50")}
    setup(tmp_path, [[(72, 700, "1,234.50")]], fields, docx=("1,234.50",), unlabelled={"memo": "page is an image"})
    r = run(tmp_path, review=True)[0]
    g = labels(tmp_path)
    assert g["retired"] == [{"path": "memo", "reason": "page is an image"}] and "memo" not in g["absent"]
    assert r["info"]["counts"]["unlabelled"] == 1 and "unlabelled 1" in capsys.readouterr().out
    assert "unlabelled: page is an image" in (tmp_path / "review" / "index.html").read_text()


def test_path_in_two_sets_rejected(tmp_path):
    setup(tmp_path, [[(72, 700, "1,234.50")]], {"total": field(1234.5, "1,234.50", "1,234.50")},
          docx=("1,234.50",), raw_sources={"unlabelled": {"total": "x"}})
    with pytest.raises(ValueError, match="more than one"):
        run(tmp_path)


# ---- lists (M4 phase 6c) ----

ROWS = {"type": "array", "items": {"type": "object", "properties": {
    "name": {"type": "string"}, "amount": {"type": "number"}, "note": {"type": ["string", "null"]}}}}
NAMES = {"type": "array", "items": {"type": "string"}}
TOTAL = field(1234.5, "1,234.50", "1,234.50")


def setup_lists(tmp_path: Path, pages: list[Page], lists: dict | None, text: str = "", arrays: dict | None = None,
                doc_id: str = "d1", **kw) -> Path:
    """A document with the scalar `total` and the given `lists` in its sources (none: no key), and a list schema."""
    pages = [[(72, 760, "Total 1,234.50"), *pages[0]], *pages[1:]]
    setup(tmp_path, pages, {"total": TOTAL}, doc_id=doc_id, docx=(f"Total 1,234.50 {text}",), **kw)
    (tmp_path / "schemas-lists").mkdir(exist_ok=True)
    (tmp_path / "schemas-lists" / "accounting.json").write_text(
        json.dumps({**SCHEMA, "properties": {**SCHEMA["properties"], **(arrays or {"rows": ROWS})}}))
    source = tmp_path / "sources" / f"{doc_id}.json"
    sources = json.loads(source.read_text())
    if lists is not None:
        sources["lists"] = lists
    source.write_text(json.dumps(sources))
    return tmp_path


def rows(*items, route="table", **kw) -> dict:
    return {"rows": {"route": route, "items": list(items), **kw}}


def row(name, amount, printed=None, **kw) -> dict:
    return {"name": field(name, name, name), "amount": field(amount, printed or f"{amount:.2f}", printed or
                                                                f"{amount:.2f}", **kw)}


def lists_labels(tmp_path: Path, doc_id="d1", **kw) -> dict | None:
    run(tmp_path, lists=True, **kw)
    f = tmp_path / "labels-lists" / f"{doc_id}.json"
    return json.loads(f.read_text()) if f.exists() else None


def run_lists_one(tmp_path: Path, doc_id="d1"):
    return next(r for r in run(tmp_path, [doc_id], lists=True) if r["entry"]["id"] == doc_id)


def item_pages(n: int) -> list[Page]:
    return [[(72, 740 - 20 * i, f"Item{i} {i + 1}0.00") for i in range(n)]]


def item_rows(n: int, **kw) -> list[dict]:
    return [row(f"Item{i}", (i + 1) * 10.0, **kw) for i in range(n)]


ITEM_TEXT = " ".join(f"Item{i} {i + 1}0.00" for i in range(20))


def test_list_table_placed_through_anchors(tmp_path):
    items = [row("Rent", 500.0, anchor="Rent"), row("Fees", 500.0, anchor="Fees")]
    setup_lists(tmp_path, [[(72, 700, "Rent 500.00"), (72, 680, "Fees 500.00")]], rows(*items),
                text="Rent Fees 500.00")
    r = run_lists_one(tmp_path)
    got = json.loads((tmp_path / "labels-lists" / "d1.json").read_text())["lists"]["rows"]
    assert got["route"] == "table" and len(got["items"]) == 2
    first, second = got["items"][0]["amount"], got["items"][1]["amount"]
    assert first["bbox"][1] == pytest.approx((H - 700 - 9) / H, abs=0.01)
    assert second["bbox"][1] == pytest.approx((H - 680 - 9) / H, abs=0.01)
    assert set(first) == {"value", "printed", "page", "bbox", "tags"} and first["tags"] == ["table-cell"]
    c = r["info"]["counts"]
    assert (c["cells"], c["placed"], c["ambiguous"], c["lists_kept"]) == (4, 4, 0, 1)


def test_list_cell_tags(tmp_path):
    pages = [[(72, 700, "Rent 10.00"), (72, 680, "Memo line one"), (72, 668, "memo line two")],
             [(72, 700, "Fees 20.00")]]
    memo = field("Memo line one memo line two", "Memo line one\nmemo line two", "Memo line one")
    first = {**row("Rent", 10.0), "note": memo, "name": {**row("Rent", 10.0)["name"], "tags": ["long-string"]}}
    setup_lists(tmp_path, pages, rows(first, row("Fees", 20.0)), text="Rent Fees 10.00 20.00 Memo line one")
    cells = lists_labels(tmp_path)["lists"]["rows"]["items"]
    assert cells[0]["note"]["tags"] == ["table-cell", "long-string"]
    assert cells[0]["name"]["tags"] == ["table-cell", "long-string"]  # a tag named in sources
    assert cells[0]["amount"]["tags"] == ["table-cell"]  # not "continued": the first placed cell's page
    assert cells[1]["name"]["tags"] == ["table-cell", "continued"] and cells[1]["name"]["page"] == 2
    setup_lists(tmp_path, [[(72, 700, "Rent 10.00")]], rows(row("Rent", 10.0), route="text"), doc_id="d2",
                text="Rent 10.00")
    assert lists_labels(tmp_path, "d2")["lists"]["rows"]["items"][0]["name"]["tags"] == []


def test_dropped_cell_retired_with_concrete_path_and_counted(tmp_path):
    items = item_rows(5)
    items[2]["amount"] = field(30.0, "30.00", "written nowhere at all")
    setup_lists(tmp_path, item_pages(5), rows(*items), text=ITEM_TEXT)
    r = run_lists_one(tmp_path)
    g = json.loads((tmp_path / "labels-lists" / "d1.json").read_text())
    c = r["info"]["counts"]
    assert (c["cells"], c["placed"], c["unsourced"], c["retired_dropped"], c["lists_kept"]) == (10, 9, 1, 1, 1)
    assert {"path": "rows[2].amount", "reason": "dropped: unsourced"} in g["retired"]
    assert "amount" not in g["lists"]["rows"]["items"][2] and "name" in g["lists"]["rows"]["items"][2]


def test_list_under_ninety_percent_retired_whole(tmp_path):
    items = item_rows(2)
    items[1]["amount"] = field(20.0, "20.00", "written nowhere at all")
    setup_lists(tmp_path, item_pages(2), rows(*items), text=ITEM_TEXT)
    r = run_lists_one(tmp_path)
    g = json.loads((tmp_path / "labels-lists" / "d1.json").read_text())
    assert g["lists"]["rows"] == {"route": "table", "items": []}
    assert g["retired"] == [{"path": "rows", "reason": "under 90% of cells placed"}]
    c = r["info"]["counts"]
    assert (c["lists_retired"], c["retired_list"], c["retired_dropped"], c["unsourced"]) == (1, 1, 0, 1)


def test_unlabelled_cells_and_lists_retired(tmp_path):
    items = [row("Item0", 10.0), {"name": field("Item1", "Item1", "Item1")}]
    setup_lists(tmp_path, item_pages(2), rows(*items, unlabelled={"rows[1].amount": "blurred"}), text=ITEM_TEXT)
    r = run_lists_one(tmp_path)
    g = json.loads((tmp_path / "labels-lists" / "d1.json").read_text())
    assert g["retired"] == [{"path": "rows[1].amount", "reason": "blurred"}]
    assert list(g["lists"]["rows"]["items"][1]) == ["name"] and r["info"]["counts"]["retired_unlabelled"] == 1
    setup_lists(tmp_path, [[]], rows(unlabelled={"rows": "the table is an image"}), doc_id="d2")
    g = lists_labels(tmp_path, "d2")
    assert g["retired"] == [{"path": "rows", "reason": "the table is an image"}]
    assert g["lists"]["rows"]["items"] == []
    setup_lists(tmp_path, [[]], rows(absent_why="the document lists none"), doc_id="d3")
    g = lists_labels(tmp_path, "d3")
    assert g["retired"] == [] and g["lists"]["rows"] == {"route": "table", "items": []}


def test_list_validation_errors(tmp_path):
    amount_only = {"amount": field(10.0, "10.00", "10.00")}
    cases = [
        (rows({"name": field("Item0", "Item0", "Item0")}), "d1: rows\\[0\\].amount"),  # non-nullable missing
        (rows({**row("Item0", 10.0), "bogus": field(1, "1", "1")}), "unknown item keys"),
        (rows(row("Item0", 10.0), extra=1), "unknown keys"),
        (rows({"name": field("Item0", "Item0", "Item0"), "amount": {**amount_only["amount"], "color": "red"}}),
         "rows\\[0\\].amount"),
        (rows(row("Item0", 10.0), unlabelled={"rows[0].amount": "x"}), "both labelled and unlabelled"),
        (rows(), "d1: rows: an empty list needs an absent_why"),
        (rows(row("Item0", 10.0), unlabelled={"rows[7].amount": "x"}), "neither the array"),
        (rows({"name": {**row("Item0", 10.0)["name"], "tags": ["bogus"]}, "amount": amount_only["amount"]}),
         "unknown tags"),
    ]
    for n, (lists, match) in enumerate(cases):
        sub = tmp_path / f"e{n}"
        sub.mkdir()
        setup_lists(sub, item_pages(1), lists, text=ITEM_TEXT)
        with pytest.raises(ValueError, match=match):
            run(sub, lists=True)
    sub = tmp_path / "missing"
    sub.mkdir()
    setup_lists(sub, item_pages(1), rows(*item_rows(1)), text=ITEM_TEXT, arrays={"rows": ROWS, "names": NAMES})
    with pytest.raises(ValueError, match="d1: arrays of the list schema missing from lists: \\['names'\\]"):
        run(sub, lists=True)


def test_list_of_single_values(tmp_path):
    names = {"names": {"route": "text", "items": [
        {"value": field("Ada Lovelace", "Ada Lovelace", "Ada Lovelace")}, {},
        {"value": field("Alan Turing", "Alan Turing", "Alan Turing")}], "unlabelled": {"names[1]": "unreadable"}}}
    setup_lists(tmp_path, [[(72, 700, "Ada Lovelace"), (72, 688, "Alan Turing")]], names,
                text="Ada Lovelace Alan Turing", arrays={"names": NAMES})
    g = lists_labels(tmp_path)
    items = g["lists"]["names"]["items"]
    assert [list(i) for i in items] == [["value"], [], ["value"]] and items[2]["value"]["page"] == 1
    assert items[2]["value"]["tags"] == [] and g["retired"] == [{"path": "names[1]", "reason": "unreadable"}]


def test_default_mode_ignores_lists_and_the_list_file_keeps_its_scalar_part(tmp_path):
    items = item_rows(2)
    pages = item_pages(2)
    for name, lists in (("with", rows(*items)), ("without", None)):
        sub = tmp_path / name
        sub.mkdir()
        setup_lists(sub, pages, lists, text=ITEM_TEXT)
        run(sub)
    assert not (tmp_path / "with" / "labels-lists").exists()
    default = (tmp_path / "with" / "labels" / "d1.json").read_bytes()
    assert default == (tmp_path / "without" / "labels" / "d1.json").read_bytes()
    g, scalar = lists_labels(tmp_path / "with"), json.loads(default)
    assert g["version"] == 2 and scalar["version"] == 1 and list(g)[-1] == "lists"
    for key in ("about", "tier", "doc", "kind", "layout", "seed", "split", "fields", "decoys", "absent", "retired"):
        assert g[key] == scalar[key]
    assert set(g["schema"]["properties"]) - set(scalar["schema"]["properties"]) == {"rows"}
    assert not (tmp_path / "without" / "labels-lists").exists() and lists_labels(tmp_path / "without") is None


def test_list_twin_tags_scan_and_reuses_the_pdf(tmp_path):
    setup_lists(tmp_path, item_pages(2), rows(*item_rows(2)), text=ITEM_TEXT)
    run(tmp_path, twins=["d1"])
    twin = tmp_path / "pdfs" / "d1_scan.pdf"
    before = twin.read_bytes()
    g = lists_labels(tmp_path, twins=["d1"])
    t = json.loads((tmp_path / "labels-lists" / "d1_scan.json").read_text())
    assert twin.read_bytes() == before and t["doc"] == "d1_scan.pdf"
    assert all("scan" in c["tags"] and c["tags"][-1] == "scan" for i in t["lists"]["rows"]["items"] for c in i.values())
    assert t["fields"]["total"]["tags"][-1] == "scan"
    assert {**t, "doc": g["doc"], "fields": g["fields"], "lists": g["lists"]} == g
    twin.unlink()
    with pytest.raises(FileNotFoundError, match="d1_scan.pdf"):
        run(tmp_path, twins=["d1"], lists=True)
    assert not twin.exists()


def result_for(golden: dict) -> tuple[dict, list[dict]]:
    """A perfect extraction result for a golden file: one block per label, a verified field per cell."""
    blocks, fields, shown = [], {}, {}

    def put(path, f):
        l, t, r, b = f["bbox"]
        box = {"left": l, "top": t, "width": r - l, "height": b - t, "page": f["page"], "original_page": f["page"]}
        blocks.append({"id": f"b{len(blocks)}", "type": "Text", "content": f["printed"], "bbox": box, "cells": None})
        ev = [{"block_id": blocks[-1]["id"], "row": None, "type": "Text", "quote": f["printed"], "match": "exact",
               "value_check": "match", "bbox": box, "cell": None}]
        fields[path] = {"value": f["value"], "status": "verified", "confidence": "high", "evidence": ev,
                        "repaired": False}

    def empty(path):
        fields[path] = {"value": None, "status": "not_found", "confidence": None, "evidence": [], "repaired": False}

    for path, f in golden["fields"].items():
        put(path, f)
    for path in golden["absent"]:
        empty(path)
    lists = {}
    for path, spec in golden["lists"].items():
        shown[path] = []
        for i, item in enumerate(spec["items"]):
            shown[path].append({k: c["value"] for k, c in item.items()})
            for k, c in item.items():
                put(f"{path}[{i}].{k}", c)
            for k in ("name", "amount", "note"):
                if k not in item:
                    empty(f"{path}[{i}].{k}")
                    shown[path][-1][k] = None
        lists[path] = {"route": spec["route"], "items": len(spec["items"])}
    result = {"fields": fields, "lists": lists, "result": {p: f["value"] for p, f in golden["fields"].items()}}
    return {**result, "result": {**result["result"], **shown}}, blocks


def test_scorer_accepts_a_kept_list_file(tmp_path):
    setup_lists(tmp_path, item_pages(3), rows(*item_rows(3)), text=ITEM_TEXT)
    golden = lists_labels(tmp_path)
    scored = score_document(golden, *result_for(golden))
    assert scored["contract_errors"] == []
    cells = [c for c in scored["list_cells"] if c["item"] == "present"]
    assert len(cells) == 6 and all(c["right"] and c["covered"] for c in cells)
    assert scored["lists"][0]["matched"] == 3 and scored["lists"][0]["golden_items"] == 3
    empty = {"fields": {p: {"value": None, "status": "not_found", "confidence": None, "evidence": [],
                            "repaired": False} for p in [*golden["fields"], *golden["absent"]]},
             "result": {}, "lists": {}}
    scored = score_document(golden, empty, [])
    assert scored["lists"][0]["matched"] == 0 and scored["lists"][0]["predicted_items"] == 0


def test_lists_review_page_has_an_entry_per_sampled_item(tmp_path):
    setup_lists(tmp_path, item_pages(14), rows(*item_rows(14), unlabelled={}), text=ITEM_TEXT)
    setup_lists(tmp_path, item_pages(3), rows(*item_rows(3)), doc_id="d2", text=ITEM_TEXT)
    run(tmp_path, review=True, lists=True)
    page = (tmp_path / "review-lists" / "index.html").read_text()
    assert page.count("<div>") == 12 + 3  # 4 first, 5 random, 3 last of 14; every one of 3
    assert all(f"item {i}</b>" in page for i in (0, 1, 2, 3, 11, 12, 13)) and page.count("item 4</b>") <= 2
    assert len(list((tmp_path / "review-lists").glob("*.png"))) == 2 * (12 + 3)
    assert not (tmp_path / "review").exists()


def test_lists_output_has_numbers_only(tmp_path, capsys):
    items = item_rows(5)
    items[2]["amount"] = field(30.0, "30.00", "written nowhere at all")
    setup_lists(tmp_path, item_pages(5), rows(*items), text=ITEM_TEXT)
    run(tmp_path, lists=True, review=True)
    out = capsys.readouterr().out
    assert "lists kept 1" in out and "unsourced 1" in out and "  rows[2].amount cell unsourced" in out
    assert "Item" not in out and "written nowhere" not in out and "30.00" not in out


def test_a_box_on_a_page_sized_by_its_page_tree_is_a_share_of_that_size(tmp_path):
    (tmp_path / "bill.pdf").write_bytes(page_tree_sized_pdf([(72, 1000, "206.92")]))
    pdf = Pdf(tmp_path / "bill.pdf")

    [(left, top, _, bottom)] = pdf.find(0, "206.92")
    pdf.close()

    assert left == pytest.approx(72 / 612, abs=0.01)
    assert top < (1122 - 1000) / 1122 < bottom  # the baseline, from the top
    assert bottom - top < 0.02
