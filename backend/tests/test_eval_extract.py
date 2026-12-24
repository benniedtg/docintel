import argparse
import contextlib
import hashlib
import json
import re
from pathlib import Path

import httpx
import pytest

from tools.eval_extract import (
    REPAIR_NOTE,
    _array_schemas,
    _cell_path,
    _item_keys,
    CallRecorder,
    apply_knobs,
    auroc,
    band,
    cached_parse,
    confidence_bands,
    constants_in_effect,
    flips,
    headline,
    index_document,
    make_parser,
    norm_text,
    probe_document,
    probe_prompts,
    probe_summary,
    prompt_facts,
    read_calls,
    read_instruction,
    read_json,
    repair_stats,
    rescore,
    result_name,
    run_document,
    run_main,
    same,
    saved_args,
    schema_validity,
    score_document,
    select_documents,
    summarize,
    summarize_lists,
    variant_label,
    build_summary,
    format_report,
    summarize_run,
    text_holds_item,
    text_holds_value,
    texts_hold_item,
    time_stats,
    token_fit,
    token_stats,
    wilson,
    write_json,
)

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "extract_golden"
LISTS_DIR = Path(__file__).parent / "fixtures" / "extract_golden_lists"


# ---- same ----


def test_same_number_tolerance_and_sign():
    assert same(10.0, 10.004, "number")
    assert not same(10.0, 10.01, "number")
    assert not same(-300.34, 300.34, "number")
    assert same(-300.34, -300.34, "number")
    assert not same(1, True, "number")
    assert not same(1, "1", "number")


def test_same_integer():
    assert same(30, 30, "integer")
    assert same(30, 30.0, "integer")
    assert not same(30, 30.5, "integer")
    assert not same(1, True, "integer")


def test_same_boolean_not_int():
    assert same(True, True, "boolean")
    assert not same(True, 1, "boolean")
    assert not same(False, 0, "boolean")
    assert not same(True, False, "boolean")


def test_same_date_iso_only():
    assert same("2026-04-03", " 2026-04-03 ", "date")
    assert not same("2026-04-03", "3 April 2026", "date")
    assert not same("2026-04-03", "03/04/2026", "date")


def test_same_enum_casefold():
    assert same("AUD", "aud", "enum")
    assert not same("AUD", "USD", "enum")


def test_same_string_normalized():
    assert same(
        "56 Marlin Street, Balmain NSW 2041",
        "56 Marlin Street\nBalmain NSW 2041",
        "string",
    )
    assert same("Wattle Print Ltd", "wattle  print ltd.", "string")
    assert not same("Wattle Print Ltd", "Wattle Print", "string")
    assert same("x", "x", {"type": ["string", "null"]})
    assert not same("x", None, "string")
    assert norm_text("It’s – “ok”;") == 'it\'s - "ok"'


# ---- text_holds_value ----


def test_numbers_in_text():
    assert text_holds_value("Total $1,234.50 due", 1234.5, "number")
    assert text_holds_value("GST 10%", 10, "number")
    assert text_holds_value("Discount (300.34)", -300.34, "number")
    assert text_holds_value("Discount (300.34)", 300.34, "number")
    assert not text_holds_value("Discount 300.34", -300.34, "number")
    assert not text_holds_value("Total 1,234.50", 1234.0, "number")
    assert text_holds_value("Net 30 days", 30, "integer")


@pytest.mark.parametrize(
    "text",
    [
        "2026-04-03",
        "3 April 2026",
        "3 Apr 2026",
        "April 3, 2026",
        "Apr 3, 2026",
        "03/04/2026",
        "3/4/2026",
    ],
)
def test_dates_in_each_format(text):
    assert text_holds_value(f"Issued {text}.", "2026-04-03", "date")


def test_numeric_dates_read_day_first_only():
    assert not text_holds_value("Issued 03/04/2026", "2026-03-04", "date")


def test_unreadable_kinds_are_none():
    assert text_holds_value("Yes", True, "boolean") is None
    assert text_holds_value("AUD", "AUD", "enum") is None


def test_string_holds_value_normalized():
    assert text_holds_value("Seller: Wattle Print Ltd.", "WATTLE PRINT LTD", "string")
    assert not text_holds_value("Seller: Wattle", "Wattle Print Ltd", "string")


# ---- text_holds_item ----


def test_item_with_checkbox_glyph():
    item = {"value": True, "printed": "☒ Yes"}
    assert text_holds_item("Insured: [x] Yes", item, "boolean")
    assert not text_holds_item("Insured: No", item, "boolean")


def test_item_split_over_two_blocks():
    item = {
        "value": "56 Marlin Street, Balmain NSW 2041",
        "printed": "56 Marlin Street\nBalmain NSW 2041",
    }
    assert not text_holds_item("56 Marlin Street", item, "string")
    assert texts_hold_item(["56 Marlin Street", "Balmain NSW 2041"], item, "string")
    assert not texts_hold_item(["56 Marlin Street", "Elsewhere"], item, "string")


def test_item_holds_by_value_when_printed_differs():
    item = {"value": "2026-04-03", "printed": "3 April 2026"}
    assert text_holds_item("Date: 03/04/2026", item, "date")


# ---- score_document ----

SCHEMA = {
    "type": "object",
    "properties": {
        "inv": {"type": "string"},
        "due": {"type": ["string", "null"], "format": "date"},
        "total": {"type": "number"},
        "paid": {"type": "boolean"},
        "po": {"type": ["string", "null"]},
        "seller": {"type": "object", "properties": {"address": {"type": "string"}}},
    },
}


def label(value, printed, bbox, tags=(), page=1):
    return {
        "value": value,
        "printed": printed,
        "page": page,
        "bbox": bbox,
        "tags": list(tags),
    }


BOX = [0.1, 0.1, 0.3, 0.2]


def golden(fields=None, decoys=None, absent=(), retired=()):
    return {
        "version": 1,
        "tier": "A",
        "doc": "d.pdf",
        "kind": "invoice",
        "schema": SCHEMA,
        "fields": fields
        if fields is not None
        else {"inv": label("INV-1", "INV-1", BOX, ["exact-token"])},
        "decoys": decoys or {},
        "absent": list(absent),
        "retired": list(retired),
    }


def block(ident, content, **kw):
    return {
        "id": ident,
        "type": kw.pop("type", "Text"),
        "content": content,
        "bbox": None,
        "cells": None,
        **kw,
    }


def bbox(left=0.1, top=0.1, width=0.2, height=0.1, page=1):
    return {
        "left": left,
        "top": top,
        "width": width,
        "height": height,
        "page": page,
        "original_page": page,
    }


def ev(block_id="b1", row=None, cell=None, box=None):
    return {
        "block_id": block_id,
        "row": row,
        "type": "Text",
        "quote": "q",
        "match": "exact",
        "value_check": "match",
        "bbox": box or bbox(),
        "cell": cell,
    }


def fld(value, status="verified", evidence=None, confidence="high", **kw):
    return {
        "value": value,
        "status": status,
        "confidence": confidence,
        "evidence": [ev()] if evidence is None else evidence,
        "repaired": False,
        **kw,
    }


def res(fields, shown=None, usage=None):
    out = {}
    for path, f in fields.items():
        if f["status"] == "verified" or shown:
            out[path] = f["value"]
    return {
        "fields": fields,
        "result": shown if shown is not None else out,
        "usage": usage or {},
        "processing": {},
    }


BLOCKS = [block("b1", "Invoice No: INV-1")]


def rec(scored, path="inv"):
    return next(r for r in scored["records"] if r["path"] == path)


def test_covered_with_evidence_ok():
    s = score_document(golden(), res({"inv": fld("INV-1")}), BLOCKS)
    r = rec(s)
    assert (r["right"], r["verified"], r["covered"]) == (True, True, True)
    assert (
        r["copy_error"] is False
        and r["evidence_ok"] is True
        and r["stage"] is None
        and r["decoy"] is None
    )
    assert s["contract_errors"] == [] and r["tags"] == ["exact-token"]


def test_evidence_elsewhere_is_not_ok():
    for box in (bbox(left=0.6), bbox(page=2)):
        f = fld("INV-1", evidence=[ev(box=box)])
        assert (
            rec(score_document(golden(), res({"inv": f}), BLOCKS))["evidence_ok"]
            is False
        )


def test_evidence_half_cover_threshold():
    half = bbox(left=0.1, top=0.1, width=0.1, height=0.1)  # half of BOX
    f = fld("INV-1", evidence=[ev(box=half)])
    assert rec(score_document(golden(), res({"inv": f}), BLOCKS))["evidence_ok"] is True
    f = fld("INV-1", evidence=[ev(box=bbox(left=0.1, top=0.1, width=0.09, height=0.1))])
    assert (
        rec(score_document(golden(), res({"inv": f}), BLOCKS))["evidence_ok"] is False
    )


def test_wrong_field_pick_names_the_decoy():
    g = golden(
        decoys={
            "inv": [
                {
                    "value": "PO-9",
                    "printed": "PO-9",
                    "label": "PO Number",
                    "page": 1,
                    "bbox": BOX,
                }
            ]
        }
    )
    blocks = [block("b1", "Invoice No: INV-1 PO PO-9")]
    r = rec(score_document(g, res({"inv": fld("PO-9")}), blocks))
    assert (r["right"], r["covered"], r["decoy"], r["stage"]) == (
        False,
        False,
        "PO Number",
        "extraction",
    )
    r = rec(score_document(g, res({"inv": fld("PO-9", status="unverified")}), blocks))
    assert r["decoy"] == "PO Number"
    r = rec(score_document(g, res({"inv": fld("other")}), blocks))
    assert r["decoy"] is None


def test_copy_error_when_cited_text_lacks_value():
    blocks = [block("b1", "Invoice No: INV-2")]
    r = rec(score_document(golden(), res({"inv": fld("INV-1")}), blocks))
    assert r["copy_error"] is True and r["covered"] is True
    # not read back for a boolean
    g = golden({"paid": label(True, "☒ Yes", BOX)})
    r = rec(
        score_document(g, res({"paid": fld(True)}), [block("b1", "Paid ☒ Yes")]), "paid"
    )
    assert r["copy_error"] is None
    # not verified: not scored
    assert (
        rec(
            score_document(
                golden(), res({"inv": fld("INV-1", status="unverified")}), BLOCKS
            )
        )["copy_error"]
        is None
    )


TABLE = block(
    "b2",
    "| Item | Amount |\n| Pens | 12.50 |",
    type="Table",
    cells=[
        {
            "row": 0,
            "col": 0,
            "row_span": 1,
            "col_span": 1,
            "text": "Item",
            "bbox": None,
        },
        {
            "row": 0,
            "col": 1,
            "row_span": 1,
            "col_span": 1,
            "text": "Amount",
            "bbox": None,
        },
        {
            "row": 1,
            "col": 0,
            "row_span": 1,
            "col_span": 1,
            "text": "Pens",
            "bbox": bbox(0.1, 0.1, 0.1, 0.1),
        },
        {
            "row": 1,
            "col": 1,
            "row_span": 1,
            "col_span": 1,
            "text": "12.50",
            "bbox": bbox(0.2, 0.1, 0.1, 0.1),
        },
    ],
)


def test_row_and_cell_cited_table_values():
    g = golden({"total": label(12.5, "12.50", BOX, ["table-cell"])})
    row = fld("x", evidence=[ev("b2", row=1)])
    row["value"] = 12.5
    r = rec(score_document(g, res({"total": row}), [TABLE]), "total")
    assert r["copy_error"] is False and r["covered"]
    cell = fld(
        12.5,
        evidence=[
            ev(
                "b2",
                row=1,
                cell={"row": 1, "col": 1, "bbox": bbox(0.1, 0.1, 0.15, 0.1)},
                box=bbox(0.0, 0.5, 1.0, 0.4),
            )
        ],
    )
    r = rec(score_document(g, res({"total": cell}), [TABLE]), "total")
    assert (
        r["copy_error"] is False and r["evidence_ok"] is True
    )  # the cell's box, not the item's whole-table box
    wrong_cell = fld(
        12.5,
        evidence=[
            ev("b2", row=1, cell={"row": 1, "col": 0, "bbox": bbox(0.2, 0.1, 0.1, 0.1)})
        ],
    )
    assert (
        rec(score_document(g, res({"total": wrong_cell}), [TABLE]), "total")[
            "copy_error"
        ]
        is True
    )


def test_stage_parse():
    s = score_document(
        golden(),
        res({"inv": fld(None, status="not_found", evidence=[])}),
        [block("b1", "nothing")],
    )
    assert rec(s)["stage"] == "parse"


def test_stage_context_with_and_without_context_blocks():
    blocks = [block("b1", "Invoice No: INV-1"), block("b2", "other")]
    nf = fld(None, status="not_found", evidence=[])
    assert (
        rec(
            score_document(
                golden(), res({"inv": {**nf, "context_blocks": ["b2"]}}), blocks
            )
        )["stage"]
        == "context"
    )
    assert (
        rec(
            score_document(
                golden(), res({"inv": {**nf, "context_blocks": ["b1"]}}), blocks
            )
        )["stage"]
        == "extraction"
    )
    assert (
        rec(score_document(golden(), res({"inv": nf}), blocks))["stage"] == "extraction"
    )
    # a row id in the context
    g = golden({"total": label(12.5, "12.50", BOX)})
    f = {**fld(None, status="not_found", evidence=[]), "context_blocks": ["b2.r1"]}
    assert (
        rec(score_document(g, res({"total": f}), [TABLE]), "total")["stage"]
        == "extraction"
    )
    f["context_blocks"] = ["b2.r0"]
    assert (
        rec(score_document(g, res({"total": f}), [TABLE]), "total")["stage"]
        == "context"
    )


def test_stage_extraction_for_null_wrong_and_error():
    for f in (
        fld(None, status="not_found", evidence=[]),
        fld("INV-9", status="unverified"),
        fld("INV-9"),
        fld(None, status="error", evidence=[]),
    ):
        assert (
            rec(score_document(golden(), res({"inv": f}), BLOCKS))["stage"]
            == "extraction"
        )
    assert rec(score_document(golden(), res({}), BLOCKS))["stage"] == "extraction"
    assert rec(score_document(golden(), res({}), BLOCKS))["status"] == "missing"


def test_stage_verification():
    r = rec(
        score_document(
            golden(), res({"inv": fld("INV-1", status="unverified")}), BLOCKS
        )
    )
    assert (r["right"], r["covered"], r["stage"]) == (True, False, "verification")


def test_absent_records():
    g = golden({}, absent=["po"])
    nf = score_document(
        g, res({"po": fld(None, status="not_found", evidence=[])}), BLOCKS
    )
    r = rec(nf, "po")
    assert (r["item"], r["tags"], r["given_value"], r["given_verified"]) == (
        "absent",
        ["absent"],
        False,
        False,
    )
    r = rec(
        score_document(g, res({"po": fld("PO-1", status="unverified")}), BLOCKS), "po"
    )
    assert (r["given_value"], r["given_verified"]) == (True, False)
    r = rec(score_document(g, res({"po": fld("PO-1")}), BLOCKS), "po")
    assert (r["given_value"], r["given_verified"]) == (True, True)


def test_retired_path_is_skipped():
    g = golden(
        absent=["po"],
        retired=[
            {"path": "inv", "reason": "label was wrong"},
            {"path": "po", "reason": "x"},
        ],
    )
    s = score_document(g, res({}), BLOCKS)
    assert s["records"] == [] and s["contract_errors"] == []


def test_nested_path_and_kind():
    g = golden(
        {
            "seller.address": label(
                "56 Marlin Street, Balmain NSW 2041",
                "56 Marlin Street\nBalmain NSW 2041",
                BOX,
            )
        }
    )
    blocks = [block("b1", "56 Marlin Street"), block("b2", "Balmain NSW 2041")]
    f = fld("56 Marlin Street, Balmain NSW 2041", evidence=[ev("b1"), ev("b2")])
    s = score_document(
        g, res({"seller.address": f}, shown={"seller": {"address": f["value"]}}), blocks
    )
    r = rec(s, "seller.address")
    assert r["covered"] and r["copy_error"] is False and s["contract_errors"] == []


def test_contract_errors():
    s = score_document(golden(), res({}), BLOCKS)
    assert s["contract_errors"] == ["inv: field missing"]
    f = fld("INV-1")
    s = score_document(golden(), res({"inv": f}, shown={"inv": "INV-2"}), BLOCKS)
    assert s["contract_errors"] == ["inv: result differs from verified field"]
    f = fld("INV-9", status="unverified")
    s = score_document(golden(), res({"inv": f}, shown={"inv": "INV-9"}), BLOCKS)
    assert s["contract_errors"] == ["inv: result holds an unverified value"]
    s = score_document(
        golden(), res({"inv": fld("INV-1", evidence=[ev("zz")])}), BLOCKS
    )
    assert s["contract_errors"] == ["inv: evidence cites an unknown block"]
    s = score_document(golden(), res({"inv": fld("INV-1", evidence=[])}), BLOCKS)
    assert s["contract_errors"] == ["inv: verified without evidence"]
    assert "INV-1" not in json.dumps(s["contract_errors"])


# ---- summarize ----


def mixed():
    g = golden(
        {
            "inv": label("INV-1", "INV-1", BOX, ["exact-token", "decoy"]),
            "total": label(12.5, "12.50", BOX, ["table-cell"]),
            "paid": label(True, "☒ Yes", BOX, ["checkbox"]),
        },
        decoys={
            "inv": [
                {
                    "value": "PO-9",
                    "printed": "PO-9",
                    "label": "PO Number",
                    "page": 1,
                    "bbox": BOX,
                }
            ]
        },
        absent=["po"],
    )
    blocks = [block("b1", "Invoice No: INV-1 12.50 ☒ Yes PO-9"), block("b2", "nothing")]
    fields = {
        "inv": fld(
            "PO-9", evidence=[ev("b2")]
        ),  # wrong-field pick, verified, copy error
        "total": fld(12.5, confidence="low"),  # covered
        "paid": fld(True),  # covered, copy not scored
        "po": fld("PO-9"),  # absent given a verified value
    }
    return score_document(
        g,
        res(
            fields,
            usage={
                "calls": 2,
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "seconds": 4.0,
            },
        ),
        blocks,
    )


def test_summarize_counts_and_rates():
    s = summarize([mixed()])
    a = s["all"]
    assert (a["n"], a["right"], a["verified"], a["covered"]) == (3, 2, 3, 2)
    assert (
        a["copy_errors"],
        a["copy_scored"],
        a["wrong_field"],
        a["wrong_field_verified"],
    ) == (1, 2, 1, 1)
    assert (
        a["copy_error_rate"] == 0.5
        and a["accuracy"] == pytest.approx(2 / 3)
        and a["coverage"] == pytest.approx(2 / 3)
    )
    assert a["wrong_field_rate"] == pytest.approx(1 / 3)
    assert (a["evidence_scored"], a["evidence_ok"], a["evidence_accuracy"]) == (
        2,
        2,
        1.0,
    )
    assert a["stages"] == {"parse": 0, "context": 0, "extraction": 1, "verification": 0}
    assert (
        a["absent_n"],
        a["given_value"],
        a["given_verified"],
        a["absent_given_rate"],
    ) == (1, 1, 1, 1.0)
    assert a["confidence"]["high"] == {"right": 1, "wrong": 1} and a["confidence"][
        "low"
    ] == {"right": 1, "wrong": 0}
    assert a["copy_error_ci"][0] < 0.5 < a["copy_error_ci"][1]


def test_summarize_groups():
    s = summarize([mixed()])
    assert set(s["by_tier"]) == {"A"} and set(s["by_kind"]) == {"invoice"}
    assert (
        s["by_field"]["invoice:inv"]["wrong_field"] == 1
        and s["by_field"]["invoice:total"]["covered"] == 1
    )
    assert (
        s["by_tag"]["decoy"]["n"] == 1 and s["by_tag"]["table-cell"]["coverage"] == 1.0
    )
    assert s["by_tag"]["absent"]["absent_n"] == 1 and s["by_tag"]["absent"]["n"] == 0
    assert s["by_field"]["invoice:po"]["absent_given_rate"] == 1.0


def test_summarize_none_rates_for_empty_denominators():
    s = summarize(
        [
            score_document(
                golden(absent=["po"]),
                res(
                    {
                        "inv": fld("INV-1", status="unverified"),
                        "po": fld(None, "not_found", []),
                    }
                ),
                BLOCKS,
            )
        ]
    )
    a = s["all"]
    assert (
        a["copy_error_rate"] is None
        and a["copy_error_ci"] is None
        and a["evidence_accuracy"] is None
    )
    assert a["absent_given_rate"] == 0.0 and a["absent_given_ci"][0] == 0.0
    empty = summarize([])
    assert empty["all"]["accuracy"] is None and empty["usage"]["seconds_p50"] is None
    assert empty["contract_errors"] == {"n": 0, "items": []}


def test_wilson_known_case():
    lo, hi = wilson(1, 10)
    assert lo == pytest.approx(0.0179, abs=1e-3) and hi == pytest.approx(
        0.4042, abs=1e-3
    )
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0
    assert wilson(0, 0) is None


def test_summarize_usage_and_contract_errors():
    a = mixed()
    b = score_document(
        golden(),
        res(
            {},
            usage={
                "calls": 1,
                "prompt_tokens": 50,
                "completion_tokens": 5,
                "seconds": 8.0,
            },
        ),
        BLOCKS,
    )
    b["doc"] = "e.pdf"
    s = summarize([a, b])
    assert (
        s["usage"]["calls"] == 3
        and s["usage"]["prompt_tokens"] == 150
        and s["usage"]["seconds"] == 12.0
    )
    assert s["usage"]["seconds_p50"] == 6.0 and s["usage"][
        "seconds_p95"
    ] == pytest.approx(7.8)
    assert s["contract_errors"] == {"n": 1, "items": ["e.pdf: inv: field missing"]}


# ---- a real Tier A file ----


@pytest.fixture(scope="module")
def tier_a():
    return json.loads((GOLDEN_DIR / "invoice_classic_s1.json").read_text())


def perfect_result(g, answers=None):
    """One block per field whose content is the printed text; answers override a field's (value, label)."""
    blocks, fields, shown = [], {}, {}
    for i, (path, info) in enumerate(g["fields"].items()):
        value, src = (answers or {}).get(path, (info["value"], info))
        bid = f"p{src['page']}-b{i}"
        blocks.append(block(bid, src["printed"]))
        l, t, r, b = src["bbox"]
        box = bbox(l, t, r - l, b - t, src["page"])
        fields[path] = fld(value, evidence=[ev(bid, box=box)])
        node = shown
        *parents, leaf = path.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    for path in g["absent"]:
        fields[path] = fld(None, status="not_found", evidence=[])
    return res(fields, shown=shown), blocks


def test_real_tier_a_perfect_result(tier_a):
    result, blocks = perfect_result(tier_a)
    a = summarize([score_document(tier_a, result, blocks)])["all"]
    assert a["n"] == len(tier_a["fields"]) and a["absent_n"] == len(tier_a["absent"])
    assert a["coverage"] == 1.0 and a["accuracy"] == 1.0 and a["copy_errors"] == 0
    assert a["evidence_accuracy"] == 1.0 and a["given_value"] == 0
    assert (
        summarize([score_document(tier_a, result, blocks)])["contract_errors"]["n"] == 0
    )


def test_real_tier_a_decoy_result(tier_a):
    answers = {
        p: (ds[0]["value"], ds[0])
        for p, ds in tier_a["decoys"].items()
        if p in tier_a["fields"]
    }
    assert answers
    result, blocks = perfect_result(tier_a, answers)
    s = score_document(tier_a, result, blocks)
    for path in answers:
        ds = tier_a["decoys"][path]
        r = rec(s, path)
        assert r["decoy"] is not None and r["copy_error"] is not True and not r["right"]
        assert r["decoy"] == ds[0]["label"]
    assert s["contract_errors"] == []
    assert summarize([s])["all"]["wrong_field"] == len(answers)


def test_token_boundaries():
    assert not text_holds_item(
        "Eyes right", {"value": True, "printed": "☒ Yes"}, "boolean"
    )
    assert text_holds_item(
        "Insured: ☒ Yes", {"value": True, "printed": "☒ Yes"}, "boolean"
    )
    assert not text_holds_value("Total 16,006.76", "6,006.76", "string")
    assert text_holds_value("Total 6,006.76", "6,006.76", "string")
    assert not text_holds_value("Wattle Print", "att", "string")
    assert text_holds_value("phone:(08) 5550 6100", "(08) 5550 6100", "string")
    assert not texts_hold_item(
        ["16,006.76"], {"value": "6,006.76", "printed": "6,006.76"}, "string"
    )
    item = {"value": "a, b", "printed": "Marlin\nBalmain"}
    assert not texts_hold_item(["Marlin", "Balmainx"], item, "string")
    g = golden()
    r = rec(score_document(g, res({"inv": fld("att")}), [block("b1", "Wattle")]))
    assert r["copy_error"] is True


def test_merged_cell_lookup():
    merged = block(
        "b3",
        "x",
        type="Table",
        cells=[
            {
                "row": 0,
                "col": 0,
                "row_span": 2,
                "col_span": 2,
                "text": "Merged 5.00",
                "bbox": None,
            },
            {
                "row": 0,
                "col": 2,
                "row_span": 1,
                "col_span": 1,
                "text": "Other",
                "bbox": None,
            },
        ],
    )
    from tools.eval_extract import cited_text

    index = {"b3": merged}
    for r, c in ((0, 0), (1, 1), (1, 0)):
        assert (
            cited_text({"block_id": "b3", "cell": {"row": r, "col": c}}, index)
            == "Merged 5.00"
        )
    assert (
        cited_text({"block_id": "b3", "cell": {"row": 0, "col": 2}}, index) == "Other"
    )
    assert cited_text({"block_id": "b3", "cell": {"row": 1, "col": 2}}, index) == ""


# ---- the run mode ----

INVOICE = "invoice_classic_s1"


def lines_of(prompt: str) -> list[str]:
    inside = prompt.split("Document:\n```\n", 1)[1].split("\n```", 1)[0]
    return inside.split("\n") if inside else []


def reading(golden_file: dict, sabotage=(), silent=False):
    """A fake model server's reply: answers from the golden labels, citing the line that holds each printed text;
    `sabotage` paths get a quote that is not on the line until the repair pass; `silent` answers null for all."""
    from lexer_studio.retrieval.answer import normalize

    def reply(body):
        prompt = body["messages"][0]["content"]
        if "structured_outputs" not in body:  # a probe
            return "ok"
        repairing = REPAIR_NOTE in prompt.split("\n```", 1)[1]
        lines = lines_of(prompt)
        out = {}
        for path in body["structured_outputs"]["json"]["properties"]:
            label_ = golden_file["fields"].get(path)
            hit = next((x for x in lines if label_ and normalize(label_["printed"]) in normalize(x)), None)
            if hit is None or silent:
                out[path] = {"evidence": [], "value": None}
                continue
            quote = "NOT ON THE LINE" if path in sabotage and not repairing else label_["printed"]
            out[path] = {"evidence": [{"block": re.match(r"\[([^\]]+)\]", hit)[1], "quote": quote}],
                         "value": label_["value"]}
        return json.dumps(out)

    return reply


@pytest.fixture
def invoice(parsed):
    response, _ = parsed(f"extract/{INVOICE}.pdf")
    golden_file = json.loads((GOLDEN_DIR / f"{INVOICE}.json").read_text())
    item = {"stem": INVOICE, "golden": golden_file, "pdf": Path("unused.pdf")}
    return item, response


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    from lexer_studio.gpu import models

    rec_ = CallRecorder(tmp_path / "calls.jsonl")
    monkeypatch.setattr(models, "_post", rec_.wrap(models._post))
    return rec_


def make_run(tmp_path, name, item, response, session, recorder, **kw):
    """A run directory holding one document, laid out as main() writes it; returns (run_dir, result, scored)."""
    run_dir = tmp_path / name
    (run_dir / "results").mkdir(parents=True)
    root = tmp_path / "root"
    (root / "parsed").mkdir(parents=True, exist_ok=True)
    (root / "parsed" / f"{item['stem']}.json").write_text(response.model_dump_json())
    golden_dir = tmp_path / "golden"
    golden_dir.mkdir(exist_ok=True)
    write_json(golden_dir / f"{item['stem']}.json", item["golden"])
    write_json(run_dir / "config.json", {
        "tier": "A", "root": str(root), "golden_dir": str(golden_dir), "constants": {"MAX_MODEL_LEN": 8192},
    })
    recorder.path = run_dir / "calls.jsonl"
    result, scored = run_document(item, response, results_dir=run_dir / "results", session=None, root=root,
                                  recorder=recorder, **kw)
    return run_dir, result, scored


def test_run_document_with_a_label_reading_model(tmp_path, invoice, model_server, recorder):
    item, response = invoice
    model_server.reply = reading(item["golden"])
    run_dir, result, scored = make_run(tmp_path, "r", item, response, None, recorder)

    assert (run_dir / "results" / f"{INVOICE}.json").exists()
    assert result["extraction"]["processing"]["strategy"] == "document" and result["skipped"] is None
    assert result["pages"] == 1 and result["doc_chars"] > 0 and result["index_seconds"] is None
    stored = read_json(run_dir / "results" / f"{INVOICE}.json")
    assert stored["extraction"]["fields"]["invoice_number"]["evidence"][0]["quote"]  # values and quotes live here
    present = [r for r in scored["records"] if r["item"] == "present"]
    cited = [r for r in present if r["status"] != "missing" and r["status"] != "not_found"]
    assert len(cited) >= 0.8 * len(present) and all(r["covered"] for r in cited if r["verified"])

    calls = read_calls(run_dir)
    assert len(calls) == result["extraction"]["usage"]["calls"] >= 3
    assert all(set(c) == set(CALL_KEYS_FOR_TESTS) and c["kind"] == "group" and c["doc"] == INVOICE for c in calls)
    assert all(c["http_status"] == 200 and c["prompt_chars"] > c["doc_chars"] > 0 and c["fields"] >= 1 for c in calls)
    assert sum(c["fields"] for c in calls) == len(item["golden"]["fields"]) + len(item["golden"]["absent"])

    summary = summarize_run(run_dir)
    write_json(run_dir / "summary.json", summary)
    leaks = [v["printed"] for v in item["golden"]["fields"].values() if len(v["printed"]) >= 6]
    from lexer_studio.extract.context import document_view

    leaks += [line.text.split("] ", 1)[1] for line in document_view(response).lines if len(line.text) > 25]
    paths = " ".join(item["golden"]["fields"]) + " " + " ".join(item["golden"]["absent"])
    for name in ("calls.jsonl", "summary.json"):
        text = (run_dir / name).read_text()
        assert not [x for x in leaks if x in text and x not in paths], name
    assert summary["scores"]["all"]["n"] == len(present)


CALL_KEYS_FOR_TESTS = (
    "doc", "repeat", "kind", "step", "fields", "prompt_chars", "doc_chars", "table_chars", "prompt_tokens",
    "cached_tokens", "completion_tokens", "finish_reason", "http_status", "error", "seconds", "started", "thinking",
)


def test_coordinates_of_evidence_and_labels_agree_on_a_real_parse(tmp_path, invoice, model_server, recorder):
    item, response = invoice
    model_server.reply = reading(item["golden"])
    _, _, scored = make_run(tmp_path, "r", item, response, None, recorder)
    covered = [r for r in scored["records"] if r["item"] == "present" and r["covered"]]
    assert len(covered) >= 10
    assert all(r["evidence_ok"] for r in covered)  # the evidence boxes cover the labels' boxes (same frame)


def test_scored_records_carry_type_confidence_signals_and_repaired(tmp_path, invoice, model_server, recorder):
    item, response = invoice
    model_server.reply = reading(item["golden"])
    _, _, scored = make_run(tmp_path, "r", item, response, None, recorder)
    by = {r["path"]: r for r in scored["records"]}
    assert by["invoice_number"]["type"] == "string" and by["invoice_date"]["type"] == "date"
    assert by["invoice_number"]["repaired"] is False
    # the fake server's tokens are words that don't join into the reply text, so no signal reaches the record
    assert all(r["extract_confidence"] is None and r["signal_block"] is None and r["signal_value"] is None
               for r in scored["records"])

    f = fld("INV-1", granular_confidence={"parse_confidence": 1.0, "extract_confidence": 0.9215, "weakest": None},
            signals={"block": 0.95, "value": 0.97}, repaired=True)
    record = rec(score_document(golden(), res({"inv": f}), BLOCKS))
    assert (record["type"], record["extract_confidence"], record["signal_block"], record["signal_value"],
            record["repaired"]) == ("string", 0.9215, 0.95, 0.97, True)
    bare = rec(score_document(golden(), res({"inv": fld("INV-1")}), BLOCKS))
    assert bare["extract_confidence"] is None and bare["signal_block"] is None and bare["signal_value"] is None


def test_knobs_change_behaviour(tmp_path, monkeypatch, invoice, model_server, recorder):
    from lexer_studio.extract import run
    from lexer_studio.extract.schema import compile_schema

    item, response = invoice
    model_server.reply = reading(item["golden"])
    compiled = compile_schema(item["golden"]["schema"])

    def calls_with(size):
        monkeypatch.setattr(run, "group_leaves", run.group_leaves)  # restored at teardown
        apply_knobs({"group_size": size}, monkeypatch.setattr)
        recorder.calls.clear()
        run_document(item, response, results_dir=tmp_path, session=None, root=tmp_path, recorder=recorder)
        return len(recorder.calls)

    assert calls_with(4) > calls_with(8)

    assert not run.needs_search(response, compiled)
    apply_knobs({"budget": 50, "reply_tokens": 100, "timeout": 9.0}, monkeypatch.setattr)
    assert (run.CONTEXT_TOKENS, run.REPLY_TOKENS, run.TIMEOUT_S) == (50, 100, 9.0)
    assert run.needs_search(response, compiled)

    recorder.calls.clear()
    result, scored = run_document(item, response, results_dir=tmp_path, session=None, root=tmp_path,
                                  recorder=recorder, strategy="document")
    assert result["skipped"] == "does not fit" and result["extraction"] is None and scored is None
    assert result["auto_strategy"] == "search" and not recorder.calls
    assert read_json(tmp_path / f"{INVOICE}.json")["skipped"] == "does not fit"


def test_instruction_knob_replaces_the_prompt_instruction(monkeypatch, invoice, model_server, recorder, tmp_path):
    from lexer_studio.extract import run

    item, response = invoice
    model_server.reply = reading(item["golden"])
    before = constants_in_effect({})["INSTRUCTION_SHA256"]
    apply_knobs({"instruction": "Read the fields carefully."}, monkeypatch.setattr)
    assert run.INSTRUCTION == "Read the fields carefully."
    assert constants_in_effect({})["INSTRUCTION_SHA256"] != before
    run_document(item, response, results_dir=tmp_path, session=None, root=tmp_path, recorder=recorder)
    prompts = [json.loads(r.content)["messages"][0]["content"] for r in model_server.requests
               if r.url.path == "/v1/chat/completions"]
    assert prompts and all(p.startswith("Read the fields carefully.") for p in prompts)


def test_the_instruction_path_is_saved_as_a_string_and_read_back(tmp_path):
    file = tmp_path / "instruction.txt"
    file.write_text("Read the fields carefully.")
    args = make_parser().parse_args(["--tier", "A", "--instruction", str(file)])
    saved = saved_args(args)
    assert saved["instruction"] == str(file)
    assert json.loads(json.dumps(saved)) == saved  # what write_json needs
    assert read_instruction(args.instruction) == read_instruction(saved["instruction"]) == "Read the fields carefully."
    assert read_instruction(None) is None
    assert saved_args(make_parser().parse_args(["--tier", "A"]))["instruction"] is None


def test_front_knob_sets_the_first_page_share(monkeypatch, model_server):
    from lexer_studio.extract import context

    assert constants_in_effect({})["FRONT_TOKENS"] == context.FRONT_TOKENS
    apply_knobs({"front": None}, monkeypatch.setattr)
    assert context.FRONT_TOKENS != 0
    apply_knobs({"front": 0}, monkeypatch.setattr)
    assert context.FRONT_TOKENS == 0 and constants_in_effect({"front": 0})["FRONT_TOKENS"] == 0
    apply_knobs({"front": 250}, monkeypatch.setattr)
    assert context.FRONT_TOKENS == 250


def test_hits_knob_and_forced_strategies(monkeypatch):
    from lexer_studio.extract import context, run

    apply_knobs({"hits": 3}, monkeypatch.setattr)
    assert run.search_context.keywords == {"hits": 3} and run.search_context.func is context.search_context
    apply_knobs({"strategy": "search"}, monkeypatch.setattr)
    assert run.choose_strategy(context.DocumentView((), 0), 10) == "search"
    apply_knobs({"strategy": "document"}, monkeypatch.setattr)
    assert run.choose_strategy(context.DocumentView((), 10**9), 10) == "document"


def test_forced_search_indexes_once_and_reuses_the_cached_vectors(tmp_path, monkeypatch, invoice, model_server,
                                                                   session, recorder):
    item, response = invoice
    model_server.reply = reading(item["golden"])
    apply_knobs({"strategy": "search"}, monkeypatch.setattr)

    def embeds():  # indexing's passages; search embeds queries, which start with the instruction
        return sum(r.url.path == "/v1/embeddings" and not json.loads(r.content)["input"][0].startswith("Instruct:")
                   for r in model_server.requests)

    first, _ = run_document(item, response, results_dir=tmp_path, session=session, root=tmp_path, recorder=recorder)
    assert first["extraction"]["processing"]["strategy"] == "search" and first["auto_strategy"] == "document"
    assert first["index_seconds"] is not None and embeds() >= 1
    assert (tmp_path / "parsed" / f"{INVOICE}.vectors.npy").exists()
    meta = read_json(tmp_path / "parsed" / f"{INVOICE}.vectors.meta.json")
    assert set(meta) == {"chunker", "size", "embedding_model", "entries"} and meta["size"] == 1000

    before = embeds()
    second, _ = run_document(item, response, results_dir=tmp_path, session=session, root=tmp_path,
                             recorder=recorder, repeat=2)
    assert second["index_seconds"] is None and embeds() == before
    assert (tmp_path / result_name(INVOICE, 2)).exists() and result_name(INVOICE, 2) == f"{INVOICE}.r2.json"

    meta["size"] = 500  # a vector set made with other settings is not reused
    write_json(tmp_path / "parsed" / f"{INVOICE}.vectors.meta.json", meta)
    _, seconds = index_document(session, response, tmp_path, INVOICE)
    assert seconds is not None and embeds() > before


def test_repair_calls_are_tagged(tmp_path, invoice, model_server, recorder):
    item, response = invoice
    model_server.reply = reading(item["golden"], sabotage={"invoice_number"})
    _, result, scored = make_run(tmp_path, "r", item, response, None, recorder, repair=True)
    repairs = [c for c in recorder.calls if c["kind"] == "repair"]
    assert len(repairs) >= 1 and all(c["fields"] == 1 for c in repairs)
    assert result["extraction"]["processing"]["repairs"] == len(repairs)
    number = next(r for r in scored["records"] if r["path"] == "invoice_number")
    assert number["repaired"] is True and number["verified"] and number["confidence"] != "high"
    stats = repair_stats([scored], recorder.calls)
    assert stats["fields"] == 1 and stats["right"] == 1 and stats["calls"] == len(repairs)
    assert stats["coverage_without_repaired_right"] < stats["coverage"]


def test_prompt_facts_count_chars_and_table_lines():
    doc = ["[p1-b1] Text: hello", "[p2-b3.r0] Table header: a | b", "[p2-b3.r1] Table row: 1 | 2", "[p2-b4] Text: x"]
    fields = "Fields:\n- x (text): the x\n- y (number)"
    prompt = "Extract.\n\nDocument:\n```\n" + "\n".join(doc) + "\n```\n\n" + fields
    facts = prompt_facts(prompt)
    assert facts == {
        "prompt_chars": len(prompt), "doc_chars": len("\n".join(doc)), "table_chars": len(doc[1]) + len(doc[2]),
        "fields": 2, "repair": False,
    }
    note = f"{REPAIR_NOTE} x failed the check: no evidence was given."
    repair = prompt.replace("\n```\n\nFields", f"\n```\n\n{note}\n\nFields")
    assert prompt_facts(repair)["repair"] is True and prompt_facts(repair)["fields"] == 2
    assert prompt_facts(prompt.replace(doc[0], f"[p1-b1] Text: {REPAIR_NOTE} x"))["repair"] is False  # in the document


def fake_post(reply=None, error=None):
    sent = []

    def post(base_url, path, body, timeout):
        sent.append((path, body))
        if error:
            raise error
        return reply

    return post, sent


def chat_body(prompt="Document:\n```\n[a] Text: t\n```\n\nFields:\n- x (text)"):
    return {"messages": [{"role": "user", "content": prompt}], "max_tokens": 5}


def test_recorder_reads_usage_cached_tokens_and_passes_other_paths(tmp_path):
    reply = {"choices": [{"finish_reason": "length"}], "usage": {
        "prompt_tokens": 100, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 64}}}
    post, _ = fake_post(reply)
    rec_ = CallRecorder(tmp_path / "calls.jsonl")
    wrapped = rec_.wrap(post)
    rec_.start_document("d", 2)
    assert wrapped("http://x", "/v1/chat/completions", chat_body(), 5) is reply
    wrapped("http://x", "/v1/embeddings", {"input": ["a"]}, 5)
    (call,) = rec_.calls
    assert call["cached_tokens"] == 64 and call["prompt_tokens"] == 100 and call["completion_tokens"] == 7
    assert call["finish_reason"] == "length" and call["http_status"] == 200 and call["error"] is None
    assert (call["doc"], call["repeat"], call["kind"], call["fields"], call["thinking"]) == ("d", 2, "group", 1, False)
    assert read_calls(tmp_path) == rec_.calls

    reply["usage"].pop("prompt_tokens_details")
    wrapped("http://x", "/v1/chat/completions", chat_body(), 5)
    assert rec_.calls[-1]["cached_tokens"] is None


def test_recorder_records_errors_and_reraises(tmp_path):
    status = httpx.Response(400, request=httpx.Request("POST", "http://x"))
    for error, code, name in (
        (httpx.HTTPStatusError("bad", request=status.request, response=status), 400, "HTTPStatusError"),
        (RuntimeError("down"), None, "RuntimeError"),
    ):
        post, _ = fake_post(error=error)
        rec_ = CallRecorder()
        with pytest.raises(type(error)):
            rec_.wrap(post)("http://x", "/v1/chat/completions", chat_body(), 5)
        (call,) = rec_.calls
        assert (call["http_status"], call["error"], call["prompt_tokens"]) == (code, name, None)
        assert call["seconds"] is not None
        assert "down" not in json.dumps(call)


def test_recorder_sets_thinking_on_the_request():
    reply = {"choices": [{"finish_reason": "stop"}], "usage": {}}
    post, sent = fake_post(reply)
    rec_ = CallRecorder(thinking=True)
    body = chat_body() | {"chat_template_kwargs": {"enable_thinking": False}}
    rec_.wrap(post)("http://x", "/v1/chat/completions", body, 5)
    assert sent[0][1]["chat_template_kwargs"]["enable_thinking"] is True and rec_.calls[0]["thinking"] is True


def test_cached_parse_reuses_a_matching_cache_only(tmp_path, invoice):
    from lexer_studio.parse.version import parse_version

    item, response = invoice
    item = {**item, "pdf": tmp_path / "x.pdf"}
    item["pdf"].write_bytes(b"%PDF-1.4 first")
    made = []

    def parse(path):
        made.append(path)
        return response

    _, how, _ = cached_parse(item, tmp_path, parse)
    assert how == "parsed" and len(made) == 1
    meta = read_json(tmp_path / "parsed" / f"{INVOICE}.meta.json")
    assert meta["parse_version"] == parse_version() and meta["pages"] == 1 and meta["status"] == "succeeded"
    assert set(meta) == {"pdf_sha256", "parse_version", "seconds", "pages", "status", "timeout_stage"}
    assert cached_parse(item, tmp_path, parse)[1] == "cached" and len(made) == 1
    item["pdf"].write_bytes(b"%PDF-1.4 second")  # another file: parse again
    assert cached_parse(item, tmp_path, parse)[1] == "parsed" and len(made) == 2
    write_json(tmp_path / "parsed" / f"{INVOICE}.meta.json", {**read_json(tmp_path / "parsed" / f"{INVOICE}.meta.json"),
                                                              "parse_version": "old"})
    assert cached_parse(item, tmp_path, parse)[1] == "parsed" and len(made) == 3


def test_rescore_reproduces_the_summary_and_compares_runs(tmp_path, invoice, model_server, recorder, capsys):
    item, response = invoice
    model_server.reply = reading(item["golden"])
    first, _, _ = make_run(tmp_path, "one", item, response, None, recorder)
    write_json(first / "summary.json", summarize_run(first))
    model_server.reply = reading(item["golden"], silent=True)
    second, _, _ = make_run(tmp_path, "two", item, response, None, recorder)

    assert summarize_run(first) == read_json(first / "summary.json")
    assert rescore([first], None) == 0
    out = capsys.readouterr().out
    assert "stored summary.json is identical" in out and "by field (kind:path)" in out
    assert "invoice_classic" not in out.replace(INVOICE, "")  # no stray document text

    assert rescore([first, second], tmp_path / "both.json") == 0
    out = capsys.readouterr().out
    assert "== headline rows" in out and "flips one -> two by kind" in out
    both = read_json(tmp_path / "both.json")
    assert set(both) == {str(first), str(second)}
    assert both[str(second)]["scores"]["all"]["covered"] == 0 < both[str(first)]["scores"]["all"]["covered"]


def test_resume_skips_finished_documents(tmp_path, invoice, model_server, session, recorder):
    from lexer_studio.parse.version import parse_version

    item, response = invoice
    item = {**item, "pdf": GOLDEN_DIR.parent / "generated" / "extract" / f"{INVOICE}.pdf"}
    root = tmp_path / "root"
    (root / "parsed").mkdir(parents=True)
    (root / "parsed" / f"{INVOICE}.json").write_text(response.model_dump_json())
    write_json(root / "parsed" / f"{INVOICE}.meta.json", {
        "pdf_sha256": hashlib.sha256(item["pdf"].read_bytes()).hexdigest(), "parse_version": parse_version(),
        "seconds": 1.0, "pages": 1, "status": "succeeded", "timeout_stage": None,
    })
    model_server.reply = reading(item["golden"])
    run_dir = tmp_path / "run"
    (run_dir / "results").mkdir(parents=True)
    args = argparse.Namespace(repeat=2, strategy="auto", repair=False, concurrency=None)

    def chats():
        return sum(r.url.path == "/v1/chat/completions" for r in model_server.requests)

    (run_dir / "results" / result_name(INVOICE, 1)).write_text("{}")  # repeat 1 is already done
    assert run_main([item], root, recorder, run_dir, args, lambda: contextlib.nullcontext(session)) == 0
    after_first = chats()
    assert after_first >= 3 and (run_dir / "results" / result_name(INVOICE, 2)).exists()
    assert read_json(run_dir / "results" / result_name(INVOICE, 1)) == {}  # untouched
    assert run_main([item], root, recorder, run_dir, args, lambda: contextlib.nullcontext(session)) == 0
    assert chats() == after_first
    assert sorted(p.name for p in (run_dir / "results").glob("*")) == [f"{INVOICE}.json", f"{INVOICE}.r2.json"]


# ---- the analyses on small hand-made inputs ----


def crec(kind, extract, block_=None, value=None, right=True, copy_error=False, verified=True, item="present"):
    return {"item": item, "type": kind, "extract_confidence": extract, "signal_block": block_, "signal_value": value,
            "right": right, "copy_error": copy_error, "verified": verified, "path": "p", "repaired": False,
            "covered": verified and right}


def test_bands():
    assert [band(v) for v in (0.0, 0.49, 0.5, 0.79, 0.8, 0.9, 0.95, 0.989, 0.99, 1.0)] == [
        "<0.5", "<0.5", "0.5-0.8", "0.5-0.8", "0.8-0.9", "0.9-0.95", "0.95-0.99", "0.95-0.99", ">=0.99", ">=0.99"]


def test_auroc():
    assert auroc([0.9, 0.8, 0.7, 0.95, 0.99], [0.1, 0.2, 0.3, 0.4, 0.5]) == 1.0
    assert auroc([0.1, 0.2, 0.3, 0.4, 0.5], [0.9, 0.8, 0.7, 0.95, 0.99]) == 0.0
    assert auroc([0.5] * 5, [0.5] * 5) == 0.5
    assert auroc([0.9] * 4, [0.1] * 5) is None and auroc([0.9] * 5, [0.1] * 4) is None
    # 24 of 25 right-above-wrong pairs, and one tie counting half
    assert auroc([0.9, 0.9, 0.9, 0.9, 0.3], [0.3, 0.1, 0.1, 0.1, 0.1]) == pytest.approx(24.5 / 25)


def test_confidence_bands_counts_nulls_and_wrongs():
    rows = [crec("number", 0.995, 0.999, 0.996)] * 5
    rows += [crec("number", 0.6, 0.7, 0.85, right=False)] * 5
    rows += [crec("number", 0.97, 0.98, 0.99, copy_error=True)]  # right value, copy error: wrong
    rows += [crec("string", None)] * 2 + [crec("string", 0.2, None, None, right=False)]
    rows += [crec("number", 0.1, right=False, verified=False), crec("number", None, item="absent")]  # not counted
    out = confidence_bands([{"records": rows}])
    ec = out["extract_confidence"]
    assert ec["by_type"]["number"]["bands"][">=0.99"] == {"right": 5, "wrong": 0}
    assert ec["by_type"]["number"]["bands"]["0.5-0.8"] == {"right": 0, "wrong": 5}
    assert ec["by_type"]["number"]["bands"]["0.95-0.99"] == {"right": 0, "wrong": 1}
    assert ec["by_type"]["string"]["null"] == {"right": 2, "wrong": 0}
    assert ec["by_type"]["string"]["bands"]["<0.5"] == {"right": 0, "wrong": 1}
    assert ec["by_type"]["number"]["auroc"] == 1.0 and ec["by_type"]["string"]["auroc"] is None
    assert out["value"]["by_type"]["number"]["bands"]["0.8-0.9"] == {"right": 0, "wrong": 5}
    assert out["block"]["all"]["null"] == {"right": 2, "wrong": 1}


def test_token_fit_recovers_known_coefficients():
    rows = [(round(20 + 0.25 * text + 0.5 * table), text, table)
            for text, table in ((1000, 0), (2000, 100), (3000, 900), (500, 400), (4000, 50), (800, 800))]
    fit = token_fit(rows)
    assert fit["k0"] == pytest.approx(20, abs=1) and fit["k_text"] == pytest.approx(0.25, abs=0.001)
    assert fit["k_table"] == pytest.approx(0.5, abs=0.002) and fit["n"] == 6
    no_tables = token_fit([(100 + t // 4, t, 0) for t in (400, 800, 1200, 2000)])
    assert no_tables["k_table"] is None and no_tables["k_text"] == pytest.approx(0.25)
    assert token_fit([(10, 100, 0)]) is None and token_fit([(10, 100, 0), (20, 100, 0), (30, 100, 0)]) is None


def call(kind="group", fields=4, chars=4000, doc=3000, table=0, prompt=1000, completion=100, finish="stop",
         status=200, error=None, seconds=1.0, cached=None):
    return {"doc": "d", "repeat": 1, "kind": kind, "step": None, "fields": fields, "prompt_chars": chars,
            "doc_chars": doc, "table_chars": table, "prompt_tokens": None if error else prompt,
            "cached_tokens": cached, "completion_tokens": None if error else completion,
            "finish_reason": None if error else finish, "http_status": status, "error": error, "seconds": seconds,
            "started": 0.0, "thinking": False}


def test_token_stats():
    calls = [
        call(prompt=1000, completion=100, cached=500), call(prompt=2000, chars=8000, doc=7000, table=1000,
                                                              completion=300, fields=8, cached=1000),
        call(prompt=3000, chars=12000, doc=11000, table=500, completion=2048, finish="length", fields=8),
        call(prompt=1500, chars=6000, doc=5000, table=200, completion=80, fields=8),
        call(error="ReadTimeout", status=None), call(status=400, error="HTTPStatusError"),
        call(kind="repair", fields=1, prompt=900, completion=50), call(kind="probe", prompt=7777),
    ]
    out = token_stats(calls, 8192)
    assert out["group_calls"] == 6 and out["with_usage"] == 4
    assert out["max_prompt_tokens"] == 3000 and out["max_total_tokens"] == 5048 and out["model_len"] == 8192
    assert out["truncations"] == 1 and out["errors"] == {"400": 1, "ReadTimeout": 1}
    assert out["completion_by_fields"]["4"]["n"] == 1 and out["completion_by_fields"]["8"]["max"] == 2048
    assert out["cached"] == {"calls": 2, "cached_tokens": 1500, "prompt_tokens": 3000, "share": 0.5}
    assert out["tokens_per_char_p50"] == pytest.approx(0.25) and out["fit"] is not None
    assert token_stats([call()], 8192)["cached"] is None


def result_of(stem, pages, seconds, calls=3, repeat=1, index=None, valid=True, issues=()):
    return {"doc": stem, "repeat": repeat, "pages": pages, "doc_chars": 10, "auto_strategy": "document",
            "skipped": None, "index_seconds": index, "seconds": seconds,
            "extraction": {"usage": {"calls": calls}, "processing": {"strategy": "document"}, "schema_valid": valid,
                           "schema_issues": [{"path": "x", "keyword": "k", "code": c, "message": "m"} for c in issues]}}


def test_time_by_page_bins_and_calls():
    results = [result_of("a", 1, 2.0), result_of("b", 2, 3.0), result_of("c", 10, 5.0), result_of("d", 11, 8.0),
               result_of("e", 150, 20.0, index=4.0), result_of("f", 151, 90.0, index=6.0),
               {**result_of("g", 5, 0), "extraction": None, "skipped": "does not fit"}]
    calls = [call(seconds=1.0), call(seconds=3.0), call(kind="repair", seconds=2.0), call(error="X", seconds=99),
             call(kind="probe", seconds=50)]
    out = time_stats(results, calls)
    assert [out["by_pages"][b]["n"] for b in ("1", "2-10", "11-50", "51-150", ">150")] == [1, 2, 1, 1, 1]
    assert out["by_pages"]["2-10"]["p50"] == 4.0 and out["by_pages"][">150"]["p95"] == 90.0
    assert out["call_seconds"]["group"]["p50"] == 2.0 and out["call_seconds"]["repair"]["n"] == 1
    assert "probe" not in out["call_seconds"]
    assert out["index"]["n"] == 2 and out["index"]["total"] == 10.0 and out["index"]["max"] == 6.0
    assert len(out["documents"]) == 6


def test_schema_validity_counts_codes_apart():
    results = [result_of("a", 1, 1.0), result_of("b", 1, 1.0, valid=False, issues=("required", "type", "type")),
               result_of("c", 1, 1.0, valid=False, issues=("type",))]
    assert schema_validity(results) == {"documents": 3, "invalid": 2, "codes": {"required": 1, "type": 3},
                                        "docs": ["b#1", "c#1"]}


def test_flips_and_headline():
    def doc(name, kind, state):
        return {"doc": name, "repeat": 1, "kind": kind, "records": [
            {"item": "present", "path": p, "right": r, "covered": c} for p, (r, c) in state.items()]}

    a = [doc("x", "invoice", {"f1": (True, True), "f2": (True, False), "f3": (False, False), "f4": (True, True)}),
         doc("y", "legal", {"g": (True, True)})]
    b = [doc("x", "invoice", {"f1": (False, False), "f2": (True, True), "f3": (True, False), "f4": (True, True)}),
         doc("z", "legal", {"g": (False, False)})]
    out = flips(a, b)
    assert out["invoice"] == {
        "right_to_wrong": 1, "wrong_to_right": 1, "covered_to_not": 1, "not_to_covered": 1, "n": 4}
    assert "legal" not in out and out["all"]["n"] == 4  # only documents both runs scored
    summary = {"runs": {"scored": 2}, "scores": {"all": {
        "n": 5, "accuracy": 0.8, "coverage": 0.6, "copy_error_rate": None, "absent_given_rate": 0.0,
        "evidence_accuracy": 1.0}}}
    row = headline("run", summary)
    assert "accuracy 0.800" in row and "coverage 0.600" in row and "copy errors -" in row


# ---- the prefix probe ----


def test_prefix_probe_order_and_nonce_placement(tmp_path, monkeypatch, invoice, model_server, recorder):
    from lexer_studio.extract import run
    from lexer_studio.extract.schema import compile_schema

    item, response = invoice
    apply_knobs({"group_size": 4}, monkeypatch.setattr)
    model_server.reply = reading(item["golden"])
    out = probe_document(item, response, recorder, rounds=2)
    assert out["skipped"] is None and len(out["rounds"]) == 2
    chat = [json.loads(r.content) for r in model_server.requests if r.url.path == "/v1/chat/completions"]
    assert len(chat) == 8 and all(b["max_tokens"] == 1 for b in chat)
    assert all("structured_outputs" not in b and "logprobs" not in b for b in chat)
    assert all(b["chat_template_kwargs"] == {"enable_thinking": False} for b in chat)
    assert [(c["kind"], c["step"]) for c in recorder.calls] == [("probe", s) for s in (1, 2, 3, 4)] * 2

    first = [b["messages"][0]["content"] for b in chat[:4]]
    nonce = re.match(r"Run [0-9a-f]{32}\.\n", first[0])
    assert nonce and first[1] == first[0]  # step 2 repeats step 1
    p1, p2 = first[0][nonce.end():], first[2][nonce.end():]
    assert first[2].startswith(nonce.group()) and p1 != p2  # step 3: the same nonce, the second group's prompt
    other = re.match(r"Run [0-9a-f]{32}\.\n", first[3])
    assert other and other.group() != nonce.group() and first[3][other.end():] == p2
    second = re.match(r"Run [0-9a-f]{32}\.\n", chat[4]["messages"][0]["content"])
    assert second.group() != nonce.group()  # fresh nonces each round

    # the prompts are the ones extract builds for its first two groups
    prompts, _ = probe_prompts(item, response)
    assert [p1, p2] == prompts
    model_server.requests.clear()
    run.extract(response, compile_schema(item["golden"]["schema"]))
    sent = {json.loads(r.content)["messages"][0]["content"] for r in model_server.requests
            if r.url.path == "/v1/chat/completions"}
    assert set(prompts) <= sent


def test_prefix_probe_skips_search_and_single_group_documents(invoice, monkeypatch, model_server, recorder):
    item, response = invoice
    apply_knobs({"group_size": 100}, monkeypatch.setattr)
    assert probe_document(item, response, recorder) == {"skipped": "fewer than two groups", "rounds": []}
    apply_knobs({"group_size": 4, "budget": 50}, monkeypatch.setattr)
    assert probe_document(item, response, recorder) == {"skipped": "strategy is search", "rounds": []}
    assert not [r for r in model_server.requests if r.url.path == "/v1/chat/completions"]


def test_probe_summary_medians():
    rounds = [{"t1": 2.0, "t2": 1.0, "t3": 1.0, "t4": 2.0, "prompt_tokens": 1000, "cached_tokens": 900},
              {"t1": 2.0, "t2": 0.5, "t3": 1.5, "t4": 2.0, "prompt_tokens": 1000, "cached_tokens": 700},
              {"t1": 2.0, "t2": 1.5, "t3": 0.5, "t4": 2.0, "prompt_tokens": 1000, "cached_tokens": None}]
    out = probe_summary({"a": {"skipped": None, "rounds": rounds},
                         "b": {"skipped": "strategy is search", "rounds": []}})
    assert out["documents"]["a"] == {"t2_t1": 0.5, "t3_t4": 0.5, "cached_share": 0.8, "rounds": 3}
    assert out["documents"]["b"] == {"skipped": "strategy is search"} and out["overall"]["rounds"] == 3


# ---- Tier B inputs ----


def test_tier_b_paths_splits_and_scan_twins(tmp_path):
    data = tmp_path / "fe"
    (data / "labels").mkdir(parents=True)
    write_json(data / "manifest.json", [
        {"id": "acct-x", "pdf": {"url": "u"}},
        {"id": "arxiv-y", "pdf": {"path": str(tmp_path / "elsewhere" / "y.pdf")}},
        {"id": "legal-z", "pdf": {"url": "u"}},
    ])
    for stem, split, kind in (("acct-x", "dev", "accounts"), ("acct-x_scan", "dev", "accounts"),
                              ("arxiv-y", "holdout", "arxiv"), ("legal-z", "dev", "legal")):
        write_json(data / "labels" / f"{stem}.json", {"tier": "B", "split": split, "kind": kind, "doc": f"{stem}.pdf"})
    write_json(data / "labels" / "other.json", {"tier": "A", "kind": "invoice", "doc": "other.pdf"})

    dev = select_documents("B", "dev", data_dir=data)
    assert [(d["stem"], d["pdf"]) for d in dev] == [
        ("acct-x", data / "pdfs" / "acct-x.pdf"), ("acct-x_scan", data / "pdfs" / "acct-x_scan.pdf"),
        ("legal-z", data / "pdfs" / "legal-z.pdf")]
    (hold,) = select_documents("B", "holdout", data_dir=data)
    assert hold["pdf"] == tmp_path / "elsewhere" / "y.pdf"
    assert [d["stem"] for d in select_documents("B", "dev", ["legal-z"], data_dir=data)] == ["legal-z"]
    assert [d["stem"] for d in select_documents("B", "dev", kinds=["accounts"], data_dir=data)] == [
        "acct-x", "acct-x_scan"]
    with pytest.raises(ValueError, match="needs --split"):
        select_documents("B", None, data_dir=data)
    with pytest.raises(ValueError, match="no golden file for nope"):
        select_documents("B", "dev", ["nope"], data_dir=data)


def test_tier_a_selection_finds_the_golden_files_and_pdfs():
    items = select_documents("A", docs=[INVOICE])
    assert [i["stem"] for i in items] == [INVOICE] and items[0]["pdf"].name == f"{INVOICE}.pdf"
    assert len(select_documents("A")) == len(list(GOLDEN_DIR.glob("*.json")))
    with pytest.raises(ValueError, match="Tier B"):
        select_documents("A", "dev")


def test_parser_defaults_and_csv_options():
    from tools.eval_extract import make_parser

    args = make_parser().parse_args(
        ["--tier", "B", "--split", "dev", "--docs", "a,b", "--kinds", "legal", "--group-size", "4", "--repair"]
    )
    assert (args.tier, args.split, args.docs, args.kinds, args.group_size, args.repair) == (
        "B", "dev", ["a", "b"], ["legal"], 4, True)
    assert (args.repeat, args.strategy, args.rounds, args.thinking, args.resume) == (1, "auto", 3, False, None)
    assert make_parser().parse_args(["--rescore", "x", "y"]).rescore == [Path("x"), Path("y")]


# ---- try mode: a schema on any document, no labels ----


@pytest.fixture
def try_setup(tmp_path, parsed, model_server):
    """(items, compiled, parse stub, out dir) for the generated invoice: the stub 'parses' by copying the fixture's
    parse (response and work directory with its page images)."""
    import shutil

    from lexer_studio.extract.schema import compile_schema
    from tools.eval_extract import try_items

    response, workdir = parsed(f"extract/{INVOICE}.pdf")
    golden_file = json.loads((GOLDEN_DIR / f"{INVOICE}.json").read_text())
    pdf = GOLDEN_DIR.parent / "generated" / "extract" / f"{INVOICE}.pdf"
    items = try_items([pdf])
    out = tmp_path / "out"
    made = []

    def parse(path):
        made.append(path)
        shutil.copytree(workdir, out / "parsed" / f"{items[0]['sha']}.work", dirs_exist_ok=True)
        return response

    model_server.reply = reading(golden_file)
    return items, compile_schema(golden_file["schema"]), parse, out, golden_file, made


def test_try_writes_the_response_and_prints_the_table(try_setup, capsys):
    from tools.eval_extract import try_documents

    items, compiled, parse, out, golden_file, made = try_setup
    assert try_documents(items, compiled, None, out, parse=parse) == 0
    text = capsys.readouterr().out
    stored = read_json(out / "results" / f"{INVOICE}.json")
    assert {"status", "schema_valid", "schema_issues", "result", "fields", "usage", "processing", "extraction_id",
            "schema_hash", "model", "extractor_version", "file", "pages", "seconds", "sha256"} <= set(stored)
    assert stored["extraction_id"] is None and stored["file"] == f"{INVOICE}.pdf" and stored["pages"] == 1
    field = stored["fields"]["invoice_number"]
    assert field["status"] == "verified" and field["evidence"][0]["quote"] and field["context_blocks"]
    assert (out / "parsed" / f"{items[0]['sha']}.json").exists()  # keyed by the file's hash
    shown = golden_file["fields"]["invoice_number"]["value"]
    row = next(line for line in text.splitlines() if line.startswith("invoice_number"))
    assert shown in row and "verified" in row and "low -" in row and "1" in row.split()
    assert text.startswith(f"== {INVOICE}.pdf: 1 pages, document, ") and "verified" in text.splitlines()[0]
    absent = golden_file["absent"][0]
    assert f"not_found {absent}: the model saw" in text and "  p1-b" in text
    assert "== summary" in text and "total: " in text and "1 documents" in text
    assert try_documents(items, compiled, None, out, parse=parse) == 0 and len(made) == 1  # the cache serves a rerun


def test_try_json_prints_each_response_unchanged(try_setup, capsys):
    from tools.eval_extract import try_documents

    items, compiled, parse, out, golden_file, _ = try_setup
    assert try_documents(items, compiled, "Be careful.", out, as_json=True, parse=parse) == 0
    printed = capsys.readouterr().out
    assert json.loads(printed[: printed.index("\n== summary")]) == read_json(out / "results" / f"{INVOICE}.json")
    assert "invoice_number" in printed and "not_found" in printed


def test_try_refuses_an_out_inside_the_repo(tmp_path, capsys):
    from tools.eval_extract import main

    schema = tmp_path / "s.json"
    schema.write_text('{"type": "object", "properties": {"a": {"type": "string"}}}')
    inside = Path(__file__).resolve().parents[1] / "try_out_must_not_exist"
    with pytest.raises(SystemExit) as stopped:
        main(["--try", str(schema), "--schema", str(schema), "--out", str(inside)])
    assert "outside the git repository" in str(stopped.value) and not inside.exists()


def test_try_a_bad_schema_exits_1_before_parsing(tmp_path, monkeypatch, capsys):
    import tools.eval_extract as module

    schema = tmp_path / "s.json"
    schema.write_text('{"type": "array", "items": {"type": "string"}}')
    doc = tmp_path / "d.pdf"
    doc.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(module, "cached_parse", lambda *a, **k: pytest.fail("parsed"))
    out = tmp_path / "out"
    assert module.main(["--try", str(doc), "--schema", str(schema), "--out", str(out)]) == 1
    text = capsys.readouterr().out
    assert "not valid" in text and "type" in text and not out.exists()


def test_try_overlay_draws_the_cited_boxes_on_the_page_image(try_setup):
    from PIL import Image

    from tools.eval_extract import try_documents

    items, compiled, parse, out, _, _ = try_setup
    assert try_documents(items, compiled, None, out, overlay=True, parse=parse) == 0
    stored = read_json(out / "results" / f"{INVOICE}.json")
    box = stored["fields"]["invoice_number"]["evidence"][0]["bbox"]
    assert box["page"] == 1
    base = Image.open(out / "parsed" / f"{items[0]['sha']}.work" / "pages" / "1.webp").convert("RGB")
    drawn = Image.open(out / "overlays" / INVOICE / "page-1.png")
    assert drawn.size == base.size
    x = int((box["left"] + box["width"] / 2) * base.width)
    y = int((box["top"] + box["height"] / 2) * base.height)
    assert drawn.getpixel((x, y)) != base.getpixel((x, y))  # tinted green (verified)
    assert not (out / "overlays" / INVOICE / "page-2.png").exists()


def test_try_stops_when_the_model_server_is_unavailable(try_setup, monkeypatch):
    from lexer_studio.gpu import models
    from tools.eval_extract import try_documents

    items, compiled, parse, out, _, _ = try_setup

    def down(*a, **k):
        raise models.ModelServerUnavailable("down")

    monkeypatch.setattr(models, "_post", down)
    with pytest.raises(models.ModelServerUnavailable):
        try_documents(items, compiled, None, out, parse=parse)


@pytest.mark.parametrize(
    ("data", "image"), [(b"%PDF-1.4\n", False), (b"\x89PNG\r\n\x1a\n", True), (b"\xff\xd8\xff\xe0", True)]
)
def test_try_tells_run_extract_whether_the_file_is_an_image(try_setup, monkeypatch, tmp_path, data, image):
    from lexer_studio.extract import run
    from tools.eval_extract import try_documents

    items, compiled, parse, out, _, _ = try_setup
    path = tmp_path / "upload.bin"
    path.write_bytes(data + b"0" * 64)
    seen, real = [], run.extract

    def spy(*args, **kw):
        seen.append(kw.get("image"))
        return real(*args, **kw)

    monkeypatch.setattr(run, "extract", spy)
    assert try_documents([{**items[0], "pdf": path}], compiled, None, out, parse=parse) == 0
    assert seen == [image]


# ---- lists (M4 phase 6b) ----

LSCHEMA = {
    "type": "object",
    "properties": {
        "line_items": {"type": "array", "items": {"type": "object", "properties": {
            "description": {"type": "string"},
            "quantity": {"type": ["integer", "null"]},
            "amount": {"type": "number"},
        }}},
        "tags": {"type": "array", "items": {"type": "string"}},
        "order": {"type": "object", "properties": {
            "lines": {"type": "array", "items": {"type": "object", "properties": {"code": {"type": "string"}}}},
        }},
    },
}
LKEYS = {"line_items": ["description", "quantity", "amount"], "tags": ["value"], "order.lines": ["code"]}
L_ITEMS = "line_items"


def lgolden(lists, retired=(), routes=None, variants=None):
    """A version-2 golden: path -> items (dicts of key -> value, or bare values for a list of single values)."""
    out = {}
    for path, items in lists.items():
        built = [
            {k: label(v, str(v), BOX, ["table-cell"]) for k, v in it.items() if v is not None} if isinstance(it, dict)
            else {"value": label(it, str(it), BOX)}
            for it in items
        ]
        out[path] = {"route": (routes or {}).get(path, "table"), "items": built}
        if variants and path in variants:
            out[path]["variant"] = variants[path]
    g = golden({}, retired=[{"path": p} for p in retired])
    return {**g, "version": 2, "schema": LSCHEMA, "layout": "classic", "lists": out}


def lresult(lists, *, route="table", status="verified", conf="high", records=None, evidence=None):
    """A result: path -> predicted items, every cell a field record (a None cell is not_found); returns
    (result, blocks). The one block holds every value, so copies read back."""
    fields, shown, recs, words = {}, {}, {}, []
    for path, items in lists.items():
        out = []
        for j, it in enumerate(items):
            cells = it if isinstance(it, dict) else {"value": it}
            row = {}
            for k in LKEYS[path]:
                v = cells.get(k)
                cell = f"{path}[{j}]" if not isinstance(it, dict) else f"{path}[{j}].{k}"
                fields[cell] = (fld(v, status=status, confidence=conf, evidence=evidence) if v is not None
                                else fld(None, status="not_found", evidence=[]))
                words.append(str(v))
                row[k] = v if status == "verified" else None
            out.append(row["value"] if "value" in row else row)
        node = shown
        *parents, leaf = path.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = out
        recs[path] = {"route": route, "tables": ["t1"], "columns": {}, "items": len(items), "truncated": False,
                      "error": None, "checks": []}
    result = res(fields, shown=shown)
    result["lists"] = records or recs
    return result, [block("b1", " ".join(words))]


def lscore(gold_lists, pred_lists, **kw):
    retired = kw.pop("retired", ())
    result, blocks = lresult(pred_lists, **kw)
    return score_document(lgolden(gold_lists, retired=retired), result, blocks)


def A(d, a, q=None):
    return {"description": d, "quantity": q, "amount": a}


def lrec_of(scored, path=L_ITEMS):
    return next(r for r in scored["lists"] if r["list"] == path)


def counts(scored):
    r = lrec_of(scored)
    extra = {c["path"] for c in scored["list_cells"] if c["item"] == "extra"}
    return r["matched"], r["golden_items"], r["predicted_items"], len({p.split(".")[0] for p in extra})


def test_exact_list_matches_every_item():
    items = [A("a", 1.0, 1), A("b", 2.0, 2), A("c", 3.0)]
    s = lscore({L_ITEMS: items}, {L_ITEMS: items})
    assert counts(s) == (3, 3, 3, 0) and s["contract_errors"] == []
    assert [c["item"] for c in s["list_cells"]].count("absent") == 1  # c's quantity is empty


def test_missing_middle_item_and_extra_item():
    gold = [A("a", 1.0, 1), A("b", 2.0, 2), A("c", 3.0, 3)]
    assert counts(lscore({L_ITEMS: gold}, {L_ITEMS: [gold[0], gold[2]]})) == (2, 3, 2, 0)
    s = lscore({L_ITEMS: gold}, {L_ITEMS: [gold[0], A("x", 9.0, 9), gold[1], gold[2]]})
    assert counts(s) == (3, 3, 4, 1)
    assert {c["path"] for c in s["list_cells"] if c["item"] == "extra"} == {
        "line_items[1].description", "line_items[1].quantity", "line_items[1].amount"}


def test_swapped_items_match_only_one():
    a, b = A("a", 1.0, 1), A("b", 2.0, 2)
    s = lscore({L_ITEMS: [a, b]}, {L_ITEMS: [b, a]})
    assert counts(s)[:3] == (1, 2, 2)
    # the earliest pair wins the tie: golden item 0 is matched to predicted item 1
    first = [c for c in s["list_cells"] if c["path"].startswith("line_items[0]") and c["item"] == "present"]
    assert [c["matched"] for c in first] == [True] * 3


def test_repeated_equal_items_pair_in_order():
    a = A("a", 1.0, 1)
    assert counts(lscore({L_ITEMS: [a, a, a]}, {L_ITEMS: [a, a]}))[:3] == (2, 3, 2)
    assert counts(lscore({L_ITEMS: [a, a]}, {L_ITEMS: [a, a, a]})) == (2, 2, 3, 1)


def test_threshold_is_half_of_the_cells():
    gold = {"description": "a", "quantity": 1, "amount": 1.0}
    one_of_three = {"description": "a", "quantity": 9, "amount": 9.0}
    two_of_three = {"description": "a", "quantity": 1, "amount": 9.0}
    assert counts(lscore({L_ITEMS: [gold]}, {L_ITEMS: [one_of_three]}))[0] == 0
    assert counts(lscore({L_ITEMS: [gold]}, {L_ITEMS: [two_of_three]}))[0] == 1
    half = {"description": "a", "amount": 1.0}  # two cells
    assert counts(lscore({L_ITEMS: [half]}, {L_ITEMS: [A("a", 9.0)]}))[0] == 1  # sim 0.5 matches
    assert counts(lscore({L_ITEMS: [half]}, {L_ITEMS: [A("z", 9.0)]}))[0] == 0


def test_retired_cells_are_skipped_in_sim_and_in_records():
    gold = A("a", 1.0, 1)
    pred = A("a", 9.0, 9)
    assert counts(lscore({L_ITEMS: [gold]}, {L_ITEMS: [pred]}))[0] == 0
    s = lscore({L_ITEMS: [gold]}, {L_ITEMS: [pred]}, retired=["line_items[0].quantity", "line_items[0].amount"])
    assert counts(s)[0] == 1
    assert [c["path"] for c in s["list_cells"]] == ["line_items[0].description"]


def test_empty_golden_list_makes_every_prediction_extra():
    s = lscore({L_ITEMS: []}, {L_ITEMS: [A("a", 1.0, 1), A("b", 2.0)]})
    assert counts(s) == (0, 0, 2, 2)
    assert sum(c["item"] == "extra" for c in s["list_cells"]) == 5  # the null quantity is no cell
    summary = summarize_lists([s])["all"]
    assert summary["recall"] is None and summary["precision"] == 0.0


def test_placeholder_item_absorbs_a_prediction_in_its_slot():
    gold = [A("a", 1.0, 1), A("b", 2.0, 2), A("c", 3.0, 3)]
    gone = [f"line_items[0].{k}" for k in ("description", "quantity", "amount")]
    for pred in ([A("a", 1.0, 1), gold[1], gold[2]], [gold[1], gold[2]]):
        s = lscore({L_ITEMS: gold}, {L_ITEMS: pred}, retired=gone)
        r = lrec_of(s)
        assert (r["golden_items"], r["retired_items"], r["matched"], r["predicted_items"]) == (2, 1, 2, len(pred))
        assert not [c for c in s["list_cells"] if c["item"] == "extra" or c["path"].startswith("line_items[0]")]
        g = summarize_lists([s])["all"]
        assert g["recall"] == 1.0 and g["items_matched"] == 2 and g["items_golden"] == 2
        assert g["precision"] == 1.0


def test_placeholder_item_whose_retired_cells_are_left_out_of_it():
    gold = lgolden({L_ITEMS: [A("a", 1.0, 1), A("b", 2.0, 2)]},
                   retired=[f"line_items[0].{k}" for k in ("description", "quantity", "amount")])
    gold["lists"][L_ITEMS]["items"][0] = {}  # a labeller may drop the cells it retires
    result, blocks = lresult({L_ITEMS: [A("a", 1.0, 1), A("b", 2.0, 2)]})
    s = score_document(gold, result, blocks)
    r = lrec_of(s)
    assert (r["golden_items"], r["retired_items"], r["matched"]) == (1, 1, 1)
    assert not [c for c in s["list_cells"] if c["item"] == "extra"]


def test_list_left_out_with_its_parent_is_no_contract_error():
    gold = lgolden({L_ITEMS: [A("a", 1.0, 1)]})
    result, blocks = lresult({L_ITEMS: [A("a", 1.0, 1)]}, status="not_found")
    result["result"].pop(L_ITEMS)  # nothing verified: a parent object with no verified value is left out
    assert score_document(gold, result, blocks)["contract_errors"] == []


def test_retired_list_is_recorded_and_not_scored():
    s = lscore({L_ITEMS: [A("a", 1.0, 1)]}, {L_ITEMS: [A("a", 1.0, 1)]}, retired=["line_items"])
    assert lrec_of(s)["retired"] is True and s["list_cells"] == []
    assert summarize_lists([s]) is None


def test_cell_records_wrong_high_cells_and_absent_cells():
    gold = {L_ITEMS: [A("a", 1.0, 1), A("b", 2.0)]}  # item 1's quantity is empty
    pred = {L_ITEMS: [A("a", 1.0, 1), A("b", 2.0, 5), A("x", 7.0, 7)]}  # a value for the empty cell; an extra item
    s = lscore(gold, pred)
    cells = {c["path"]: c for c in s["list_cells"]}
    present = cells["line_items[0].amount"]
    assert present["item"] == "present" and present["right"] and present["covered"] and present["matched"]
    assert present["key"] == "line_items.amount" and present["list"] == L_ITEMS and present["tags"] == ["table-cell"]
    assert present["status"] == "verified" and present["confidence"] == "high" and present["type"] == "number"
    absent = cells["line_items[1].quantity"]
    assert absent["item"] == "absent" and absent["given_value"] and absent["given_verified"]
    assert absent["tags"] == ["absent"]
    assert sum(c["item"] == "extra" for c in cells.values()) == 3
    g = summarize_lists([s])["all"]
    assert (g["cells"], g["right"], g["covered"]) == (5, 5, 5)
    assert (g["high"], g["high_wrong"]) == (5 + 1 + 3, 1 + 3)  # present, the absent cell given, the extra item's
    assert g["absent_n"] == 1 and g["given_value"] == 1 and g["given_verified"] == 1
    assert g["recall"] == 1.0 and g["precision"] == pytest.approx(2 / 3)
    assert g["high_wrong_ci"] is not None and g["accuracy"] == 1.0


def test_unmatched_golden_cells_count_wrong_and_are_not_high():
    s = lscore({L_ITEMS: [A("a", 1.0, 1)]}, {L_ITEMS: []})
    g = summarize_lists([s])["all"]
    assert (g["cells"], g["right"], g["high"]) == (3, 0, 0) and g["accuracy"] == 0.0 and g["precision"] is None
    assert sum(g["stages"].values()) == 3


def test_single_value_list_and_dotted_array_path():
    lines = [{"code": "k1"}]
    s = lscore({"tags": ["x", "y"], "order.lines": lines}, {"tags": ["x", "z", "y"], "order.lines": lines})
    assert s["contract_errors"] == []
    tags = [c for c in s["list_cells"] if c["list"] == "tags"]
    assert [(c["path"], c["item"]) for c in tags] == [("tags[0]", "present"), ("tags[1]", "present"),
                                                      ("tags[1]", "extra")]
    assert {c["key"] for c in tags} == {"tags.value"}
    assert lrec_of(s, "tags")["matched"] == 2 and lrec_of(s, "tags")["predicted_items"] == 3
    extra = [c for c in s["list_cells"] if c["item"] == "extra"]
    assert [c["path"] for c in extra] == ["tags[1]"]
    assert lrec_of(s, "order.lines")["matched"] == 1
    keys = summarize_lists([s])
    assert "key:order.lines.code" in keys and "key:tags.value" in keys and "list:order.lines" in keys


def test_list_record_fields():
    pred, _ = lresult({L_ITEMS: [A("a", 1.0, 1)]})
    pred["lists"][L_ITEMS] |= {"truncated": True, "error": {"code": "invalid_reply", "message": "m"},
                               "checks": [{"status": "passed"}, {"status": "failed"}], "route": "text"}
    gold = lgolden({L_ITEMS: [A("a", 1.0, 1)]}, variants={L_ITEMS: {"ruled": True, "header_repeated": True,
                                                                     "info_box": "top", "pages": 3,
                                                                     "totals_alone": False}})
    s = score_document(gold, pred, [block("b1", "a 1 1.0")])
    r = lrec_of(s)
    assert r == {
        "list": L_ITEMS, "layout": "classic", "golden_items": 1, "retired_items": 0, "absorbed": 0,
        "predicted_items": 1,
        "matched": 1, "route_expected": "table", "route": "text", "truncated": True, "error": "invalid_reply",
        "tables": 1, "checks": ["passed", "failed"], "variant": gold["lists"][L_ITEMS]["variant"], "retired": False,
    }
    g = summarize_lists([s])
    assert g["all"]["route_right"] == 0 and g["all"]["truncated"] == 1 and g["all"]["errors"] == 1
    assert g["all"]["error_codes"] == {"invalid_reply": 1}
    assert (g["all"]["checks"]["passed"], g["all"]["checks"]["failed"]) == (1, 1)
    assert "variant:ruled, header repeated, box top" in g and "route:table" in g and "layout:classic" in g
    assert "tier:A" in g and "kind:invoice" in g and "tag:table-cell" in g
    assert variant_label({"ruled": False, "header_repeated": False, "info_box": None, "totals_alone": True}) == (
        "unruled, header once, box none, totals alone")


def test_list_contract_errors_name_paths_and_checks_only():
    gold = lgolden({L_ITEMS: [A("a", 1.0, 1), A("b", 2.0, 2)]})
    good, blocks = lresult({L_ITEMS: [A("a", 1.0, 1), A("b", 2.0, 2)]})
    assert score_document(gold, good, blocks)["contract_errors"] == []

    def broken(edit):
        result, _ = lresult({L_ITEMS: [A("a", 1.0, 1), A("b", 2.0, 2)]})
        edit(result)
        return score_document(gold, result, blocks)["contract_errors"]

    assert broken(lambda r: r["fields"].pop("line_items[1].amount")) == ["line_items[1].amount: field missing"]
    length = "line_items: result length differs from the list record"
    assert length in broken(lambda r: r["result"][L_ITEMS].pop())
    assert length in broken(lambda r: r["result"].pop(L_ITEMS))
    assert broken(lambda r: r["result"][L_ITEMS][0].update(amount=5.0)) == [
        "line_items[0].amount: result differs from verified field"]
    assert broken(lambda r: r["fields"]["line_items[0].amount"].update(status="low")) == [
        "line_items[0].amount: result holds an unverified value"]
    assert broken(lambda r: r["fields"]["line_items[0].amount"].update(evidence=[])) == [
        "line_items[0].amount: verified without evidence"]
    assert broken(lambda r: r["fields"]["line_items[0].amount"].update(evidence=[ev("nope")])) == [
        "line_items[0].amount: evidence cites an unknown block"]


def test_summary_has_no_lists_key_without_lists():
    scored = [score_document(golden(), res({"inv": fld("INV-1")}), BLOCKS)]
    assert scored[0]["lists"] == [] and scored[0]["list_cells"] == []
    assert "lists" not in build_summary(scored, [], [], None)
    assert "items G/P/M" not in "\n".join(format_report(build_summary(scored, [], [], None)))


def test_report_and_headline_print_lists_only_when_present():
    s = lscore({L_ITEMS: [A("a", 1.0, 1)]}, {L_ITEMS: [A("a", 1.0, 1)]})
    summary = build_summary([s], [], [], None)
    assert "lists" in summary
    text = "\n".join(format_report(summary))
    assert "items G/P/M" in text and "key:line_items.amount" in text and "high cells wrong" in text
    assert "route right 1/1" in text and "checks " in text
    assert "item recall 1.000" in headline("x", summary)
    plain = {k: v for k, v in summary.items() if k != "lists"}
    assert "item recall" not in headline("x", plain)


def listed(stem):
    return json.loads((LISTS_DIR / f"{stem}.json").read_text())


def real_list_result(g):
    """A perfect result for a real version-2 golden: scalars as perfect_result gives them, every list cell a verified,
    high field holding the label, a block with its printed text, and the list records."""
    result, blocks = perfect_result(g)
    n = 0
    for path, spec in g["lists"].items():
        keys = list(_item_keys_of(g, path))
        shown = []
        for j, item in enumerate(spec["items"]):
            row = {}
            for k in keys:
                cell = f"{path}[{j}].{k}"
                if k in item:
                    n += 1
                    label_ = item[k]
                    left, top, right, bottom = label_["bbox"]
                    result["fields"][cell] = fld(label_["value"], evidence=[
                        ev(f"c{n}", box=bbox(left, top, right - left, bottom - top, label_["page"]))])
                    blocks.append(block(f"c{n}", label_["printed"]))
                    row[k] = label_["value"]
                else:
                    result["fields"][cell] = fld(None, status="not_found", evidence=[])
                    row[k] = None
            shown.append(row)
        result["result"][path] = shown
        result["lists"] = result.get("lists", {}) | {path: {
            "route": spec["route"], "tables": ["t1"] if spec["route"] == "table" else [], "columns": {},
            "items": len(shown), "truncated": False, "error": None, "checks": []}}
    return result, blocks


def _item_keys_of(g, path):
    return g["schema"]["properties"][path]["items"]["properties"]


@pytest.mark.parametrize("stem", ["invoice_long_s3", "invoice_compact_s1"])
def test_real_tier_a_lists_perfect_result(stem):
    g = listed(stem)
    result, blocks = real_list_result(g)
    s = score_document(g, result, blocks)
    assert s["contract_errors"] == []
    a = summarize_lists([s])["all"]
    assert a["recall"] == 1.0 and a["precision"] == 1.0 and a["accuracy"] == 1.0 and a["coverage"] == 1.0
    assert a["high_wrong"] == 0 and a["high"] > 0 and a["copy_errors"] == 0 and a["given_value"] == 0
    assert a["evidence_accuracy"] == 1.0 and a["route_right"] == a["lists"] == 1
    assert summarize([s])["contract_errors"]["n"] == 0
    assert g["lists"]["line_items"]["route"] == ("text" if stem.endswith("compact_s1") else "table")


def test_rescore_of_a_run_against_a_version_2_golden_folder(tmp_path, capsys):
    g = listed("invoice_compact_s1")
    result, blocks = real_list_result(g)
    result |= {"schema_valid": True, "schema_issues": [], "usage": {"calls": 2, "prompt_tokens": 1,
                                                                     "completion_tokens": 1, "seconds": 1.0},
               "processing": {"strategy": "document"}, "status": "succeeded"}
    run_dir, root, golden_dir = tmp_path / "run", tmp_path / "root", tmp_path / "golden-lists"
    for d in (run_dir / "results", root / "parsed", golden_dir):
        d.mkdir(parents=True)
    write_json(golden_dir / "invoice_compact_s1.json", g)
    write_json(root / "parsed" / "invoice_compact_s1.json", {"result": {"chunks": [{"blocks": blocks}]}})
    write_json(run_dir / "results" / "invoice_compact_s1.json", {
        "doc": "invoice_compact_s1", "repeat": 1, "pages": 1, "doc_chars": 10, "auto_strategy": "document",
        "skipped": None, "index_seconds": None, "seconds": 1.0, "extraction": result})
    write_json(run_dir / "config.json", {"tier": "A", "root": str(root), "golden_dir": str(golden_dir),
                                         "constants": {"MAX_MODEL_LEN": 8192}})
    summary = summarize_run(run_dir)
    assert summary["lists"]["all"]["recall"] == 1.0 and summary["lists"]["all"]["accuracy"] == 1.0
    write_json(run_dir / "summary.json", summary)
    assert rescore([run_dir], None) == 0
    out = capsys.readouterr().out
    assert "items G/P/M" in out and "stored summary.json is identical" in out


def test_lists_flag_selects_the_version_2_folder(tmp_path):
    assert make_parser().parse_args(["--tier", "A", "--lists"]).lists is True
    assert make_parser().parse_args(["--tier", "A"]).lists is False
    from tools.eval_extract import golden_folder

    assert golden_folder("A", True) == LISTS_DIR and golden_folder("A") == GOLDEN_DIR
    assert golden_folder("B", True, tmp_path) == tmp_path / "labels-lists"
    docs = select_documents("A", docs=["invoice_long_s3"], lists=True)
    assert "lists" in docs[0]["golden"]
    with pytest.raises(ValueError, match="does not exist"):
        select_documents("B", "dev", lists=True, data_dir=tmp_path)
    assert saved_args(make_parser().parse_args(["--tier", "A", "--lists"]))["lists"] is True


def test_recorder_kinds_for_list_and_group_prompts():
    from lexer_studio.extract import lists

    reply = {"choices": [{"finish_reason": "stop"}], "usage": {}}
    post, _ = fake_post(reply)
    rec_ = CallRecorder()
    wrapped = rec_.wrap(post)
    prompts = (lists.INSTRUCTION + "\n\nTables:\n```\n[t1] Table\n```",
               lists.TEXT_INSTRUCTION + "\n\nDocument:\n```\n[a] t\n```", None)
    for prompt in prompts:
        wrapped("http://x", "/v1/chat/completions", chat_body(prompt) if prompt else chat_body(), 5)
    assert [c["kind"] for c in rec_.calls] == ["list_map", "list_text", "group"]


def test_token_and_time_stats_keep_group_meaning_and_show_list_calls():
    calls = [call(), call(kind="list_map", fields=0), call(kind="list_text", fields=0)]
    t = token_stats(calls, 8192)
    assert t["group_calls"] == 1 and t["with_usage"] == 1 and list(t["completion_by_fields"]) == ["4"]
    assert t["max_prompt_tokens"] is not None
    kinds = time_stats([result_of("a", 1, 2.0)], calls)["call_seconds"]
    assert set(kinds) == {"group", "list_map", "list_text"} and kinds["list_map"]["n"] == 1


# ---- lists inside list items (M4 phase 10) ----

NSCHEMA = {
    "type": "object",
    "properties": {"panels": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"},
        "results": {"type": "array", "items": {"type": "object", "properties": {
            "test": {"type": "string"}, "value": {"type": "number"}, "flag": {"type": ["string", "null"]},
        }}},
        "tags": {"type": "array", "items": {"type": "string"}},
    }}}},
}
RESULTS, TAGS_, OUTER = "panels[].results", "panels[].tags", "panels"


def P(name, results=(), tags=()):
    return {"name": name, "results": list(results), "tags": list(tags)}


def T(test, value, flag=None):
    return {"test": test, "value": value, "flag": flag}


def ngolden(panels, retired=()):
    """A golden whose `panels` hold `results` and `tags`, nested in each item, with the inner routes."""
    def cell(v, tags=("table-cell",)):
        return label(v, str(v), BOX, tags)

    items = [{
        "name": cell(p["name"], ("table-cell", "group-row")),
        "results": [{k: cell(v) for k, v in r.items() if v is not None} for r in p["results"]],
        "tags": [{"value": cell(t, ("table-cell", "split-cell"))} for t in p["tags"]],
    } for p in panels]
    spec = {"route": "table", "items": items, "variant": {"label": "ruled, 1 page"},
            "inner": {"results": {"route": "table"}, "tags": {"route": "table"}}}
    g = golden({}, retired=[{"path": p} for p in retired])
    return {**g, "version": 2, "schema": NSCHEMA, "layout": "standard", "lists": {OUTER: spec}}


def nresult(panels, *, status="verified", conf="high", routes=None):
    """A result for `panels`: every cell a field record (a None cell is not_found), the values in one block."""
    fields, shown, words = {}, [], []

    def record(path, v):
        words.append(str(v))
        fields[path] = (fld(v, status=status, confidence=conf) if v is not None
                        else fld(None, status="not_found", evidence=[]))
        return v if status == "verified" else None

    for j, p in enumerate(panels):
        row = {"name": record(f"panels[{j}].name", p["name"]), "results": [], "tags": []}
        for n, r in enumerate(p["results"]):
            row["results"].append({k: record(f"panels[{j}].results[{n}].{k}", r.get(k)) for k in ("test", "value", "flag")})
        row["tags"] = [record(f"panels[{j}].tags[{n}]", t) for n, t in enumerate(p["tags"])]
        shown.append(row)
    total = {RESULTS: sum(len(p["results"]) for p in panels), TAGS_: sum(len(p["tags"]) for p in panels)}
    result = res(fields, shown={"panels": shown})
    result["lists"] = {path: {"route": (routes or {}).get(path, "table"), "tables": ["t1"], "columns": {}, "items": n,
                              "truncated": False, "error": None, "checks": []}
                       for path, n in {OUTER: len(panels), **total}.items()}
    return result, [block("b1", " ".join(words))]


def nscore(gold, pred, **kw):
    retired = kw.pop("retired", ())
    result, blocks = nresult(pred, **kw)
    return score_document(ngolden(gold, retired=retired), result, blocks)


LIPID = P("Lipid", [T("ldl", 3.4, "H"), T("hdl", 1.2), T("trig", 1.9)], ["a", "b"])
LIVER = P("Liver", [T("alt", 30.0), T("ast", 28.0)], ["c"])
RENAL = P("Renal", [T("urea", 5.1)])


def counts_of(scored, path):
    r = lrec_of(scored, path)
    return r["golden_items"], r["predicted_items"], r["matched"]


def extras(scored):
    return sorted(c["path"] for c in scored["list_cells"] if c["item"] == "extra")


def test_nested_exact_match_scores_each_template_path():
    s = nscore([LIPID, LIVER, RENAL], [LIPID, LIVER, RENAL])
    assert s["contract_errors"] == []
    assert [r["list"] for r in s["lists"]] == [OUTER, RESULTS, TAGS_]
    assert counts_of(s, OUTER) == (3, 3, 3) and counts_of(s, RESULTS) == (6, 6, 6) and counts_of(s, TAGS_) == (3, 3, 3)
    assert all(r["route_expected"] == r["route"] == "table" for r in s["lists"])
    assert {r["variant"]["label"] for r in s["lists"]} == {"ruled, 1 page"}
    g = summarize_lists([s])
    assert g["all"]["recall"] == g["all"]["precision"] == g["all"]["accuracy"] == 1.0 and g["all"]["high_wrong"] == 0
    assert (g[f"list:{OUTER}"]["cells"], g[f"list:{RESULTS}"]["cells"], g[f"list:{TAGS_}"]["cells"]) == (3, 13, 3)
    assert g["all"]["absent_n"] == 5 and g["all"]["given_value"] == 0  # the flag of 5 of 6 results is empty
    assert f"key:{RESULTS}.value" in g and f"key:{OUTER}.name" in g and f"key:{TAGS_}.value" in g
    assert g["tag:group-row"]["cells"] == 3 and g["tag:split-cell"]["cells"] == 3
    assert "variant:ruled, 1 page" in g and g[f"list:{RESULTS}"]["route_right"] == 1
    assert "panels.results.value" not in "".join(g)


def test_cells_of_inner_items_are_named_by_concrete_golden_paths():
    s = nscore([LIPID, LIVER], [LIPID, LIVER])
    paths = {c["path"] for c in s["list_cells"]}
    assert {"panels[0].name", "panels[1].results[1].test", "panels[0].results[2].value", "panels[0].tags[1]",
            "panels[1].tags[0]"} <= paths
    assert not any(c["path"].endswith("results[1].flag") and c["item"] == "present" for c in s["list_cells"]
                   if c["path"].startswith("panels[1]"))


def test_a_missed_parent_counts_its_inner_items_missed():
    s = nscore([LIPID, LIVER, RENAL], [LIPID, RENAL])
    assert counts_of(s, OUTER) == (3, 2, 2)
    assert counts_of(s, RESULTS) == (6, 4, 4) and counts_of(s, TAGS_) == (3, 2, 2)
    missed = [c for c in s["list_cells"] if c["path"].startswith("panels[1].") and c["item"] == "present"]
    assert len(missed) == 1 + 2 * 2 + 1 and not any(c["matched"] or c["right"] for c in missed)
    assert {c["status"] for c in missed} == {"missing"}
    g = summarize_lists([s])
    assert g[f"list:{RESULTS}"]["recall"] == pytest.approx(4 / 6) and g[f"list:{RESULTS}"]["precision"] == 1.0
    assert g["all"]["high_wrong"] == 0 and s["contract_errors"] == []


def test_an_extra_parent_counts_its_inner_items_extra():
    s = nscore([LIPID, RENAL], [LIPID, LIVER, RENAL])
    assert counts_of(s, OUTER) == (2, 3, 2) and counts_of(s, RESULTS) == (4, 6, 4)
    assert counts_of(s, TAGS_) == (2, 3, 2)
    assert extras(s) == ["panels[1].name", "panels[1].results[0].test", "panels[1].results[0].value",
                         "panels[1].results[1].test", "panels[1].results[1].value", "panels[1].tags[0]"]
    g = summarize_lists([s])["all"]
    assert g["high_wrong"] == 6 and g["high"] > 6  # every value of the extra parent, `high` and wrong
    assert summarize_lists([s])[f"list:{RESULTS}"]["precision"] == pytest.approx(4 / 6)


def test_an_extra_inner_item_inside_a_matched_parent():
    extra = P("Lipid", [*LIPID["results"][:2], T("vldl", 0.5), LIPID["results"][2]], LIPID["tags"])
    s = nscore([LIPID], [extra])
    assert counts_of(s, OUTER) == (1, 1, 1) and counts_of(s, RESULTS) == (3, 4, 3)
    assert extras(s) == ["panels[0].results[2].test", "panels[0].results[2].value"]
    g = summarize_lists([s])
    assert g[f"list:{RESULTS}"]["high_wrong"] == 2 and g[f"list:{OUTER}"]["high_wrong"] == 0
    assert g[f"list:{RESULTS}"]["recall"] == 1.0


def test_inner_items_are_matched_inside_their_parent_only():
    # both parents hold a "hdl" result; a missing inner item in the first must not borrow the second's
    a, b = P("A", [T("hdl", 1.0), T("ldl", 2.0)]), P("B", [T("hdl", 1.0)])
    s = nscore([a, b], [P("A", [T("ldl", 2.0)]), b])
    assert counts_of(s, RESULTS) == (3, 2, 2)
    present = {c["path"]: c for c in s["list_cells"] if c["item"] == "present" and c["key"].endswith("results.value")}
    assert [(p, c["matched"]) for p, c in sorted(present.items())] == [
        ("panels[0].results[0].value", False), ("panels[0].results[1].value", True),
        ("panels[1].results[0].value", True)]


def test_an_empty_inner_list_scores_nothing_and_a_prediction_into_it_is_extra():
    gold = [P("Quiet", [], []), LIVER]
    s = nscore(gold, [P("Quiet", [], []), LIVER])
    assert counts_of(s, RESULTS) == (2, 2, 2) and counts_of(s, TAGS_) == (1, 1, 1)
    assert summarize_lists([s])["all"]["accuracy"] == 1.0
    s = nscore(gold, [P("Quiet", [T("x", 1.0)], ["t"]), LIVER])
    assert counts_of(s, RESULTS) == (2, 3, 2) and counts_of(s, TAGS_) == (1, 2, 1)
    assert extras(s) == ["panels[0].results[0].test", "panels[0].results[0].value", "panels[0].tags[0]"]
    s = nscore(gold, [P("Quiet", [], []), P("Liver", [], [])])  # a parent read with no inner items
    assert counts_of(s, RESULTS) == (2, 0, 0) and lrec_of(s, RESULTS)["matched"] == 0


def test_high_wrong_counts_inner_cells_like_outer_ones():
    wrong_value = P("Lipid", [T("ldl", 9.9, "H"), LIPID["results"][1], LIPID["results"][2]], LIPID["tags"])
    gave_flag = P("Liver", [T("alt", 30.0, "H"), LIVER["results"][1]], LIVER["tags"])  # flag was empty: a value
    s = nscore([LIPID, LIVER], [wrong_value, gave_flag])
    g = summarize_lists([s])
    assert g[f"list:{RESULTS}"]["high_wrong"] == 2  # the wrong value, the flag given to an empty cell
    assert g[f"key:{RESULTS}.value"]["high_wrong"] == 1 and g[f"key:{RESULTS}.flag"]["high_wrong"] == 1
    assert g[f"list:{OUTER}"]["high_wrong"] == 0 and g["all"]["high_wrong"] == 2
    assert g[f"key:{RESULTS}.flag"]["given_value"] == 1 and g["all"]["given_value"] == 1
    # the same cells at confidence low are not counted at `high`
    s = nscore([LIPID, LIVER], [wrong_value, gave_flag], conf="low")
    assert summarize_lists([s])["all"]["high_wrong"] == 0


def test_an_inner_route_is_scored_apart_from_the_outer_one():
    result, blocks = nresult([LIPID], routes={OUTER: "text"})
    s = score_document(ngolden([LIPID]), result, blocks)
    g = summarize_lists([s])
    assert g[f"list:{OUTER}"]["route_right"] == 0 and g[f"list:{RESULTS}"]["route_right"] == 1
    assert g["all"]["route_right"] == 2 and g["all"]["lists"] == 3


def test_nested_retired_cells_and_lists_are_left_out():
    s = nscore([LIPID], [LIPID], retired=["panels[0].results[0].value", "panels[0].tags[1]"])
    paths = {c["path"] for c in s["list_cells"]}
    assert "panels[0].results[0].value" not in paths and "panels[0].tags[1]" not in paths
    assert "panels[0].results[0].test" in paths
    s = nscore([LIPID], [LIPID], retired=[RESULTS])
    assert lrec_of(s, RESULTS)["retired"] and not any(c["list"] == RESULTS for c in s["list_cells"])
    assert counts_of(s, OUTER) == (1, 1, 1) and set(summarize_lists([s])) >= {f"list:{OUTER}", f"list:{TAGS_}"}
    assert f"list:{RESULTS}" not in summarize_lists([s])
    s = nscore([LIPID], [LIPID], retired=[OUTER])  # a retired outer list takes its inner lists with it
    assert [r["list"] for r in s["lists"]] == [OUTER] and summarize_lists([s]) is None


def test_nested_contract_errors_name_inner_paths():
    gold = ngolden([LIPID])
    result, blocks = nresult([LIPID])
    result["fields"].pop("panels[0].results[1].value")
    result["result"]["panels"][0]["tags"].pop()
    errors = score_document(gold, result, blocks)["contract_errors"]
    assert "panels[0].results[1].value: field missing" in errors
    assert "panels[].tags: result length differs from the list record" in errors


def real_nested_result(g):
    """A perfect result for a real nested golden: every cell, at any depth, a verified high field holding its label."""
    result, blocks = perfect_result(g)

    def build(items, prefix, schema, template, counts):
        kinds, _, scalar = _item_keys(schema)
        inner = _array_schemas(schema)
        counts[template] = counts.get(template, 0) + len(items)
        shown = []
        for j, item in enumerate(items):
            row = {}
            for k in kinds:
                cell = _cell_path(prefix, j, k, scalar)
                if k in item:
                    n, label_ = len(blocks), item[k]
                    left, top, right, bottom = label_["bbox"]
                    result["fields"][cell] = fld(label_["value"], evidence=[
                        ev(f"c{n}", box=bbox(left, top, right - left, bottom - top, label_["page"]))])
                    blocks.append(block(f"c{n}", label_["printed"]))
                    row[k] = label_["value"]
                else:
                    result["fields"][cell] = fld(None, status="not_found", evidence=[])
                    row[k] = None
            for k, sub in inner.items():
                row[k] = build(item.get(k, []), f"{prefix}[{j}].{k}", sub, f"{template}[].{k}", counts)
            shown.append(row["value"] if scalar else row)
        return shown

    for path, spec in g["lists"].items():
        counts = {}
        result["result"][path] = build(spec["items"], path, _array_schemas(g["schema"])[path], path, counts)
        for template, n in counts.items():
            key = template.rsplit("].", 1)[-1] if template != path else None
            route = spec["route"] if key is None else spec["inner"][key]["route"]
            result["lists"] = result.get("lists", {}) | {template: {
                "route": route, "tables": [], "columns": {}, "items": n, "truncated": False, "error": None,
                "checks": []}}
    return result, blocks


@pytest.mark.parametrize("stem", ["lab_report_s3", "lab_report_s4", "bank_statement_s3", "bank_statement_s2",
                                  "provider_directory_s1", "provider_directory_s5"])
def test_real_nested_golden_with_a_perfect_result(stem):
    g = listed(stem)
    result, blocks = real_nested_result(g)
    s = score_document(g, result, blocks)
    assert s["contract_errors"] == []
    summary = summarize_lists([s])
    a = summary["all"]
    assert a["recall"] == 1.0 and a["precision"] == 1.0 and a["accuracy"] == 1.0 and a["coverage"] == 1.0
    assert a["high_wrong"] == 0 and a["high"] == a["cells"] > 0 and a["copy_errors"] == 0 and a["given_value"] == 0
    assert a["evidence_accuracy"] == 1.0 and a["route_right"] == a["lists"] == 2
    outer = next(iter(g["lists"]))
    assert summary[f"list:{outer}"]["items_golden"] == len(g["lists"][outer]["items"])
    inner = sum(len(v) for i in g["lists"][outer]["items"] for v in i.values() if isinstance(v, list))
    assert a["items_golden"] == len(g["lists"][outer]["items"]) + inner
    assert any(k.startswith(f"list:{outer}[].") for k in summary)


def test_nested_lists_get_their_own_report_rows_and_a_labelled_variant():
    from tools.eval_extract import format_lists

    assert variant_label({"label": "comma, ruled, 2 pages", "pages": 2}) == "comma, ruled, 2 pages"
    text = "\n".join(format_lists(summarize_lists([nscore([LIPID], [LIPID])])))
    for name in (f"list:{OUTER}", f"list:{RESULTS}", f"key:{RESULTS}.test", "tag:group-row", "tag:split-cell"):
        assert name in text
