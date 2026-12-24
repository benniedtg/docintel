"""Verification of one field's reply (M3 plan, Phase 5a): value readers per type, the quote check, row cells,
status, confidence and `weakest`. Hand-built contexts; no database, no model."""

import copy

import pytest

from lexer_studio.extract import verify
from lexer_studio.extract.context import GroupContext, Line
from lexer_studio.extract.schema import LeafNode
from lexer_studio.extract.verify import check_value, error_field, verify_field
from lexer_studio.schema import BBox, Block, GranularConfidence, TableCell, VLMReading


@pytest.fixture(autouse=True)
def no_thresholds(monkeypatch):
    """The rules on their own: a test that needs Phase 6's per-type thresholds sets them."""
    monkeypatch.setattr(verify, "TYPE_THRESHOLDS", {})


def leaf(type="string", *, format=None, enum=None, path="a") -> LeafNode:
    return LeafNode(segments=(path,), path=path, pointer=f"/{path}", type=type, format=format, enum=enum,
                    required=True, nullable=True, title=None, description=None, examples=None)


NUMBER, INTEGER, STRING, BOOLEAN = leaf("number"), leaf("integer"), leaf("string"), leaf("boolean")
DATE = leaf("string", format="date")
ENUM = leaf("string", enum=("paid", "unpaid"))


def box(page=1, left=0.1) -> BBox:
    return BBox(left=left, top=0.1, width=0.2, height=0.02, page=page, original_page=page)


def block(id, type="Text", content="", *, confidence="high", parse=0.9, cells=None, vlm=None, left=0.1) -> Block:
    return Block(
        id=id, type=type, content=content, bbox=box(left=left), confidence=confidence, cells=cells, vlm=vlm,
        granular_confidence=GranularConfidence(parse_confidence=parse),
    )


def cell(row, col, text, *, row_span=1, col_span=1, bbox=True) -> TableCell:
    return TableCell(row=row, col=col, row_span=row_span, col_span=col_span, text=text, is_column_header=False,
                     is_row_header=False, bbox=box(left=0.1 * (col + 1)) if bbox else None)


def line(block, content, label=None, row=None) -> Line:
    id = block.id if row is None else f"{block.id}.r{row}"
    text = f"[{id}] {label or block.type}: {content}"
    return Line(id, block.id, row, 1, text, len(text))


def ctx(*lines: Line) -> GroupContext:
    return GroupContext("document", tuple(lines), tuple(x.id for x in lines),
                        tuple(dict.fromkeys(x.block_id for x in lines)), sum(x.tokens for x in lines))


def setup(*pairs):
    """pairs of (block, content) or (block, content, row): the context and the blocks dict."""
    blocks = {p[0].id: p[0] for p in pairs}
    lines = [line(p[0], p[1], row=p[2] if len(p) > 2 else None) for p in pairs]
    return ctx(*lines), blocks


def reply(value, *evidence):
    return {"evidence": [{"block": b, "quote": q} for b, q in evidence], "value": value}


# --- check_value: numbers -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value,text", [
    (1234.5, "Total 1,234.50"),
    (-1234, "Loss (1,234)"),
    (1234, "$1,234"),
    (1234, "A$1,234"),
    (1234, "€1,234"),
    (1234, "£1,234"),
    (1234, "AUD 1 234"),
    (1234, "1 234"),
    (1234, "1 234"),
    (-5, "−5"),
    (-5, "-5"),
    (-5, "-$5"),
    (-1234, "($1,234)"),
    (12.5, "rate 12.5%"),
    (0.125, "rate 12.5%"),
    (7, "7"),
    (3.0, "3"),
])
def test_number_match(value, text):
    assert check_value(NUMBER, value, text) == ("match", False)


@pytest.mark.parametrize("value,text", [
    (1235, "Total 1,234"),
    (1234, "no figures here"),
    (5, "−5"),
    (True, "1"),
    ("1234", "1234"),
])
def test_number_mismatch(value, text):
    assert check_value(NUMBER, value, text)[0] == "mismatch"


def test_hyphen_after_a_word_is_not_a_minus():
    assert check_value(NUMBER, 5, "INV-5")[0] == "match"
    assert check_value(NUMBER, -5, "INV-5")[0] == "mismatch"


def test_space_grouping_is_ambiguous_but_other_separators_are_not():
    for n in (12345, 12, 345):
        assert check_value(NUMBER, n, "Items 12 345")[0] == "match"
    assert check_value(NUMBER, 1234, "1,234")[0] == "match"
    for n in (1, 234):
        assert check_value(NUMBER, n, "1,234")[0] == "mismatch"
        assert check_value(NUMBER, n, "1\u00a0234")[0] == "mismatch"


def test_integer():
    assert check_value(INTEGER, 42, "Qty: 42 units") == ("match", False)
    assert check_value(INTEGER, 43, "Qty: 42 units")[0] == "mismatch"
    assert check_value(INTEGER, 4.5, "4.5")[0] == "mismatch"  # not an integer value
    assert check_value(INTEGER, True, "1")[0] == "mismatch"


# --- check_value: dates ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "2026-03-04",
    "4 March 2026",
    "04 march 2026",
    "March 4, 2026",
    "4th Mar 2026",
    "04-Mar-2026",
    "4 MAR. 2026",
    "Mar 4 2026",
    "04.03.2026",
    "4/3/26",
    "04-Mar-26",
    "4 March 26",
])
def test_date_forms(text):
    assert check_value(DATE, "2026-03-04", text)[0] == "match"


def test_date_day_first_two_digit_year():
    # As an invoice prints them: "Invoice Date 01-May-24 ... Payment Due 31-May-24".
    assert check_value(DATE, "2024-05-01", "Date Page INUS1 01-May-24 1 of 9") == ("match", False)
    assert check_value(DATE, "2024-05-31", "Payment Due 31-May-24") == ("match", False)
    assert check_value(DATE, "1999-05-01", "01-May-99")[0] == "match"
    assert check_value(DATE, "2024-05-02", "01-May-24")[0] == "mismatch"
    assert check_value(DATE, "2024-05-01", "01-May-245")[0] == "mismatch"  # not a year


def test_date_two_digit_year_pivot():
    assert check_value(DATE, "2069-01-31", "31/01/69")[0] == "match"
    assert check_value(DATE, "1970-01-31", "31/01/70")[0] == "match"
    assert check_value(DATE, "2070-01-31", "31/01/70")[0] == "mismatch"
    assert check_value(DATE, "2005-01-31", "31/01/05")[0] == "match"


def test_date_ambiguous_reading():
    assert check_value(DATE, "2026-04-03", "03/04/2026") == ("match", True)
    assert check_value(DATE, "2026-03-04", "03/04/2026") == ("match", True)
    assert check_value(DATE, "2026-03-04", "2026-03-04") == ("match", False)


def test_date_unambiguous_numeric():
    assert check_value(DATE, "2026-04-13", "13/04/2026") == ("match", False)
    assert check_value(DATE, "2026-13-04", "13/04/2026")[0] == "mismatch"  # invalid value
    assert check_value(DATE, "2026-04-04", "04/04/2026") == ("match", False)  # both readings are the same day


def test_date_unambiguous_expression_wins():
    assert check_value(DATE, "2026-03-04", "03/04/2026 and 4 March 2026") == ("match", False)


def test_date_mismatch_and_invalid_value():
    assert check_value(DATE, "2026-03-05", "2026-03-04")[0] == "mismatch"
    assert check_value(DATE, "2026-03-04", "no date")[0] == "mismatch"
    assert check_value(DATE, "2026-02-30", "30 February 2026")[0] == "mismatch"
    assert check_value(DATE, "4 March 2026", "4 March 2026")[0] == "mismatch"  # not an ISO value
    assert check_value(DATE, "2026-03-04", "31 February 2026")[0] == "mismatch"


# --- check_value: booleans, enums, strings, wrong types -------------------------------------------------------------


def test_boolean_boxes():
    assert check_value(BOOLEAN, True, "☒ Paid") == ("match", False)
    assert check_value(BOOLEAN, True, "☑ Paid")[0] == "match"
    assert check_value(BOOLEAN, False, "☐ Paid")[0] == "match"
    assert check_value(BOOLEAN, False, "☒ Paid")[0] == "mismatch"
    assert check_value(BOOLEAN, True, "☐ Paid")[0] == "mismatch"


def test_boolean_two_or_no_boxes_is_not_applicable():
    assert check_value(BOOLEAN, True, "Yes ☐ No ☒")[0] == "n/a"
    assert check_value(BOOLEAN, True, "The invoice is paid")[0] == "n/a"


def test_enum():
    assert check_value(ENUM, "paid", "Status: PAID") == ("match", False)
    assert check_value(ENUM, "paid", "settled in full")[0] == "n/a"
    assert check_value(ENUM, 5, "5")[0] == "mismatch"  # wrong type


def inferred(type="string", **kw) -> LeafNode:
    return LeafNode(**{**leaf(type, **kw).__dict__, "infer": "from the currency symbol and the issuer's country"})


def test_a_value_the_model_may_infer_matches_only_when_printed_word_for_word():
    currency = inferred()
    assert check_value(currency, "AUD", "Amount due AUD 206.92") == ("match", False)
    assert check_value(currency, "AUD", "Tax Invoice ABN 93 066 902 501") == ("n/a", False)  # inferred from it
    assert check_value(currency, "AUD", "Audit fee $5")[0] == "n/a"  # inside a word is not printed
    assert check_value(currency, 5, "5")[0] == "mismatch"  # wrong type
    assert check_value(inferred("number"), 7.5, "7.50 kg") == ("match", False)
    assert check_value(inferred("number"), 7.5, "about eight")[0] == "n/a"


def test_an_inferred_value_is_verified_by_its_line_low_and_marked_inferred():
    b = block("p1-b1", content="Tax Invoice ABN 93 066 902 501")
    context, blocks = setup((b, b.content))
    out = verify_field(inferred(), reply("AUD", ("p1-b1", "Tax Invoice ABN 93 066 902 501")), context, blocks)
    assert (out["status"], out["confidence"], out["inferred"]) == ("verified", "low", True)
    assert out["evidence"][0]["value_check"] == "n/a"
    printed = block("p1-b2", content="Currency: AUD")
    context, blocks = setup((printed, printed.content))
    out = verify_field(inferred(), reply("AUD", ("p1-b2", "Currency: AUD")), context, blocks)
    assert out["status"] == "verified" and "inferred" not in out
    plain = verify_field(STRING, reply("AUD", ("p1-b2", "Currency: AUD")), context, blocks)
    assert "inferred" not in plain


def test_string():
    assert check_value(STRING, "Acme Pty Ltd", "Buyer: Acme Pty Ltd") == ("match", False)
    assert check_value(STRING, "acme  pty ltd", "ACME Pty Ltd")[0] == "match"
    assert check_value(STRING, "Acme Pty Limited", "Buyer: Acme Pty Limited.")[0] == "match"
    assert check_value(STRING, "Acme Pty Ltd", "Buyer: Acne Pty Ltd, Sydney")[0] == "match"  # fuzzy
    assert check_value(STRING, "Acme Pty Ltd", "ACME PTY. LTD.")[0] == "match"
    assert check_value(STRING, "12 Smith Street", "12 Smlth Street")[0] == "match"
    assert check_value(STRING, "INV-0011", "INV-001")[0] == "mismatch"


def test_string_differing_only_in_punctuation_matches():
    assert check_value(STRING, "56 Marlin Street, Balmain NSW 2041", "56 Marlin Street\nBalmain NSW 2041")[0] == "match"
    assert check_value(STRING, "Acme, Inc.", "Acme Inc")[0] == "match"
    for value, text in [("1.5", "15"), ("€50", "$50"), ("INV-002", "INV-001")]:
        assert check_value(STRING, value, text)[0] == "mismatch"


def test_a_two_line_quote_holds_the_comma_value():
    b = block("p1-b1", "Text")
    c, blocks = setup((b, "56 Marlin Street\nBalmain NSW 2041"))
    quote = "56 Marlin Street\nBalmain NSW 2041"
    r = verify_field(STRING, reply("56 Marlin Street, Balmain NSW 2041", ("p1-b1", quote)), c, blocks)
    assert r["status"] == "verified"
    assert check_value(STRING, "INV-001", "INV-0011")[0] == "mismatch"
    assert check_value(STRING, "Globex Corporation", "Buyer: Acme Pty Ltd")[0] == "mismatch"
    assert check_value(STRING, "a much longer value than the text", "short")[0] == "mismatch"
    assert check_value(STRING, "", "anything")[0] == "mismatch"


@pytest.mark.parametrize("target,value", [
    (NUMBER, "12"), (NUMBER, None), (INTEGER, 1.5), (STRING, 12), (BOOLEAN, "true"), (BOOLEAN, 1), (DATE, 20260304),
])
def test_wrong_type_is_a_mismatch(target, value):
    assert check_value(target, value, "12 true 2026-03-04") == ("mismatch", False)


# --- verify_field: quote check and status (plan step 8) -------------------------------------------------------------


def invoice():
    b1 = block("p1-b1", "Key Value")
    b2 = block("p1-b2", "Key Value")
    return setup((b1, "Invoice No: INV-001"), (b2, "Total: 1,234.50"))


def test_verified_exact():
    c, blocks = invoice()
    r = verify_field(STRING, reply("INV-001", ("p1-b1", "Invoice No: INV-001")), c, blocks)
    assert r["status"] == "verified" and r["confidence"] == "high"
    assert r["evidence"] == [{
        "block_id": "p1-b1", "row": None, "type": "Key Value", "quote": "Invoice No: INV-001", "match": "exact",
        "value_check": "match", "bbox": blocks["p1-b1"].bbox.model_dump(), "cell": None,
    }]
    assert list(r) == ["value", "status", "confidence", "granular_confidence", "evidence", "context_blocks",
                       "repaired", "error", "signals"]
    assert r["context_blocks"] == ["p1-b1", "p1-b2"]
    assert r["granular_confidence"] == {"parse_confidence": 0.9, "extract_confidence": None, "weakest": None}
    assert r["repaired"] is False and r["error"] is None and r["signals"] is None


def labelled(*pairs):
    """pairs of (block, label, content, row or None): the context and the blocks dict, lines with the given labels."""
    return (ctx(*(line(b, content, label, row) for b, label, content, row in pairs)),
            {b.id: b for b, *_ in pairs})


@pytest.mark.parametrize("quote", ["Title: Fenwick Glassworks", "[p1-b8] Title: Fenwick Glassworks"])
def test_a_copied_line_prefix_is_not_part_of_the_quote(quote):
    b = block("p1-b8", "Title")
    c, blocks = setup((b, "Fenwick Glassworks"))
    r = verify_field(STRING, reply("Fenwick Glassworks", ("p1-b8", quote)), c, blocks)
    item = r["evidence"][0]
    assert r["status"] == "verified" and item["match"] == "exact" and item["quote"] == "Fenwick Glassworks"


def test_a_label_copied_onto_a_table_row_still_picks_the_cell():
    t = table()
    c, blocks = labelled((t, "Table row", "Nuts | 20 | $1.25", 2))
    r = verify_field(NUMBER, reply(1.25, ("p3-b2.r2", "Table row: Nuts | 20 | $1.25")), c, blocks)
    item = r["evidence"][0]
    assert r["status"] == "verified" and item["match"] == "exact" and item["quote"] == "Nuts | 20 | $1.25"
    assert item["cell"]["row"] == 2 and item["cell"]["col"] == 2


def test_a_label_quote_without_the_value_is_a_mismatch():
    b1, b2 = block("p1-b1"), block("p1-b2")
    c, blocks = setup((b1, "Buyer"), (b2, "Acme Pty Ltd"))
    r = verify_field(STRING, reply("Acme Pty Ltd", ("p1-b1", "Text: Buyer")), c, blocks)
    assert r["status"] == "unverified" and r["evidence"][0]["value_check"] == "mismatch"


@pytest.mark.parametrize("quote", ["Total: $500", "Text: Total: $500", "[p1-b1] Text: Total: $500"])
def test_a_line_whose_text_starts_with_a_word_and_colon_verifies(quote):
    b = block("p1-b1")
    c, blocks = setup((b, "Total: $500"))
    r = verify_field(NUMBER, reply(500, ("p1-b1", quote)), c, blocks)
    item = r["evidence"][0]
    assert r["status"] == "verified" and item["match"] == "exact" and item["quote"] == "Total: $500"


def test_a_quote_that_is_only_a_label_is_not_stripped_to_nothing():
    b = block("p1-b1")
    c, blocks = setup((b, "Buyer"))
    r = verify_field(STRING, reply("Buyer", ("p1-b1", "Text: ")), c, blocks)
    assert r["evidence"][0]["quote"] == "Text: "
    r = verify_field(STRING, reply("Buyer", ("p1-b1", "Text:")), c, blocks)
    assert r["evidence"][0]["quote"] == "Text:"
    r = verify_field(STRING, reply("Buyer", ("p1-b1", "[p1-b1] Text: ")), c, blocks)
    assert r["evidence"][0]["quote"] == "[p1-b1] Text: "


def test_fake_quote_is_unverified():
    c, blocks = invoice()
    r = verify_field(STRING, reply("INV-777", ("p1-b1", "Reference ZZZ-777 settled")), c, blocks)
    item = r["evidence"][0]
    assert r["status"] == "unverified" and r["confidence"] == "low"
    assert item["match"] is None and item["block_id"] == "p1-b1" and item["type"] == "Key Value"


def test_fuzzy_quote_cannot_supply_the_value():
    c, blocks = invoice()
    near = "Invoice No: INV-777"
    r = verify_field(STRING, reply("INV-777", ("p1-b1", near)), c, blocks)
    assert r["status"] == "unverified"
    assert r["evidence"][0]["match"] == "fuzzy" and r["evidence"][0]["value_check"] == "mismatch"
    r = verify_field(STRING, reply("INV-001", ("p1-b1", near)), c, blocks)
    assert r["status"] == "verified"
    assert r["evidence"][0]["match"] == "fuzzy" and r["evidence"][0]["value_check"] == "match"


GUIDANCE = (  # one sentence that holds several items, as a report prints its guidance
    "The Company kept its FY 14 guidance across the board, with revenue of $1.10 billion - $1.16 billion, Widget sales "
    "of $755 - $765 million, Gadget sales at $185 - $200 million until June 30, 2014, and Net Income of $496 million."
)


def cut_at(limit: int, text: str = GUIDANCE) -> str:
    """The most of the text a quote of `limit` characters holds, ending with a whole word."""
    return text[: limit + 1].rsplit(" ", 1)[0]


@pytest.mark.parametrize("target,value", [
    (STRING, "Gadget sales"), (STRING, "$185 - $200 million"), (NUMBER, 496), (DATE, "2014-06-30"),
])
@pytest.mark.parametrize("quote", [cut_at(120), GUIDANCE[:120], cut_at(120).replace("Company", "Compamy")])
def test_a_quote_cut_at_its_limit_is_read_on_to_the_end_of_its_line(target, value, quote):
    c, blocks = setup((block("p1-b1"), GUIDANCE))
    r = verify_field(target, reply(value, ("p1-b1", quote)), c, blocks, quote_limit=120)
    item = r["evidence"][0]
    assert r["status"] == "verified"
    assert item["value_check"] == "match" and item["quote"] == quote
    # a quote no limit cut is all the evidence there is
    for limit in (None, 200):
        r = verify_field(target, reply(value, ("p1-b1", quote)), c, blocks, quote_limit=limit)
        assert r["status"] == "unverified"


def test_a_cut_quote_does_not_verify_a_value_its_line_lacks_or_prints_before_it():
    c, blocks = setup((block("p1-b1"), GUIDANCE), (block("p1-b2"), "Gizmo sales of $42 million"))
    for value in ("Gizmo sales", "$186 - $200 million"):
        r = verify_field(STRING, reply(value, ("p1-b1", cut_at(120))), c, blocks, quote_limit=120)
        assert r["status"] == "unverified"
    later = GUIDANCE[GUIDANCE.index("revenue") :]
    r = verify_field(STRING, reply("The Company", ("p1-b1", cut_at(120, later))), c, blocks, quote_limit=120)
    assert r["status"] == "unverified"


def test_a_quote_as_long_as_its_limit_that_ends_its_line_is_not_cut():
    text = GUIDANCE[-120:]
    c, blocks = setup((block("p1-b1"), text))
    r = verify_field(STRING, reply("The Company", ("p1-b1", text)), c, blocks, quote_limit=120)
    assert r["status"] == "unverified" and r["evidence"][0]["value_check"] == "mismatch"


def test_a_cut_quote_of_a_table_row_is_read_on_in_its_row():
    b = block("p1-b1", "Table", cells=[cell(1, 0, GUIDANCE[:130]), cell(1, 1, "Gadget"), cell(2, 0, "Gizmo")])
    c, blocks = setup((b, f"{GUIDANCE[:130]} | Gadget", 1), (b, "Gizmo", 2))
    r = verify_field(STRING, reply("Gadget", ("p1-b1.r1", cut_at(120))), c, blocks, quote_limit=120)
    assert r["status"] == "verified" and r["evidence"][0]["cell"]["col"] == 1
    r = verify_field(STRING, reply("Gizmo", ("p1-b1.r1", cut_at(120))), c, blocks, quote_limit=120)
    assert r["status"] == "unverified"


def test_right_quote_wrong_value_is_unverified():
    c, blocks = invoice()
    r = verify_field(NUMBER, reply(1250.0, ("p1-b2", "Total: 1,234.50")), c, blocks)
    item = r["evidence"][0]
    assert r["status"] == "unverified"
    assert item["match"] == "exact" and item["value_check"] == "mismatch"


def test_invented_id_with_quote_in_another_line_moves():
    c, blocks = invoice()
    r = verify_field(NUMBER, reply(1234.5, ("p9-b9", "Total: 1,234.50")), c, blocks)
    assert r["status"] == "verified"
    assert r["evidence"][0]["block_id"] == "p1-b2" and r["evidence"][0]["match"] == "exact"


def test_wrong_id_moves_to_the_exact_line_before_a_fuzzy_one():
    a, b, d = block("p1-b1"), block("p1-b2"), block("p1-b3")
    c, blocks = setup((a, "Buyer: Acne Pty Ltd, Sydney"), (b, "Buyer: Acme Pty Ltd, Sydney"), (d, "other"))
    r = verify_field(STRING, reply("Acme Pty Ltd", ("p1-b3", "Acme Pty Ltd")), c, blocks)
    assert r["evidence"][0]["block_id"] == "p1-b2" and r["evidence"][0]["match"] == "exact"


def test_invented_id_with_quote_nowhere_is_unverified():
    c, blocks = invoice()
    r = verify_field(STRING, reply("X-1", ("p9-b9", "Invoice X-1")), c, blocks)
    item = r["evidence"][0]
    assert r["status"] == "unverified"
    assert item["block_id"] == "p9-b9" and item["type"] is None and item["bbox"] is None and item["match"] is None


def test_invented_row_id_keeps_block_and_row():
    c, blocks = invoice()
    item = verify_field(STRING, reply("X", ("p1-b2.r7", "nothing")), c, blocks)["evidence"][0]
    assert (item["block_id"], item["row"], item["type"]) == ("p1-b2", 7, "Key Value")


def test_decoy_for_the_right_type_verifies():
    """The documented limit: a real line with a value of the right type but for another purpose verifies."""
    sub, total = block("p1-b1", "Key Value"), block("p1-b2", "Key Value")
    c, blocks = setup((sub, "Subtotal: 1,000.00"), (total, "Total: 1,100.00"))
    r = verify_field(NUMBER, reply(1000.0, ("p1-b1", "Subtotal: 1,000.00")), c, blocks)
    assert r["status"] == "verified" and r["confidence"] == "high"


def test_ambiguous_date_verifies_but_is_low():
    b = block("p1-b1", "Key Value")
    c, blocks = setup((b, "Date: 03/04/2026"))
    r = verify_field(DATE, reply("2026-04-03", ("p1-b1", "Date: 03/04/2026")), c, blocks)
    assert r["status"] == "verified" and r["confidence"] == "low"
    assert "ambiguous" not in r["evidence"][0] and "_ambiguous" not in r["evidence"][0]
    assert r["granular_confidence"]["weakest"] == "extract"


def test_long_string_is_checked_against_its_block():
    text = "The Supplier agrees to deliver the goods within thirty days of the order date at its own cost."
    b = block("p1-b1", "Text", text)
    c, blocks = setup((b, text))
    value = "The Supplier agrees to deliver the goods within thirty days of the order date"
    r = verify_field(STRING, reply(value, ("p1-b1", "deliver the goods within thirty days")), c, blocks)
    assert r["status"] == "verified" and r["evidence"][0]["value_check"] == "match"
    short = verify_field(STRING, reply("a different promise altogether in prose form that is long",
                                       ("p1-b1", "deliver the goods")), c, blocks)
    assert short["status"] == "unverified" and short["evidence"][0]["value_check"] == "mismatch"


def test_long_string_from_a_row_is_checked_against_the_row_cells():
    cells = [cell(0, 0, "Item"), cell(0, 1, "Description"), cell(1, 0, "A-1"),
             cell(1, 1, "Heavy duty steel bracket with zinc plating")]
    t = block("p1-b1", "Table", cells=cells)
    c, blocks = setup((t, "A-1 | Heavy duty steel bracket with zinc plating", 1))
    r = verify_field(STRING, reply("Heavy duty steel bracket with zinc plating", ("p1-b1.r1", "A-1")), c, blocks)
    assert r["status"] == "verified" and r["evidence"][0]["value_check"] == "match"


# --- row ids and cells (N2) -----------------------------------------------------------------------------------------


def table():
    cells = [
        cell(0, 0, "Item"), cell(0, 1, "Qty"), cell(0, 2, "Price"),
        cell(1, 0, "Bolts"), cell(1, 1, "10"), cell(1, 2, "$2.50"),
        cell(2, 0, "Nuts"), cell(2, 1, "20"), cell(2, 2, "$1.25"),
    ]
    return block("p3-b2", "Table", cells=cells)


def test_row_cell_picked_with_box():
    t = table()
    c, blocks = setup((t, "Nuts | 20 | $1.25", 2))
    r = verify_field(NUMBER, reply(1.25, ("p3-b2.r2", "Nuts | 20 | $1.25")), c, blocks)
    item = r["evidence"][0]
    assert r["status"] == "verified"
    assert (item["block_id"], item["row"], item["type"]) == ("p3-b2", 2, "Table")
    assert item["cell"] == {"row": 2, "col": 2, "bbox": t.cells[8].bbox.model_dump()}
    assert item["bbox"] == t.cells[8].bbox.model_dump()


def test_row_cell_is_the_first_in_column_order():
    t = block("p3-b2", "Table", cells=[cell(1, 2, "7"), cell(1, 0, "Sevens: 7")])
    c, blocks = setup((t, "Sevens: 7 | 7", 1))
    item = verify_field(NUMBER, reply(7, ("p3-b2.r1", "Sevens: 7")), c, blocks)["evidence"][0]
    assert item["cell"]["col"] == 0


def test_row_without_a_holding_cell_has_no_cell():
    t = table()
    c, blocks = setup((t, "Nuts | 20 | $1.25", 2))
    # the quote is the whole row, and the value is a string made of several cells: no single cell holds it
    r = verify_field(STRING, reply("Nuts 20", ("p3-b2.r2", "Nuts | 20")), c, blocks)
    item = r["evidence"][0]
    assert item["row"] == 2 and item["cell"] is None
    assert item["bbox"] == t.bbox.model_dump()
    assert r["status"] == "verified"


def test_row_cell_without_a_box_falls_back_to_the_block_box():
    t = block("p3-b2", "Table", cells=[cell(1, 0, "42", bbox=False)])
    c, blocks = setup((t, "42", 1))
    item = verify_field(NUMBER, reply(42, ("p3-b2.r1", "42")), c, blocks)["evidence"][0]
    assert item["cell"] == {"row": 1, "col": 0, "bbox": None}
    assert item["bbox"] == t.bbox.model_dump()


def test_cell_merged_across_rows_is_found_on_each_row():
    t = block("p3-b2", "Table", cells=[cell(1, 0, "Total 99", row_span=2), cell(1, 1, "a"), cell(2, 1, "b")])
    c, blocks = setup((t, "Total 99 | a", 1), (t, "Total 99 | b", 2))
    for row in (1, 2):
        item = verify_field(NUMBER, reply(99, (f"p3-b2.r{row}", "Total 99")), c, blocks)["evidence"][0]
        assert item["row"] == row and item["cell"]["row"] == 1 and item["cell"]["col"] == 0


def test_quote_moves_from_one_row_to_another():
    t = table()
    c, blocks = setup((t, "Bolts | 10 | $2.50", 1), (t, "Nuts | 20 | $1.25", 2))
    item = verify_field(NUMBER, reply(20, ("p3-b2.r1", "Nuts | 20")), c, blocks)["evidence"][0]
    assert item["row"] == 2 and item["cell"]["col"] == 1


# --- not_found, error, evidence limits ------------------------------------------------------------------------------


def test_not_found():
    c, blocks = invoice()
    for given in ({"evidence": [], "value": None}, {"evidence": [{"block": "p1-b1", "quote": "x"}]}):
        r = verify_field(STRING, given, c, blocks, signals={"block": 0.9, "value": 0.9})
        assert r["status"] == "not_found" and r["value"] is None and r["evidence"] == []
        assert r["confidence"] == "low" and r["granular_confidence"] == {
            "parse_confidence": None, "extract_confidence": None, "weakest": None}
        assert r["context_blocks"] == ["p1-b1", "p1-b2"] and r["signals"] == {"block": 0.9, "value": 0.9}


def test_error_field():
    c, _ = invoice()
    r = error_field(STRING, c, "truncated", "the reply was cut off")
    assert r == {
        "value": None, "status": "error", "confidence": "low",
        "granular_confidence": {"parse_confidence": None, "extract_confidence": None, "weakest": None},
        "evidence": [], "context_blocks": ["p1-b1", "p1-b2"], "repaired": False,
        "error": {"code": "truncated", "message": "the reply was cut off"}, "signals": None,
    }
    assert error_field(STRING, None, "invalid_reply", "m")["context_blocks"] == []


def test_unverified_with_empty_evidence():
    c, blocks = invoice()
    r = verify_field(STRING, {"evidence": [], "value": "x"}, c, blocks)
    assert r["status"] == "unverified" and r["evidence"] == []


def test_at_most_three_evidence_items_and_one_verified_is_enough():
    c, blocks = invoice()
    cites = [("p1-b2", "Total: 1,234.50"), ("p1-b1", "Invoice No: INV-001")]
    r = verify_field(NUMBER, reply(1234.5, ("p9-b9", "nowhere"), *cites, ("p1-b2", "Total: 1,234.50")), c, blocks)
    assert len(r["evidence"]) == 3 and r["status"] == "verified"
    assert [i["match"] for i in r["evidence"]] == [None, "exact", "exact"]
    assert r["confidence"] == "high"  # the unverified items don't count against it
    assert r["evidence"][2]["value_check"] == "mismatch"


# --- confidence and weakest (D7, N3) --------------------------------------------------------------------------------


def one(leaf_=STRING, value="INV-001", content="Invoice No: INV-001", quote="INV-001", **kw):
    b = block("p1-b1", "Key Value", **{k: kw.pop(k) for k in ("confidence", "parse", "vlm") if k in kw})
    c, blocks = setup((b, content))
    return verify_field(leaf_, reply(value, ("p1-b1", quote)), c, blocks, **kw)


def test_high():
    r = one()
    assert (r["status"], r["confidence"], r["granular_confidence"]["weakest"]) == ("verified", "high", None)


def test_low_block_is_weakest_parse():
    r = one(confidence="low")
    assert r["status"] == "verified" and r["confidence"] == "low"
    assert r["granular_confidence"]["weakest"] == "parse"


def test_model_described_figure_is_low():
    vlm = VLMReading(scope="figure", model="m", revision="r", before="")
    r = one(vlm=vlm)
    assert r["confidence"] == "low" and r["granular_confidence"]["weakest"] == "parse"


def test_not_applicable_value_check_is_low_and_extract_weak():
    r = one(ENUM, "paid", "Status: settled", "settled")
    assert r["status"] == "verified" and r["evidence"][0]["value_check"] == "n/a"
    assert r["confidence"] == "low" and r["granular_confidence"]["weakest"] == "extract"


def test_repaired_is_never_high():
    r = one(repaired=True)
    assert r["status"] == "verified" and r["repaired"] is True
    assert r["confidence"] == "low" and r["granular_confidence"]["weakest"] == "extract"


def test_threshold(monkeypatch):
    monkeypatch.setitem(verify.TYPE_THRESHOLDS, "string", 0.9)
    assert one(signals={"block": 0.95, "value": 0.99})["confidence"] == "high"
    r = one(signals={"block": 0.8, "value": 0.99})
    assert r["confidence"] == "low" and r["granular_confidence"]["weakest"] == "extract"
    assert one(signals=None)["confidence"] == "low"  # no probability passes only a 0 threshold
    assert one(signals={"block": None, "value": None})["confidence"] == "low"
    monkeypatch.setitem(verify.TYPE_THRESHOLDS, "string", 0)
    assert one(signals=None)["confidence"] == "high"


def test_threshold_keys_by_date_and_enum(monkeypatch):
    monkeypatch.setitem(verify.TYPE_THRESHOLDS, "date", 0.9)
    monkeypatch.setitem(verify.TYPE_THRESHOLDS, "enum", 0.9)
    date = one(DATE, "2026-03-04", "Date: 2026-03-04", "2026-03-04", signals={"block": 0.5, "value": 0.5})
    enum = one(ENUM, "paid", "Status: paid", "paid", signals={"block": 0.5, "value": 0.5})
    assert date["confidence"] == "low" and enum["confidence"] == "low"
    assert one(signals={"block": 0.5, "value": 0.5})["confidence"] == "high"  # "string" has no threshold


def test_granular_confidence_from_signals():
    r = one(signals={"block": 0.9, "value": 0.5})
    assert r["granular_confidence"]["extract_confidence"] == pytest.approx(0.45)
    assert one(signals={"block": 0.9, "value": None})["granular_confidence"]["extract_confidence"] == 0.9
    assert one(signals={"block": None, "value": None})["granular_confidence"]["extract_confidence"] is None
    assert r["signals"] == {"block": 0.9, "value": 0.5}


def test_parse_confidence_is_the_minimum_over_verified_blocks():
    a, b = block("p1-b1", "Key Value", parse=0.9), block("p1-b2", "Key Value", parse=0.6)
    c, blocks = setup((a, "Total: 5"), (b, "Total: 5"))
    r = verify_field(NUMBER, reply(5, ("p1-b1", "Total: 5"), ("p1-b2", "Total: 5")), c, blocks)
    assert r["granular_confidence"]["parse_confidence"] == 0.6
    unverified = verify_field(NUMBER, reply(6, ("p1-b1", "Total: 5")), c, blocks)
    assert unverified["granular_confidence"]["parse_confidence"] is None


def test_low_block_cited_by_an_unverified_item_makes_weakest_parse_only_when_not_high():
    good, bad = block("p1-b1", "Key Value"), block("p1-b2", "Key Value", confidence="low")
    c, blocks = setup((good, "Total: 5"), (bad, "Other: 6"))
    r = verify_field(NUMBER, reply(5, ("p1-b1", "Total: 5"), ("p1-b2", "Other: 6")), c, blocks)
    # verified through the good block, the bad block's item fails its value check: still high
    assert r["confidence"] == "high"
    unverified = verify_field(NUMBER, reply(7, ("p1-b1", "Total: 5"), ("p1-b2", "Other: 6")), c, blocks)
    assert unverified["status"] == "unverified" and unverified["granular_confidence"]["weakest"] == "parse"


def test_a_verified_item_in_a_low_block_makes_the_field_low():
    good, bad = block("p1-b1", "Key Value"), block("p1-b2", "Key Value", confidence="low")
    c, blocks = setup((good, "Total: 5"), (bad, "Total: 5"))
    r = verify_field(NUMBER, reply(5, ("p1-b1", "Total: 5"), ("p1-b2", "Total: 5")), c, blocks)
    assert r["confidence"] == "low" and r["granular_confidence"]["weakest"] == "parse"


def test_unverified_with_an_invented_id_is_weak_on_extract():
    c, blocks = invoice()
    r = verify_field(STRING, reply("x", ("p9-b9", "nowhere")), c, blocks)
    assert r["granular_confidence"]["weakest"] == "extract"


def test_inputs_are_not_mutated():
    t = table()
    c, blocks = setup((t, "Nuts | 20 | $1.25", 2), (block("p1-b1", "Key Value"), "Total: 1,234.50"))
    given = reply(1.25, ("p9-b9", "Nuts | 20 | $1.25"), ("p1-b1", "Total: 1,234.50"))
    signals = {"block": 0.9, "value": 0.8}
    before = (copy.deepcopy(given), copy.deepcopy(c), copy.deepcopy(blocks), dict(signals))
    r = verify_field(NUMBER, given, c, blocks, signals=signals)
    assert (given, c, blocks, signals) == before
    r["signals"]["block"] = 0.0
    r["context_blocks"].append("x")
    assert signals == {"block": 0.9, "value": 0.8} and c.context_blocks == before[1].context_blocks


def test_an_image_upload_is_never_high_and_its_weakest_is_parse():
    plain, image = one(), one(image=True)
    assert plain["confidence"] == "high"
    assert (image["status"], image["value"], image["confidence"]) == (plain["status"], plain["value"], "low")
    assert image["granular_confidence"]["weakest"] == "parse"
    assert image["evidence"] == plain["evidence"]
    assert one(image=False)["confidence"] == "high"
