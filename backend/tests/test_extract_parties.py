"""A party's value that only repeats another party's, from that party's lines, is refused (extract/parties.py)."""

import json

import pytest

from lexer_studio.extract import run
from lexer_studio.extract.parties import check_parties
from lexer_studio.extract.schema import compile_schema
from tests.test_chunking import block, response
from tests.test_extract_run import stub_chat

pytestmark = pytest.mark.usefixtures("model_server")  # it counts the tokens

PARTY = {
    "type": "object",
    "properties": {
        "name": {"type": ["string", "null"]},
        "address": {"type": "object", "properties": {"street": {"type": ["string", "null"]}}},
        "email": {"type": ["string", "null"]},
    },
}
INVOICE = compile_schema({
    "type": "object",
    "properties": {"invoice_number": {"type": ["string", "null"]}, "vendor": PARTY, "bill_to": PARTY},
})
DOC = response([
    block("p1-b1", "Text", "Tax Invoice Harbour Water ABN 12 345 678 901", top=0.1),
    block("p1-b2", "Text", "Emailed to: jo@example.com MS J CITIZEN 6 SMITH ST SPRINGVALE", top=0.2),
    block("p2-b1", "Text", "Contact us: help@harbour.example", top=0.3),
    block("p2-b2", "Text", "Harbour Water writes to MS J CITIZEN at jo@example.com", top=0.4),
])
BLOCKS = {b.id: b for c in DOC.result.chunks for b in c.blocks}


def record(value, *blocks: str) -> dict:
    status = "not_found" if value is None else "verified"
    evidence = [
        {"block_id": b, "row": None, "quote": "q", "match": "exact", "value_check": "match"} for b in blocks
    ]
    return {
        "value": value, "status": status, "confidence": "high" if evidence else "low",
        "granular_confidence": {"parse_confidence": 0.9, "extract_confidence": 0.99, "weakest": None},
        "evidence": evidence, "context_blocks": [], "repaired": False, "error": None, "signals": None,
    }


def records(**given) -> dict[str, dict]:
    """Every leaf of INVOICE not found, but those given (path with `__` for `.`)."""
    out = {leaf.path: record(None) for leaf in INVOICE.leaves}
    out.update({path.replace("__", "."): r for path, r in given.items()})
    return out


def test_a_vendor_value_read_from_the_customers_lines_is_refused():
    r = records(
        vendor__name=record("Harbour Water", "p1-b1"),
        vendor__email=record("jo@example.com", "p1-b2"),
        vendor__address__street=record("6 SMITH ST", "p1-b2"),
        bill_to__name=record("MS J CITIZEN", "p1-b2"),
        bill_to__email=record("jo@example.com", "p1-b2"),
        bill_to__address__street=record("6 Smith St", "p1-b2"),
    )
    check_parties(INVOICE, r, BLOCKS)
    for path, same_as in [("vendor.email", "bill_to.email"), ("vendor.address.street", "bill_to.address.street")]:
        assert r[path]["status"] == "unverified"
        assert r[path]["confidence"] == "low"
        assert r[path]["granular_confidence"]["weakest"] == "extract"
        assert r[path]["refused"] == {"reason": "other_party", "same_as": same_as}
        assert r[path]["value"] is not None  # the candidate stays in `fields`
    for path in ("bill_to.email", "bill_to.address.street", "vendor.name", "bill_to.name"):
        assert r[path]["status"] == "verified" and "refused" not in r[path]


def test_a_line_is_the_other_partys_when_its_name_was_cited_from_it():
    # the line doesn't print the customer's name, but the customer's name was read from that block
    r = records(
        vendor__name=record("Harbour Water", "p1-b1"),
        vendor__email=record("help@harbour.example", "p2-b1"),
        bill_to__name=record("Jo Citizen", "p2-b1"),
        bill_to__email=record("help@harbour.example", "p2-b1"),
    )
    check_parties(INVOICE, r, BLOCKS)
    assert r["vendor.email"]["status"] == "unverified"
    assert r["bill_to.email"]["status"] == "verified"


def test_a_vendor_with_no_name_found_still_loses_a_value_from_the_customers_lines():
    r = records(
        vendor__email=record("jo@example.com", "p1-b2"),
        bill_to__name=record("MS J CITIZEN", "p1-b2"),
        bill_to__email=record("jo@example.com", "p1-b2"),
    )
    check_parties(INVOICE, r, BLOCKS)
    assert r["vendor.email"]["status"] == "unverified"
    assert r["bill_to.email"]["status"] == "verified"


def test_values_with_their_own_evidence_or_no_match_are_kept():
    cases = [
        # the vendor's value is cited from its own line too
        records(vendor__name=record("Harbour Water", "p1-b1"), vendor__email=record("jo@example.com", "p1-b2", "p1-b1"),
                bill_to__name=record("MS J CITIZEN", "p1-b2"), bill_to__email=record("jo@example.com", "p1-b2")),
        # different values
        records(vendor__name=record("Harbour Water", "p1-b1"), vendor__email=record("help@harbour.example", "p1-b2"),
                bill_to__name=record("MS J CITIZEN", "p1-b2"), bill_to__email=record("jo@example.com", "p1-b2")),
        # the customer isn't named: nothing says whose line it is
        records(vendor__name=record("Harbour Water", "p1-b1"), vendor__email=record("jo@example.com", "p1-b2"),
                bill_to__email=record("jo@example.com", "p1-b2")),
        # the customer's value isn't verified
        records(vendor__name=record("Harbour Water", "p1-b1"), vendor__email=record("jo@example.com", "p1-b2"),
                bill_to__name=record("MS J CITIZEN", "p1-b2"),
                bill_to__email={**record("jo@example.com", "p1-b2"), "status": "unverified"}),
        # both names are on the line: either party's
        records(vendor__name=record("Harbour Water", "p1-b1"), vendor__email=record("jo@example.com", "p2-b2"),
                bill_to__name=record("MS J CITIZEN", "p1-b2"), bill_to__email=record("jo@example.com", "p2-b2")),
        # both parties have the same name: nothing tells them apart
        records(vendor__name=record("MS J CITIZEN", "p1-b2"), vendor__email=record("jo@example.com", "p1-b2"),
                bill_to__name=record("MS J CITIZEN", "p1-b2"), bill_to__email=record("jo@example.com", "p1-b2")),
    ]
    for r in cases:
        before = json.dumps(r, sort_keys=True)
        check_parties(INVOICE, r, BLOCKS)
        assert json.dumps(r, sort_keys=True) == before


def test_only_named_sibling_objects_are_parties_at_any_depth():
    flat = {"type": "object", "properties": {"name": {"type": ["string", "null"]}, "email": {"type": ["string", "null"]}}}
    compiled = compile_schema({
        "type": "object",
        "properties": {
            "parties": {"type": "object", "properties": {"landlord": flat, "tenant": flat}},
            "ship_to": {"type": "object", "properties": {"email": {"type": ["string", "null"]}}},
        },
    })
    r = {leaf.path: record(None) for leaf in compiled.leaves}
    r.update({
        "parties.landlord.name": record("Harbour Water", "p1-b1"),
        "parties.landlord.email": record("jo@example.com", "p1-b2"),
        "parties.tenant.name": record("MS J CITIZEN", "p1-b2"),
        "parties.tenant.email": record("jo@example.com", "p1-b2"),
        "ship_to.email": record("jo@example.com", "p1-b2"),
    })
    check_parties(compiled, r, BLOCKS)
    assert r["parties.landlord.email"]["refused"]["same_as"] == "parties.tenant.email"
    assert r["parties.tenant.email"]["status"] == "verified"
    assert r["ship_to.email"]["status"] == "verified"  # no name: not a party


def test_extract_keeps_a_refused_value_out_of_the_result(monkeypatch):
    answers = {
        "vendor.name": ("p1-b1", "Harbour Water", "Harbour Water"),
        "vendor.email": ("p1-b2", "jo@example.com", "jo@example.com"),
        "bill_to.name": ("p1-b2", "MS J CITIZEN", "MS J CITIZEN"),
        "bill_to.email": ("p1-b2", "jo@example.com", "jo@example.com"),
    }

    def handler(prompt, schema):
        out = {}
        for path in schema["properties"]:
            block_id, quote, value = answers.get(path, (None, None, None))
            out[path] = {"evidence": [{"block": block_id, "quote": quote}] if block_id else [], "value": value}
        return json.dumps(out)

    stub_chat(monkeypatch, handler)
    out = run.extract(DOC, INVOICE)
    assert out.result["vendor"]["email"] is None
    assert out.result["vendor"]["name"] == "Harbour Water"
    assert out.result["bill_to"]["email"] == "jo@example.com"
    assert out.fields["vendor.email"]["status"] == "unverified"
    assert out.fields["vendor.email"]["refused"] == {"reason": "other_party", "same_as": "bill_to.email"}
