"""Extraction on a VLM parse (M4 Part B, phase B2): the recorded OvisOCR3 parse of a generated invoice, read by the
extractor with a stub model that answers as the golden labels say. Its tables and cells reach the extractor as a
parser's would."""

import json
import re
from pathlib import Path

import pytest

from lexer_studio.extract.run import extract
from lexer_studio.extract.schema import compile_schema
from lexer_studio.retrieval.answer import normalize
from tests.test_extract_run import document_lines, stub_chat
from tests.vlmparse_data import MODELS
from tests.vlmparse_recorded import RecordedClient, parse_vlm

GOLDEN = Path(__file__).parent / "fixtures" / "extract_golden_lists" / "invoice_classic_s1.json"
STEM = "invoice_classic_s1"


@pytest.mark.parametrize("model", MODELS)
def test_extraction_reads_the_tables_and_cells_of_a_vlm_parse(model, tmp_path, monkeypatch, model_server):
    golden = json.loads(GOLDEN.read_text())
    response = parse_vlm(STEM, tmp_path, RecordedClient(model, STEM))
    assert {p.stage for p in response.processing.passes} == {"vlm_parse"}
    compiled = compile_schema(golden["schema"])
    table_calls = []

    def handler(prompt, schema):
        properties = schema["properties"]
        if "tables" in properties:  # the list's mapping call: name the line-item table and its columns
            table_calls.append(prompt)
            menu = prompt.split("Tables:\n```\n", 1)[1].split("\n```", 1)[0]
            entry = next(e for e in menu.split("\n\n") if "Description" in e and "Amount" in e)
            head = re.search(r"columns: (.*)", entry)[1].split(" | ")
            column = {name.split(" ", 1)[1].lower(): int(name.split(" ", 1)[0][1:]) for name in head}
            return json.dumps({"tables": [{"table": re.match(r"\[([^\]]+)\]", entry)[1], "columns": {
                "description": column["description"], "quantity": column["qty"],
                "unit_price": column["unit price"], "amount": column["amount"],
            }}]})
        lines = document_lines(prompt)
        out = {}
        for path in properties:
            label = golden["fields"].get(path)
            hit = next((x for x in lines if label and normalize(label["printed"]) in normalize(x)), None)
            if hit is None:
                out[path] = {"evidence": [], "value": None}
                continue
            out[path] = {"evidence": [{"block": re.match(r"\[([^\]]+)\]", hit)[1], "quote": label["printed"]}],
                         "value": label["value"]}
        return json.dumps(out)

    stub_chat(monkeypatch, handler)
    out = extract(response, compiled)

    assert len(table_calls) == 1  # the line items were read from a table the VLM parse holds
    wanted = golden["lists"]["line_items"]["items"]
    assert out.lists["line_items"]["route"] == "table" and out.lists["line_items"]["items"] == len(wanted) > 0
    for i, truth in enumerate(wanted):
        for key, label in truth.items():
            field = out.fields[f"line_items[{i}].{key}"]
            assert (field["value"], field["status"]) == (label["value"], "verified"), (i, key)
            assert out.result["line_items"][i][key] == label["value"]
            assert field["evidence"] and field["evidence"][0]["bbox"] is not None  # the cell's box, to highlight
    verified = {p for p, f in out.fields.items() if f["status"] == "verified"}
    assert len(verified) >= 0.8 * len(golden["fields"])
