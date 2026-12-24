"""Tier A of M4's list golden set: the files are well formed, and every list cell is where the generator says.

Reads the PDFs' own text layer with pypdfium2; Lexer Studio's parser is never used (only its schema compiler).
A long invoice's layout is recorded in lists["line_items"]["variant"]: ruled, header_repeated, info_box
("none", "top", "bottom"), pages and totals_alone. The documents whose list items hold lists (lab reports, bank
statements, provider directories) nest the inner lists' items in each item; their variant says how each seed is laid out.
"""

import hashlib
import json
import re
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from lexer_studio.extract.result import validate_result
from lexer_studio.extract.schema import compile_schema
from tests.fixtures.make_extract_fixtures import (
    CELL_TAGS,
    GOLDEN,
    GOLDEN_LISTS,
    LIST_PATHS,
    LIST_SCHEMAS,
    OUT,
    TAGS,
    build_document,
    build_twin,
)
from tests.fixtures.make_fixtures import BOX_FONTS
from tests.test_extract_golden import KEYS, PAD, load, norm, page_texts

FILES = sorted(GOLDEN_LISTS.glob("*.json"))
NESTED_KINDS = set(LIST_PATHS)
NESTED = [p for p in FILES if re.sub(r"_s\d+(_scan)?$", "", p.stem) in NESTED_KINDS]
FLAT = [p for p in FILES if p not in NESTED]
LONG = [p for p in FILES if p.stem.startswith("invoice_long_s") and not p.stem.endswith("_scan")]
DIGITAL = [p for p in FILES if not p.stem.endswith("_scan")]
CELL_KEYS = {"value", "printed", "page", "bbox", "tags"}
# Ballot boxes (☒ ☐) are drawn in the first symbol font the machine has. The stored files were built on macOS with
# Apple Symbols; another font (DejaVu Sans on Linux CI) gives other PDF bytes and other box positions.
BOXES_AS_STORED = Path(next((f for f in BOX_FONTS if Path(f).exists()), "")).name == "Apple Symbols.ttf"


def nested_cells(items: list[dict], where: str):
    """Every cell of a list's items, inner lists' too: (concrete path, cell)."""
    for i, item in enumerate(items):
        for key, value in item.items():
            if isinstance(value, list):
                yield from nested_cells(value, f"{where}[{i}].{key}")
            else:
                yield (f"{where}[{i}]" if key == "value" and len(item) == 1 else f"{where}[{i}].{key}"), value


def cells(golden: dict):
    """Every list cell: (name, cell)."""
    for path, entry in golden["lists"].items():
        yield from nested_cells(entry["items"], path)


def digest(path: Path) -> str:
    """A file's SHA-256. Files are compared by digest: when two multi-megabyte files differ, pytest's diff of
    their bytes runs for hours."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def item_leaves(golden: dict) -> dict[str, dict]:
    return golden["schema"]["properties"]["line_items"]["items"]["properties"]


def test_files():
    assert len(FILES) == 71 and len(DIGITAL) == 64 and len(FLAT) == 55 and len(NESTED) == 16
    for path in FLAT:
        g = load(path)
        assert (OUT / g["doc"]).exists(), g["doc"]
        assert g["version"] == 2 and set(g) == KEYS | {"lists"} and g["tier"] == "A", path.name
        assert g["doc"] == f"{path.stem}.pdf" and set(g["lists"]) == {"line_items"}, path.name
        entry = g["lists"]["line_items"]
        assert entry["route"] == ("text" if g["layout"] == "compact" else "table"), path.name
        assert set(entry) == {"route", "items"} | ({"variant"} if g["layout"] == "long" else set()), path.name
        assert entry["items"], path.name
        for f in g["fields"].values():
            assert set(f["tags"]) <= set(TAGS), path.name
        for name, cell in cells(g):
            assert set(cell) == CELL_KEYS and set(cell["tags"]) <= set(CELL_TAGS), (path.name, name)
            assert ("table-cell" in cell["tags"]) == (entry["route"] == "table"), (path.name, name)


def test_nested_files():
    kinds = {k: [p for p in NESTED if p.stem.startswith(k) and not p.stem.endswith("_scan")] for k in NESTED_KINDS}
    assert {k: len(v) for k, v in kinds.items()} == {"lab_report": 5, "bank_statement": 4, "provider_directory": 5}
    assert sorted(p.stem for p in NESTED if p.stem.endswith("_scan")) == ["lab_report_s1_scan",
                                                                         "provider_directory_s1_scan"]
    for path in NESTED:
        g = load(path)
        outer = LIST_PATHS[g["kind"]]
        assert (OUT / g["doc"]).exists() and g["doc"] == f"{path.stem}.pdf", path.name
        assert g["version"] == 2 and set(g) == KEYS | {"lists"} and g["tier"] == "A", path.name
        assert g["schema"] == LIST_SCHEMAS[g["kind"]] and set(g["lists"]) == {outer}, path.name
        entry = g["lists"][outer]
        assert set(entry) == {"route", "items", "inner", "variant"} and entry["items"], path.name
        assert entry["route"] == ("text" if g["kind"] == "bank_statement" else "table"), path.name
        assert {k: v["route"] for k, v in entry["inner"].items()} == {
            {"lab_report": "results", "bank_statement": "transactions", "provider_directory": "specialties"}[g["kind"]]:
            "table"}, path.name
        assert entry["variant"]["label"], path.name
        for item in entry["items"]:
            assert set(item) <= set(item_keys(g, outer)) | set(entry["inner"]), path.name
            assert all(isinstance(item[k], list) for k in entry["inner"]), path.name
        for f in g["fields"].values():
            assert set(f["tags"]) <= set(TAGS), path.name
        for name, cell in cells(g):
            assert set(cell) == CELL_KEYS and set(cell["tags"]) <= set(CELL_TAGS), (path.name, name)


def item_keys(golden: dict, path: str) -> dict[str, dict]:
    return golden["schema"]["properties"][path]["items"]["properties"]


def test_scalars_match_m3():
    shared = [p for p in FILES if (GOLDEN / p.name).exists()]
    assert len(shared) == 44
    for path in shared:
        g, m3 = load(path), load(GOLDEN / path.name)
        assert g["doc"] == m3["doc"]
        for key in ("fields", "decoys", "absent", "retired"):
            assert g[key] == m3[key], (path.name, key)


def test_schemas_compile():
    for kind, schema in LIST_SCHEMAS.items():
        compiled = compile_schema(schema)
        assert [a.path for a in compiled.arrays] == [LIST_PATHS.get(kind, "line_items")], kind
        assert compiled.warnings == ()
    inner = {k: [i.path for a in compile_schema(LIST_SCHEMAS[k]).arrays for i in a.arrays] for k in LIST_PATHS}
    assert inner == {"lab_report": ["panels[].results"], "bank_statement": ["accounts[].transactions"],
                     "provider_directory": ["providers[].specialties"]}
    assert list(LIST_SCHEMAS["invoice"]["properties"])[-6:-4] == ["line_items", "subtotal"]
    assert LIST_SCHEMAS["invoice"]["properties"]["subtotal"]["x-lexer-studio-sum"] == "line_items[].amount"
    assert "line_items" not in load(GOLDEN / "invoice_classic_s1.json")["schema"]["properties"]


def check_items(items: list[dict], schema: dict, name: str) -> None:
    """Each item holds only its schema's keys, leaves the nullable ones out when empty, gives every cell its leaf's
    type, and holds each inner list's items in the same shape."""
    leaves = {"value": schema} if schema["type"] != "object" else schema["properties"]
    for i, item in enumerate(items):
        assert set(item) <= set(leaves), (name, i)
        for leaf, node in leaves.items():
            if node["type"] == "array":
                check_items(item[leaf], node["items"], f"{name}[{i}].{leaf}")
                continue
            nullable = isinstance(node["type"], list) and "null" in node["type"]
            if leaf not in item:
                assert nullable, (name, i, leaf)
                continue
            kind = set([node["type"]] if isinstance(node["type"], str) else node["type"]) - {"null"}
            v = item[leaf]["value"]
            if kind == {"integer"}:
                assert isinstance(v, int) and not isinstance(v, bool), (name, i, leaf)
            elif kind == {"number"}:
                assert isinstance(v, (int, float)) and not isinstance(v, bool), (name, i, leaf)
            else:
                assert isinstance(v, str), (name, i, leaf)


def test_cell_values_have_their_leaf_types():
    for path in FILES:
        g = load(path)
        compile_schema(g["schema"])
        for outer, entry in g["lists"].items():
            check_items(entry["items"], g["schema"]["properties"][outer]["items"], f"{path.name} {outer}")


def leaf_paths(compiled) -> set[str]:
    def walk(arrays):
        for a in arrays:
            yield from (leaf.path for leaf in a.leaves)
            yield from walk(a.arrays)

    return set(walk(compiled.arrays))


@pytest.mark.parametrize("path", NESTED, ids=lambda p: p.stem)
def test_nested_goldens_validate_against_their_schemas_and_their_paths_exist(path):
    g = load(path)
    compiled = compile_schema(g["schema"])
    outer = LIST_PATHS[g["kind"]]

    def shown(items: list[dict], schema: dict):
        out = []
        for item in items:
            if schema["type"] != "object":
                out.append(item["value"]["value"])
                continue
            out.append({k: (shown(item[k], n["items"]) if n["type"] == "array" else item[k]["value"] if k in item
                            else None) for k, n in schema["properties"].items()})
        return out

    result = {p: f["value"] for p, f in g["fields"].items()}
    result[outer] = shown(g["lists"][outer]["items"], g["schema"]["properties"][outer]["items"])
    assert validate_result(compiled, result) == []
    known = leaf_paths(compiled)
    for name, _ in cells(g):
        assert re.sub(r"\[\d+\]", "[]", name) in known, name
    assert set(g["fields"]) | set(g["absent"]) == {leaf.path for leaf in compiled.leaves}


@pytest.mark.parametrize("path", DIGITAL, ids=lambda p: p.stem)
def test_cells_are_in_the_text_layer_and_their_box(path):
    g = load(path)
    pdf = pdfium.PdfDocument(OUT / g["doc"])
    texts = page_texts(pdf, {c["page"] for _, c in cells(g)})
    for name, cell in cells(g):
        page = pdf[cell["page"] - 1]
        w, h = page.get_size()
        left, top, right, bottom = cell["bbox"]
        inside = norm(page.get_textpage().get_text_bounded(
            left * w - PAD, (1 - bottom) * h - PAD, right * w + PAD, (1 - top) * h + PAD))
        for line in cell["printed"].split("\n"):
            assert norm(line) in texts[cell["page"]], (path.stem, name, line)
            assert norm(line) in inside, (path.stem, name, line, inside)


def test_subtotal_is_the_sum_of_the_amounts():
    for path in FILES:
        g = load(path)
        if g["kind"] == "invoice":
            total = round(sum(item["amount"]["value"] for item in g["lists"]["line_items"]["items"]), 2)
            assert g["fields"]["subtotal"]["value"] == total, path.name


def test_long_invoices():
    assert len(LONG) == 10
    seen, boxes, alone, wrapped = [], [], 0, 0
    for path in LONG:
        g = load(path)
        entry, variant = g["lists"]["line_items"], g["lists"]["line_items"]["variant"]
        assert 20 <= len(entry["items"]) <= 80 and 2 <= variant["pages"] <= 5, path.name
        assert variant["pages"] == len(pdfium.PdfDocument(OUT / g["doc"])), path.name
        seen.append((variant["ruled"], variant["header_repeated"]))
        boxes.append(variant["info_box"])
        alone += variant["totals_alone"]
        assert (g["fields"]["total"]["page"] > max(c["page"] for _, c in cells(g))) == variant["totals_alone"]
        assert g["fields"]["total"]["page"] == variant["pages"]
        first = entry["items"][0]["amount"]["page"]
        assert first == 1
        for name, cell in cells(g):
            assert ("continued" in cell["tags"]) == (cell["page"] > first), (path.name, name)
        wrapped += sum("\n" in item["description"]["printed"] for item in entry["items"])
        for item in entry["items"]:
            d = item["description"]
            assert d["value"] == " ".join(d["printed"].split("\n"))
            assert ("long-string" in d["tags"]) == ("\n" in d["printed"])
            assert ("quantity" in item) == ("unit_price" in item)
        assert any("quantity" not in item for item in entry["items"]), path.name
    assert all(seen.count(combo) >= 2 for combo in {(r, h) for r in (True, False) for h in (True, False)})
    assert all(boxes.count(b) >= 2 for b in ("none", "top", "bottom"))
    assert alone >= 1 and wrapped > 0


def test_scanned_twins():
    twins = [p for p in FILES if p.stem.endswith("_scan")]
    assert len(twins) == 7
    for path in twins:
        g = load(path)
        source = load(GOLDEN_LISTS / f"{path.stem.removesuffix('_scan')}.json")
        a, b = pdfium.PdfDocument(OUT / g["doc"]), pdfium.PdfDocument(OUT / source["doc"])
        assert len(a) == len(b)
        assert all(not norm(a[i].get_textpage().get_text_bounded() or "") for i in range(len(a)))
        assert all("scan" in c["tags"] for _, c in cells(g))
        assert [(c["page"], c["bbox"]) for _, c in cells(g)] == [(c["page"], c["bbox"]) for _, c in cells(source)]
        assert {k: v["route"] for k, v in g["lists"].items()} == {k: v["route"] for k, v in source["lists"].items()}


def test_build_is_deterministic(tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    first = build_document("invoice", "long", 1, tmp_path / "a", lists=True)
    second = build_document("invoice", "long", 1, tmp_path / "b", lists=True)
    assert digest(tmp_path / "a" / first["doc"]) == digest(tmp_path / "b" / second["doc"])
    assert first == second == load(GOLDEN_LISTS / "invoice_long_s1.json")
    assert digest(tmp_path / "a" / first["doc"]) == digest(OUT / first["doc"])
    twins = [build_twin(first, tmp_path / "a"), build_twin(second, tmp_path / "b")]
    assert twins[0] == twins[1] == load(GOLDEN_LISTS / "invoice_long_s1_scan.json")
    # a twin is rendered pixels: the same bytes on every build on one machine, but not across machines (Linux
    # x86-64 in CI gives other bytes than the macOS arm64 build stored here), so it is not compared with the stored one
    assert digest(tmp_path / "a" / twins[0]["doc"]) == digest(tmp_path / "b" / twins[1]["doc"])


@pytest.mark.parametrize("kind,layout", [("invoice", "classic"), ("invoice", "split"), ("invoice", "compact"),
                                         ("purchase_order", "standard")])
def test_lists_build_shares_the_m3_pdf(tmp_path, kind, layout):
    (tmp_path / "m3").mkdir()
    g = build_document(kind, layout, 1, tmp_path, lists=True)
    m3 = build_document(kind, layout, 1, tmp_path / "m3")
    assert digest(tmp_path / g["doc"]) == digest(tmp_path / "m3" / m3["doc"])
    if kind == "purchase_order" and not BOXES_AS_STORED:
        pytest.skip("its ballot boxes are drawn in Apple Symbols in the stored files, a font this machine lacks")
    assert digest(tmp_path / g["doc"]) == digest(OUT / g["doc"])
    assert g == load(GOLDEN_LISTS / f"{Path(g['doc']).stem}.json")
    assert {k: g[k] for k in ("fields", "decoys", "absent", "retired")} == \
           {k: json.loads((GOLDEN / f"{Path(g['doc']).stem}.json").read_text())[k] for k in
            ("fields", "decoys", "absent", "retired")}


def pages_of(g: dict) -> int:
    return len(pdfium.PdfDocument(OUT / g["doc"]))


def test_lab_reports():
    seen, flagged = {}, 0
    for n in range(1, 6):
        g = load(GOLDEN_LISTS / f"lab_report_s{n}.json")
        entry = g["lists"]["panels"]
        v = entry["variant"]
        seen[n] = v
        assert v["pages"] == pages_of(g) and 3 <= len(entry["items"]) <= 6, n
        assert all("group-row" in p["name"]["tags"] and "table-cell" in p["name"]["tags"] for p in entry["items"])
        assert all(len(p["results"]) >= 2 for p in entry["items"])
        results = [r for p in entry["items"] for r in p["results"]]
        assert any("flag" not in r for r in results), n
        assert all(r["flag"]["value"] in ("H", "L") for r in results if "flag" in r)
        flagged += sum("flag" in r for r in results)
        wrapped = [r for r in results if "\n" in r["test"]["printed"]]
        assert bool(wrapped) == v["wrapped"], n
        for r in wrapped:
            assert "long-string" in r["test"]["tags"] and r["test"]["value"] == " ".join(r["test"]["printed"].split("\n"))
        cont = [c for _, c in cells(g) if c["page"] > 1]
        assert bool(cont) == (v["pages"] == 2) and all("continued" in c["tags"] for c in cont), n
        if v["pages"] == 2:  # the break falls inside a panel: its group row is on page 1, some of its results on page 2
            split = [p for p in entry["items"] if {r["value"]["page"] for r in p["results"]} == {1, 2}]
            assert len(split) == 1 and split[0]["name"]["page"] == 1, n
    assert [(v["ruled"], v["pages"], v["wrapped"]) for v in seen.values()] == [
        (True, 1, False), (False, 1, False), (True, 2, False), (False, 1, True), (False, 2, False)]
    assert not seen[5]["header_repeated"] and seen[3]["header_repeated"] and flagged > 0


def test_bank_statements():
    shapes = []
    for n in range(1, 5):
        g = load(GOLDEN_LISTS / f"bank_statement_s{n}.json")
        entry = g["lists"]["accounts"]
        v = entry["variant"]
        assert v["pages"] == pages_of(g) and v["accounts"] == len(entry["items"]) and 2 <= v["accounts"] <= 4, n
        texts = page_texts(pdfium.PdfDocument(OUT / g["doc"]), set(range(1, v["pages"] + 1)))
        for item in entry["items"]:
            assert item["account_name"]["tags"] == [] and item["account_number"]["tags"] == []
            for t in item["transactions"]:
                assert set(t) == {"date", "description", "amount"} and "table-cell" in t["date"]["tags"]
                assert re.fullmatch(r"\d{4}-\d\d-\d\d", t["date"]["value"])
        empty = [i for i in entry["items"] if not i["transactions"]]
        assert len(empty) == v["empty_account"]
        assert not empty or "No transactions this period" in " ".join(texts.values())
        for k in v["continued_accounts"]:
            pages = {t["date"]["page"] for t in entry["items"][k]["transactions"]}
            assert len(pages) == 2 and all("continued" in t["date"]["tags"] for t in entry["items"][k]["transactions"]
                                           if t["date"]["page"] > min(pages))
        shapes.append((v["accounts"], v["ruled"], v["pages"], bool(v["continued_accounts"]), v["empty_account"]))
        # an account's own table starts after its heading, on the page of the heading
        assert all(i["transactions"][0]["date"]["page"] >= i["account_name"]["page"] for i in entry["items"]
                   if i["transactions"])
    assert shapes == [(2, True, 1, False, False), (3, False, 1, False, True), (4, True, 3, True, False),
                      (3, False, 2, True, False)]


def test_provider_directories():
    for n, (sep, pages) in enumerate([("comma", 1), ("semicolon", 1), ("line_break", 1), ("bullet", 1), ("comma", 2)], 1):
        g = load(GOLDEN_LISTS / f"provider_directory_s{n}.json")
        entry = g["lists"]["providers"]
        v = entry["variant"]
        assert (v["separator"], v["pages"]) == (sep, pages) == (sep, pages_of(g)), n
        texts = " ".join(page_texts(pdfium.PdfDocument(OUT / g["doc"]), set(range(1, pages + 1))).values())
        singles = [p for p in entry["items"] if len(p["specialties"]) == 1]
        assert singles, n
        for p in entry["items"]:
            many = len(p["specialties"]) > 1
            assert all(("split-cell" in s["value"]["tags"]) == many for s in p["specialties"]), n
            assert all("table-cell" in s["value"]["tags"] for s in p["specialties"]), n
        if sep == "comma":
            assert "," in texts
        if sep == "bullet":
            assert "•" in texts and all(s["value"]["printed"] == s["value"]["value"]
                                         for p in entry["items"] for s in p["specialties"])
        if sep == "semicolon":
            assert ";" in texts and "," not in " ".join(s["value"]["printed"] for p in entry["items"]
                                                         for s in p["specialties"])
        if pages == 2:
            assert 26 <= len(entry["items"]) and {c["page"] for _, c in cells(g)} == {1, 2}
            assert all("continued" in c["tags"] for _, c in cells(g) if c["page"] == 2)
        if sep == "line_break":  # stacked lines: one line per specialty, each at its own height
            stacked = next(p for p in entry["items"] if len(p["specialties"]) > 1)
            tops = [s["value"]["bbox"][1] for s in stacked["specialties"]]
            assert tops == sorted(tops) and len(set(tops)) == len(tops)


@pytest.mark.parametrize("kind,seed", [("lab_report", 3), ("bank_statement", 3), ("provider_directory", 5)])
def test_nested_build_is_deterministic(tmp_path, kind, seed):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    first = build_document(kind, "standard", seed, tmp_path / "a", lists=True)
    second = build_document(kind, "standard", seed, tmp_path / "b", lists=True)
    assert digest(tmp_path / "a" / first["doc"]) == digest(tmp_path / "b" / second["doc"])
    assert first == second == load(GOLDEN_LISTS / f"{kind}_s{seed}.json")
    assert digest(tmp_path / "a" / first["doc"]) == digest(OUT / first["doc"])


@pytest.mark.parametrize("kind", ["lab_report", "provider_directory"])
def test_nested_scan_twin_is_built_like_the_other_twins(tmp_path, kind):
    twins = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        twins.append(build_twin(build_document(kind, "standard", 1, tmp_path / name, lists=True), tmp_path / name))
    assert twins[0] == twins[1] == load(GOLDEN_LISTS / f"{kind}_s1_scan.json")
    assert digest(tmp_path / "a" / twins[0]["doc"]) == digest(tmp_path / "b" / twins[1]["doc"])  # see above
    assert not (GOLDEN_LISTS / "bank_statement_s1_scan.json").exists()
