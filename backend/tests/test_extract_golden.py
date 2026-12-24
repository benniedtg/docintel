"""Tier A of M3's golden set: the files are well formed, and every label is where the generator says it is.

Reads the PDFs' own text layer with pypdfium2; Lexer Studio's parser is never used.
"""

import hashlib
import json
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from tests.fixtures.make_extract_fixtures import (
    GOLDEN,
    OUT,
    TAGS,
    build_document,
    build_haystack,
    build_twin,
)

FILES = sorted(GOLDEN.glob("*.json"))
KEYS = {"version", "about", "tier", "doc", "kind", "layout", "seed", "schema", "fields", "decoys", "absent",
        "retired"}
LEAF_TYPES = {"string", "number", "integer", "boolean"}
PAD = 2  # points


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def norm(text: str) -> str:
    return " ".join(text.split())


def schema_leaves(node: dict, depth: int = 1, prefix: str = "") -> list[str]:
    assert node["type"] == "object" and depth <= 3, prefix
    out = []
    for key, sub in node["properties"].items():
        kind = sub["type"]
        if kind == "object":
            out += schema_leaves(sub, depth + 1, f"{prefix}{key}.")
            continue
        types = set(kind) - {"null"} if isinstance(kind, list) else {kind}
        assert len(types) == 1 and types <= LEAF_TYPES, (key, kind)
        assert "items" not in sub and sub.get("description"), key
        if "format" in sub:
            assert sub["format"] == "date" and types == {"string"}, key
        out.append(f"{prefix}{key}")
    return out


def items(golden: dict):
    """Every field and decoy: (name, item)."""
    for path, f in golden["fields"].items():
        yield path, f
    for path, ds in golden["decoys"].items():
        for d in ds:
            yield f"{path} decoy {d['label']}", d


def test_files_exist():
    assert len(FILES) >= 50
    for g in map(load, FILES):
        assert (OUT / g["doc"]).exists(), g["doc"]


def test_format_and_tags():
    used = set()
    for path in FILES:
        g = load(path)
        assert g["version"] == 1 and set(g) == KEYS and g["tier"] == "A", path.name
        assert g["doc"] == f"{path.stem}.pdf"
        for f in g["fields"].values():
            assert set(f) == {"value", "printed", "page", "bbox", "tags"} and set(f["tags"]) <= set(TAGS), path.name
            used |= set(f["tags"])
        for ds in g["decoys"].values():
            for d in ds:
                assert set(d) == {"value", "printed", "label", "page", "bbox"}
    assert used == set(TAGS), set(TAGS) - used


def test_schema_and_leaves():
    for path in FILES:
        g = load(path)
        found = schema_leaves(g["schema"])
        assert not set(g["fields"]) & set(g["absent"]), path.name
        assert sorted(list(g["fields"]) + g["absent"]) == sorted(found), path.name
        assert set(g["decoys"]) <= set(g["fields"])
        for name, f in g["fields"].items():
            node = g["schema"]
            for part in name.split("."):
                node = node["properties"][part]
            kinds = set(node["type"] if isinstance(node["type"], list) else [node["type"]])
            v = f["value"]
            if "enum" in node:
                assert v in node["enum"], name
            elif "format" in node:
                assert isinstance(v, str) and len(v) == 10 and v[4] == v[7] == "-", name
            elif "boolean" in kinds:
                assert isinstance(v, bool), name
            elif "integer" in kinds:
                assert isinstance(v, int) and not isinstance(v, bool), name
            elif "number" in kinds:
                assert isinstance(v, (int, float)) and not isinstance(v, bool), name
            else:
                assert isinstance(v, str), name


def page_texts(pdf: pdfium.PdfDocument, pages: set[int]) -> dict[int, str]:
    return {p: norm(pdf[p - 1].get_textpage().get_text_bounded() or "") for p in pages}


@pytest.mark.parametrize("path", [p for p in FILES if not p.stem.endswith("_scan")], ids=lambda p: p.stem)
def test_printed_text_is_in_the_text_layer(path):
    g = load(path)
    pdf = pdfium.PdfDocument(OUT / g["doc"])
    pages = {item["page"] for _, item in items(g)}
    texts = page_texts(pdf, pages)
    for name, item in items(g):
        for line in item["printed"].split("\n"):
            assert norm(line) in texts[item["page"]], (path.stem, name, line)


@pytest.mark.parametrize("path", [p for p in FILES if not p.stem.endswith("_scan")], ids=lambda p: p.stem)
def test_printed_text_is_in_its_box(path):
    g = load(path)
    pdf = pdfium.PdfDocument(OUT / g["doc"])
    for name, item in items(g):
        page = pdf[item["page"] - 1]
        w, h = page.get_size()
        left, top, right, bottom = item["bbox"]
        inside = norm(page.get_textpage().get_text_bounded(
            left * w - PAD, (1 - bottom) * h - PAD, right * w + PAD, (1 - top) * h + PAD))
        for line in item["printed"].split("\n"):
            assert norm(line) in inside, (path.stem, name, line, inside)


def test_scanned_twins():
    twins = [p for p in FILES if p.stem.endswith("_scan")]
    assert len(twins) == 8
    for path in twins:
        g = load(path)
        source = load(GOLDEN / f"{path.stem.removesuffix('_scan')}.json")
        a, b = pdfium.PdfDocument(OUT / g["doc"]), pdfium.PdfDocument(OUT / source["doc"])
        assert len(a) == len(b)
        assert all(not norm(a[i].get_textpage().get_text_bounded() or "") for i in range(len(a)))
        assert all("scan" in f["tags"] for f in g["fields"].values())
        assert {k: (f["page"], f["bbox"]) for k, f in g["fields"].items()} == \
               {k: (f["page"], f["bbox"]) for k, f in source["fields"].items()}


def test_haystack():
    g = load(GOLDEN / "extract_manual.json")
    pdf = pdfium.PdfDocument(OUT / g["doc"])
    assert 190 <= len(pdf) <= 210
    assert len(g["fields"]) == 5 and len(g["absent"]) == 3
    assert sorted(f["page"] for f in g["fields"].values()) == [37, 88, 143, 171, 196]


def test_totals():
    goldens = [load(p) for p in FILES]
    assert sum(len(g["fields"]) for g in goldens) >= 500
    assert sum(len(g["absent"]) for g in goldens) >= 200


def test_build_is_deterministic(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = build_document("invoice", "classic", 1, tmp_path / "a")
    second = build_document("invoice", "classic", 1, tmp_path / "b")
    assert (tmp_path / "a" / first["doc"]).read_bytes() == (tmp_path / "b" / second["doc"]).read_bytes()
    assert first == second
    assert first == load(GOLDEN / "invoice_classic_s1.json")


def test_all_pdf_kinds_are_byte_identical_across_builds(tmp_path):
    """A digital document, its scanned twin and the merged haystack: the same bytes on every build."""
    hashes = []
    for name in ("a", "b"):
        out = tmp_path / name
        out.mkdir()
        golden = build_document("contract", "standard", 1, out)
        twin = build_twin(golden, out)
        haystack = build_haystack(out)
        hashes.append({g["doc"]: hashlib.sha256((out / g["doc"]).read_bytes()).hexdigest()
                       for g in (golden, twin, haystack)})
    assert len(hashes[0]) == 3 and hashes[0] == hashes[1]
