"""Tier B golden labels for M3: real public documents, labelled from their structured version.

usage (from backend/):
  uv run python tools/extract_labels.py DATA_DIR [--doc ID ...] [--twins ID,ID,...] [--review] [--lists]

DATA_DIR holds manifest.json (a list of {id, field, split, pdf, structured, ...}), schemas/<field>.json,
sources/<id>.json, and the files pdfs/<id>.pdf and structured/<id>.docx (or <id>-part01.docx, -part02.docx, ...;
arXiv entries give absolute paths: pdf {path}, structured [{path: "<folder of .tex files>", kind: "latex"},
{path: "<a .json file>", kind: "json"}], each part read by its kind and the kinds may be mixed).
A part {"kind": "pdf"} means no structured version: a quote is checked against the PDF's own text layer, and the
golden file's `about` says the labels were read by hand.
Writes labels/<id>.json; with --twins, pdfs/<id>_scan.pdf and labels/<id>_scan.json; with --review,
review/index.html and PNG crops (local only).
An arXiv label file's `doc` is "<id>.pdf" while its PDF lives at the manifest's absolute path (only the twin sits
in DATA_DIR/pdfs), so a runner must resolve documents through the manifest id.

Choosing a value takes judgment, so values are curated by hand in sources/<id>.json:
  {"version": 1, "doc": "<id>",
   "fields": {"<path>": {"value": <typed per the schema>, "printed": "<as the PDF's text layer shows it; lines
                          joined by \\n>", "quote": "<text in the structured version that holds the value>",
                          "page": <optional 1-based page hint>, "anchor": "<optional text on the same PDF line>",
                          "tags": ["table-cell"]}},
   "decoys": {"<path>": [{"value": ..., "printed": ..., "label": "prior year", "quote": ..., "page": ...,
                           "anchor": ...}]},
   "absent": ["<path>"], "absent_why": {"<path>": "<short reason>"},
   "unlabelled": {"<path>": "<reason>"}}
A field or decoy may also carry "occurrence" (1-based): the k-th candidate in page order after the page and anchor
filters (out of range: unplaced; never counted as ambiguous), so `printed` can stay tight. "unlabelled" names a leaf
whose value is in the document but can't be labelled from the structured version: it is neither present nor absent,
and is written to the golden file as retired (the scorer skips it), counted, and listed on the review page.

Each label (field or decoy) is checked: sourced (its quote occurs in the structured text, NFKC, casefolded,
whitespace folded), consistent (the printed text holds the value) and placed (its printed text found in the
PDF's own text layer with pypdfium2, never by our parser). A label failing a check is dropped and counted;
a document with under 90% of its fields placed gets no labels file.
Every schema leaf must be in exactly one of `fields`, `absent`, `unlabelled`, and every absent path needs an
`absent_why`, else ValueError.
Output is golden format version 1, as Tier A.
The tool prints numbers only; the review page may hold document text and stays local.

--lists (M4) writes labels-lists/<id>.json instead, golden format version 2 (see make_extract_fixtures.py), for each
document whose field has schemas-lists/<field>.json (the M3 schema plus arrays) and whose sources have a `lists` key;
default mode ignores that key and writes the same files as before. The scalar part (fields, decoys, absent, retired)
is what default mode writes, from the same code, and a document default mode would drop gets no list file. The
`lists` key holds one entry per array of the list schema (every array must appear):
  "lists": {"<array path>": {"route": "table" | "text",
                             "items": [{"<item key>": {"value": ..., "printed": ..., "quote": ..., "page": ...,
                                                       "anchor": ..., "occurrence": ..., "tags": []}}],
                             "unlabelled": {"<concrete cell path or the array path>": "<reason>"},
                             "absent_why": "<reason, required when items is []>"}}
An item key is the leaf's path inside the item, or "value" for a list of single values (arxiv paper.authors);
concrete paths are "line_items[3].quantity" or "paper.authors[2]". A cell has a scalar field's keys and goes through
the same check (sourced, consistent, placed). A nullable leaf missing from an item is a cell the document leaves
empty; a non-nullable one must be named in `unlabelled`. ValueError (naming the id and path) for an array missing from
`lists`, an unknown key, a cell both labelled and unlabelled, a non-nullable leaf missing without an `unlabelled`
entry, and an empty list without `absent_why`.
A cell failing a check is dropped, counted by reason and written to `retired` ("dropped: <reason>"); an `unlabelled`
cell is retired with its own reason, and a retired cell is left out of its item. A list with under 90% of its labelled
cells placed is retired whole ("under 90% of cells placed", items: []; its cells are then not listed in `retired`); an
array path in `unlabelled` retires the list with that reason. Cell tags (CELL_TAGS): table-cell when the route is
"table", long-string when `printed` has a line break, continued when the cell's page is after that of the list's first
placed cell, plus the `tags` of the sources (unknown ones raise). An item whose first placed cell is on an earlier page
than the previous item's is counted as out_of_order, an ambiguous placement as ambiguous; neither is dropped.
--twins writes labels-lists/<id>_scan.json (every cell tagged scan, doc the twin PDF) and never a PDF:
pdfs/<id>_scan.pdf must exist already. --review writes review-lists/index.html: per list its counts, retired cells
and a sample of items (the first 4, the last 3 and 5 random ones, seeded by the document id; all when 12 or fewer),
one row of crops each.
"""

import argparse
import functools
import html
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.fixtures.make_extract_fixtures import CELL_TAGS, TAGS, fix_stamps
from tests.fixtures.make_fixtures import image_pdf, render, scanify
from tools.eval_extract import _array_schemas, _cell_path, _item_keys, leaves, text_holds_value

KEEP_SHARE = 0.9  # a document is kept when at least this share of its fields is placed
MAX_GAP = 3  # a later line of a label sits below the previous one within this many line heights
REVIEW_PER_FIELD = 5
REVIEW_DPI = 110
LIST_KEYS = {"route", "items", "unlabelled", "absent_why"}
CELL_KEYS = {"value", "printed", "quote", "page", "anchor", "occurrence", "tags"}
ROUTES = ("table", "text")
SAMPLE_FIRST, SAMPLE_LAST, SAMPLE_RANDOM = 4, 3, 5  # a list's items on the lists review page
ABOUT = (
    "Tier B of the M3 golden set: a real public document whose labels come from its structured version, checked "
    "by quote, and are placed through the PDF's own text layer, never by our parser."
)
ABOUT_HAND = (
    "Tier B of the M3 golden set: a real public document with no structured version, whose labels were read by hand "
    "from the page; each is checked by quote against, and placed through, the PDF's own text layer, never by our "
    "parser."
)
COUNTS = ["fields", "fields_placed", "decoys", "decoys_placed", "absent", "unlabelled", "unsourced", "inconsistent",
          "unplaced",
          "ambiguous"]

Box = tuple[float, float, float, float]  # left, top, right, bottom: 0-1, origin top left


# --- the structured version ----------------------------------------------------------------------------------------


def norm(s: str) -> str:
    """NFKC, casefold, whitespace runs as one space."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()


def docx_text(path: Path) -> str:
    """Every paragraph and table cell of a .docx, and its section headers and footers."""
    from docx import Document
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    parts = [Paragraph(p, None).text for p in doc.element.body.iter(qn("w:p"))]
    for table in doc.element.body.iter(qn("w:tbl")):  # a cell's paragraphs together, one row per line
        for row in table.iter(qn("w:tr")):
            parts.append("\n".join(" ".join(Paragraph(p, None).text for p in cell.iter(qn("w:p")))
                                   for cell in row.iter(qn("w:tc"))))
    for section in doc.sections:
        for part in (section.header, section.footer, section.first_page_header, section.first_page_footer,
                     section.even_page_header, section.even_page_footer):
            parts += [p.text for p in part.paragraphs]
    return "\n".join(parts)


def latex_texts(folder: Path) -> list[str]:
    """The folder's .tex files joined, raw and converted to plain text."""
    from pylatexenc.latex2text import LatexNodes2Text

    raw = "\n".join(p.read_text(errors="replace") for p in sorted(folder.rglob("*.tex")))
    try:
        return [raw, LatexNodes2Text().latex_to_text(raw)]
    except Exception:  # noqa: BLE001 - malformed markup: the raw text still counts
        return [raw]


def structured_texts(entry: dict, data_dir: Path) -> list[str]:
    """Normalized texts of a document's structured version: a quote found in any one counts. Each part is read by
    its kind: docx parts joined as one text, latex (a folder) raw and converted, json (a file) as raw text, pdf
    (no structured version) the document's own text layer."""
    parts = entry["structured"]
    docx = [p for p in parts if p.get("kind", "docx") == "docx"]
    names = [f"{entry['id']}.docx"] if len(docx) == 1 else [f"{entry['id']}-part{i:02d}.docx" for i in
                                                           range(1, len(docx) + 1)]
    texts = [norm("\n".join(docx_text(data_dir / "structured" / n) for n in names))] if docx else []
    for part in parts:
        if part.get("kind") == "latex":
            texts += [norm(t) for t in latex_texts(Path(part["path"]))]
        elif part.get("kind") == "json":
            texts.append(norm(Path(part["path"]).read_text(errors="replace")))
        elif part.get("kind") == "pdf":
            doc = pdfium.PdfDocument(pdf_path(entry, data_dir))
            try:
                texts.append(norm("\n".join(page.get_textpage().get_text_range() for page in doc)))
            finally:
                doc.close()
    return texts


# --- the PDF's text layer ------------------------------------------------------------------------------------------


class Pdf:
    """A PDF's text layer: where a string is printed, per page."""

    def __init__(self, path: Path):
        self.doc = pdfium.PdfDocument(path)
        self.cache: dict[tuple[int, str], list[Box]] = {}

    def __len__(self) -> int:
        return len(self.doc)

    def rotated(self, index: int) -> bool:
        return self.doc[index].get_rotation() != 0

    def find(self, index: int, text: str) -> list[Box]:
        """Every box of `text` on a page (case folded), in the order the text layer holds them."""
        if (index, text) not in self.cache:
            page = self.doc[index]
            tp = page.get_textpage()
            left, bottom, right, top = page.get_cropbox()
            width, height = (right - left) or 1, (top - bottom) or 1
            boxes, search = [], tp.search(text, match_case=False)
            while hit := search.get_next():
                rects = [tp.get_rect(k) for k in range(tp.count_rects(*hit))]
                if rects and self.whole(tp, text, *hit):  # rects: (left, bottom, right, top), bottom-left origin
                    boxes.append(((min(r[0] for r in rects) - left) / width, (top - max(r[3] for r in rects)) / height,
                                  (max(r[2] for r in rects) - left) / width, (top - min(r[1] for r in rects)) / height))
            self.cache[(index, text)] = boxes
        return self.cache[(index, text)]

    @staticmethod
    def whole(tp, text: str, start: int, count: int) -> bool:
        """The hit is not glued to a letter or digit at an edge of `text` that is one itself, nor, for a digit
        edge, continued by a separator (. , - /) and a digit ("1,234" inside "1,234.5" or "2025-26")."""
        before = tp.get_text_range(max(start - 2, 0), min(start, 2))
        after = tp.get_text_range(start + count, 2)
        if text[0].isalnum() and before[-1:].isalnum() or text[-1].isalnum() and after[:1].isalnum():
            return False
        if text[0].isdigit() and len(before) == 2 and before[1] in ".,-/" and before[0].isdigit():
            return False
        return not (text[-1].isdigit() and len(after) == 2 and after[0] in ".,-/" and after[1].isdigit())

    def close(self) -> None:
        self.doc.close()


def same_line(a: Box, b: Box) -> bool:
    """Vertical overlap of at least half the smaller box's height."""
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3] - a[1], b[3] - b[1])


def union(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def candidates(pdf: Pdf, printed: str, page: int | None, anchor: str | None) -> list[tuple[int, Box]]:
    """Every place `printed` sits in the text layer: (0-based page, box), in page order."""
    lines = [ln.strip() for ln in printed.split("\n") if ln.strip()]
    found = []
    for p in [page - 1] if page and 0 < page <= len(pdf) else [] if page else range(len(pdf)):
        if pdf.rotated(p) or not lines:
            continue
        anchors = pdf.find(p, anchor.strip()) if anchor else None
        for first in pdf.find(p, lines[0]):
            chain = [first]
            for line in lines[1:]:
                prev = chain[-1]
                height = prev[3] - prev[1]
                below = [b for b in pdf.find(p, line)
                         if b[1] > prev[1] + height / 2 and b[1] - prev[3] <= MAX_GAP * height]
                if not below:
                    break
                chain.append(min(below, key=lambda b: b[1]))
            else:
                if anchors is None or any(same_line(b, a) for b in chain for a in anchors):
                    found.append((p, union(chain)))
    return found


# --- checking labels -----------------------------------------------------------------------------------------------


@dataclass
class Checked:
    """What happened to one label: the reason it was dropped (None when placed), its place, if it was ambiguous."""

    drop: str | None
    page: int = 0
    bbox: list[float] | None = None
    ambiguous: bool = False
    places: int = 0


def check(item: dict, kind: str, texts: list[str], pdf: Pdf) -> Checked:
    """Sourced, then consistent, then placed."""
    quote = norm(item.get("quote") or "")
    if not quote or not any(quote in t for t in texts):
        return Checked("unsourced")
    if kind in ("string", "number", "integer", "date") and not text_holds_value(item["printed"], item["value"], kind):
        return Checked("inconsistent")
    found = candidates(pdf, item["printed"], item.get("page"), item.get("anchor"))
    if not found:
        return Checked("unplaced")
    k = item.get("occurrence")
    if k is not None and not 0 < k <= len(found):
        return Checked("unplaced")
    page, box = found[k - 1 if k else 0]
    return Checked(None, page + 1, [round(v, 4) for v in box], k is None and len(found) > 1, len(found))


def field_tags(kind: str, item: dict, has_decoy: bool) -> list[str]:
    """Tier A's tags for a field, plus those the sources name; tags outside TAGS are rejected."""
    extra = set(item.get("tags", []))
    if extra - set(TAGS):
        raise ValueError(f"unknown tags: {sorted(extra - set(TAGS))}")
    printed = item["printed"]
    tags = extra | ({"exact-token"} if kind in ("number", "integer", "date")
                    or (kind == "string" and not re.search(r"\s", printed)) else set())
    if has_decoy:
        tags.add("decoy")
    if "\n" in printed or len(printed) > 200:
        tags.add("long-string")
    if kind == "date" and (m := re.fullmatch(r"\s*(\d{1,2})/(\d{1,2})/\d{4}\s*", printed)) and int(m[1]) <= 12:
        tags.add("ambiguous-date")
    return [t for t in TAGS if t in tags]


def label_document(entry: dict, sources: dict, schema: dict, texts: list[str], pdf: Pdf) -> tuple[dict | None, dict]:
    """The labels file of one document (None when dropped), and its counts, why-dropped and review entries."""
    kinds = leaves(schema)
    unlabelled = sources.get("unlabelled", {})
    for path in [*sources.get("fields", {}), *sources.get("decoys", {}), *sources.get("absent", []), *unlabelled]:
        if path not in kinds:
            raise ValueError(f"{entry['id']}: {path} is not a leaf of the {entry['field']} schema")
    absent_paths = sources.get("absent", [])
    uncovered = [p for p in kinds if p not in sources.get("fields", {}) and p not in absent_paths
                 and p not in unlabelled]
    if uncovered:
        raise ValueError(f"{entry['id']}: leaves in none of fields, absent, unlabelled: {uncovered}")
    twice = [p for p in kinds if (p in sources.get("fields", {})) + (p in absent_paths) + (p in unlabelled) > 1]
    if twice:
        raise ValueError(f"{entry['id']}: paths in more than one of fields, absent, unlabelled: {twice}")
    no_why = [p for p in absent_paths if not sources.get("absent_why", {}).get(p)]
    if no_why:
        raise ValueError(f"{entry['id']}: absent paths without an absent_why: {no_why}")
    n, entries, problems = Counter(), [], []

    def note(c: Checked, path: str, what: str) -> None:
        if c.drop or c.ambiguous:
            problems.append(f"  {path} {what} {c.drop or f'ambiguous {c.places}'}")

    fields, decoys = {}, {}
    for path, item in sources.get("fields", {}).items():
        n["fields"] += 1
        c = check(item, kinds[path], texts, pdf)
        n[c.drop or "fields_placed"] += 1
        n["ambiguous"] += c.ambiguous
        note(c, path, "field")
        if not c.drop:
            fields[path] = {"value": item["value"], "printed": item["printed"], "page": c.page, "bbox": c.bbox,
                            "item": item}
    for path, items in sources.get("decoys", {}).items():
        for k, item in enumerate(items):
            n["decoys"] += 1
            c = check(item, kinds[path], texts, pdf)
            n[c.drop or "decoys_placed"] += 1
            n["ambiguous"] += c.ambiguous
            note(c, path, f"decoy {k}")
            if not c.drop and path in fields and item["value"] != fields[path]["value"]:  # an equal value can't mislead
                decoys.setdefault(path, []).append({"value": item["value"], "printed": item["printed"],
                                                    "label": item["label"], "page": c.page, "bbox": c.bbox})
    absent = [p for p in kinds if p in absent_paths]
    n["absent"], n["unlabelled"] = len(absent), len(unlabelled)
    for path in absent:
        entries.append({"doc": entry["id"], "path": path, "why": f"absent: {sources['absent_why'][path]}"})
    for path in kinds:
        if path in unlabelled:
            entries.append({"doc": entry["id"], "path": path, "why": f"unlabelled: {unlabelled[path]}"})
    kept = n["fields"] > 0 and n["fields_placed"] >= KEEP_SHARE * n["fields"]
    info = {"counts": n, "kept": kept, "problems": problems,
            "placed": [{"doc": entry["id"], "path": p, "value": f["value"],
                                                   "printed": f["printed"], "quote": f["item"].get("quote", ""),
                                                   "page": f["page"], "bbox": f["bbox"]} for p, f in fields.items()],
            "absent": entries}
    if not kept:
        return None, info
    golden = {
        "version": 1, "about": ABOUT_HAND if all(p.get("kind") == "pdf" for p in entry["structured"]) else ABOUT,
        "tier": "B", "doc": f"{entry['id']}.pdf", "kind": entry["field"],
        "layout": "real", "seed": None, "split": entry["split"], "schema": schema,
        "fields": {p: {"value": f["value"], "printed": f["printed"], "page": f["page"], "bbox": f["bbox"],
                       "tags": field_tags(kinds[p], f["item"], p in decoys)} for p, f in
                   sorted(fields.items(), key=lambda kv: list(kinds).index(kv[0]))},
        "decoys": {p: decoys[p] for p in kinds if p in decoys},
        "absent": absent,
        "retired": [{"path": p, "reason": unlabelled[p]} for p in kinds if p in unlabelled],
    }
    return golden, info


# --- lists ---------------------------------------------------------------------------------------------------------


def validate_list(who: str, path: str, spec: dict, kinds: dict[str, str], nullable: set[str], scalar: bool) -> None:
    """ValueError, naming the document and the path, for a list entry that is malformed or incomplete."""
    if set(spec) - LIST_KEYS:
        raise ValueError(f"{who}: {path}: unknown keys {sorted(set(spec) - LIST_KEYS)}")
    if spec.get("route") not in ROUTES:
        raise ValueError(f"{who}: {path}: route must be one of {list(ROUTES)}")
    items, unlabelled = spec.get("items"), spec.get("unlabelled", {})
    if not isinstance(items, list):
        raise ValueError(f"{who}: {path}: items must be a list")
    concrete = {_cell_path(path, i, k, scalar) for i in range(len(items)) for k in kinds}
    for name in unlabelled:
        if name != path and name not in concrete:
            raise ValueError(f"{who}: {path}: unlabelled {name} is neither the array nor one of its cells")
    if path in unlabelled and items:
        raise ValueError(f"{who}: {path}: the array is unlabelled but has items")
    if not items and path not in unlabelled and not spec.get("absent_why"):
        raise ValueError(f"{who}: {path}: an empty list needs an absent_why")
    for i, item in enumerate(items):
        if set(item) - kinds.keys():
            raise ValueError(f"{who}: {path}[{i}]: unknown item keys {sorted(set(item) - kinds.keys())}")
        for key, kind in kinds.items():
            cell = _cell_path(path, i, key, scalar)
            if key in item:
                if set(item[key]) - CELL_KEYS or not {"value", "printed", "quote"} <= set(item[key]):
                    raise ValueError(f"{who}: {cell}: a cell has value, printed, quote and optionally "
                                     f"{sorted(CELL_KEYS - {'value', 'printed', 'quote'})}")
                if set(item[key].get("tags", [])) - set(CELL_TAGS):
                    raise ValueError(f"{who}: {cell}: unknown tags: {sorted(set(item[key]['tags']) - set(CELL_TAGS))}")
                if cell in unlabelled:
                    raise ValueError(f"{who}: {cell} is both labelled and unlabelled")
            elif key not in nullable and cell not in unlabelled:
                raise ValueError(f"{who}: {cell} is missing from its item and not nullable: label it or name it "
                                 f"in unlabelled")


def label_lists(entry: dict, sources: dict, list_schema: dict, texts: list[str], pdf: Pdf) -> tuple[dict, list, dict]:
    """The `lists` map of a version-2 labels file, the list entries for `retired`, and counts, problems and the
    review records of each list."""
    arrays, specs, who = _array_schemas(list_schema), sources["lists"], entry["id"]
    if missing := [p for p in arrays if p not in specs]:
        raise ValueError(f"{who}: arrays of the list schema missing from lists: {missing}")
    if extra := [p for p in specs if p not in arrays]:
        raise ValueError(f"{who}: lists names paths that are not arrays of the list schema: {extra}")
    n, problems, out, retired, records = Counter(), [], {}, [], []
    for path in arrays:
        spec, (kinds, nullable, scalar) = specs[path], _item_keys(arrays[path])
        validate_list(who, path, spec, kinds, nullable, scalar)
        items, unlabelled = spec["items"], spec.get("unlabelled", {})
        cp = functools.partial(_cell_path, path, scalar=scalar)
        ln, cell_retired, rows, first, previous = Counter(), [], [], None, None
        for i, item in enumerate(items):
            row, lead = {}, None
            for key, kind in kinds.items():
                if key not in item:
                    if cp(i, key) in unlabelled:
                        cell_retired.append({"path": cp(i, key), "reason": unlabelled[cp(i, key)]})
                        ln["retired_unlabelled"] += 1
                    continue
                src = item[key]
                ln["cells"] += 1
                c = check(src, kind, texts, pdf)
                ln[c.drop or "placed"] += 1
                ln["ambiguous"] += c.ambiguous
                if c.drop or c.ambiguous:
                    problems.append(f"  {cp(i, key)} cell {c.drop or f'ambiguous {c.places}'}")
                if c.drop:
                    cell_retired.append({"path": cp(i, key), "reason": f"dropped: {c.drop}"})
                    ln["retired_dropped"] += 1
                    continue
                first = c.page if first is None else first
                lead = c.page if lead is None else lead
                tags = set(src.get("tags", [])) | ({"table-cell"} if spec["route"] == "table" else set())
                tags |= {"long-string"} if "\n" in src["printed"] else set()
                tags |= {"continued"} if c.page > first else set()
                row[key] = {"value": src["value"], "printed": src["printed"], "page": c.page, "bbox": c.bbox,
                            "tags": [t for t in CELL_TAGS if t in tags]}
            if lead is not None:
                ln["out_of_order"] += previous is not None and lead < previous
                previous = lead
            rows.append(row)
        reason = unlabelled.get(path)
        if path in unlabelled:
            ln["retired_unlabelled"] = 1
        elif items and not (ln["cells"] and ln["placed"] >= KEEP_SHARE * ln["cells"]):
            reason = "under 90% of cells placed"
            ln["retired_list"] = 1
        if reason:
            ln["retired_unlabelled"] *= path in unlabelled  # a list retired whole lists none of its cells
            ln["retired_dropped"] = 0
            retired.append({"path": path, "reason": reason})
            rows, cell_retired = [], []
        else:
            retired += cell_retired
        n.update(ln)
        n["lists"] += 1
        n["lists_kept"] += not reason
        n["lists_retired"] += bool(reason)
        n["items"] += len(items)
        out[path] = {"route": spec["route"], "items": rows}
        records.append({"doc": who, "path": path, "route": spec["route"], "counts": ln, "items": len(items),
                        "retired": [*cell_retired, *([{"path": path, "reason": reason}] if reason else [])],
                        "rows": rows})
    return out, retired, {"counts": n, "problems": problems, "lists": records}


# --- twins and the review page -------------------------------------------------------------------------------------


def twin_labels(golden: dict) -> dict:
    """The labels of a document's scanned twin: the same, doc the twin PDF, `scan` on every field and list cell."""
    out = json.loads(json.dumps(golden))
    out["doc"] = f"{Path(golden['doc']).stem}_scan.pdf"
    for item in out["fields"].values():
        item["tags"] = [t for t in TAGS if t in {*item["tags"], "scan"}]
    for spec in (out.get("lists") or {}).values():
        for row in spec["items"]:
            for cell in row.values():
                cell["tags"] = [t for t in CELL_TAGS if t in {*cell["tags"], "scan"}]
    return out


def build_twin(golden: dict, pdf_path: Path, out_dir: Path) -> dict:
    """The scanned twin of a kept document: its pages rendered, made noisy, saved as images; same labels."""
    twin = f"{Path(golden['doc']).stem}_scan.pdf"
    n = len(pdfium.PdfDocument(pdf_path))
    image_pdf([scanify(render(pdf_path, i), seed=i + 1) for i in range(n)], out_dir / twin)
    fix_stamps(out_dir / twin)
    return twin_labels(golden)


def crop(pdf_path: Path, entry: dict, out: Path) -> None:
    """One page at about 110 dpi with the label's box drawn, cut to the box and an inch of margin."""
    pdf = pdfium.PdfDocument(pdf_path)
    img = pdf[entry["page"] - 1].render(scale=REVIEW_DPI / 72).to_pil().convert("RGB")
    pdf.close()
    w, h = img.size
    left, top, right, bottom = (entry["bbox"][0] * w, entry["bbox"][1] * h, entry["bbox"][2] * w, entry["bbox"][3] * h)
    ImageDraw.Draw(img).rectangle((left - 2, top - 2, right + 2, bottom + 2), outline=(220, 0, 0), width=2)
    img.crop((max(left - REVIEW_DPI, 0), max(top - REVIEW_DPI, 0), min(right + REVIEW_DPI, w),
              min(bottom + REVIEW_DPI, h))).save(out)


def write_review(data_dir: Path, results: list[dict]) -> int:
    """review/index.html: 5 random placed labels per field and every absent field. Returns the entry count."""
    out = data_dir / "review"
    out.mkdir(exist_ok=True)
    rows, count = [], 0
    for field in sorted({r["entry"]["field"] for r in results}):
        docs = [r for r in results if r["entry"]["field"] == field]
        placed = [(r, e) for r in docs for e in r["info"]["placed"]]
        picked = random.Random(field).sample(placed, min(REVIEW_PER_FIELD, len(placed)))
        rows.append(f"<h2>{html.escape(field)}</h2>")
        for r, e in picked:
            count += 1
            crop(r["pdf"], e, out / f"{count:03d}.png")
            rows.append(f"<div><p><b>{html.escape(e['doc'])}</b> {html.escape(e['path'])} (page {e['page']})<br>"
                        f"value: {html.escape(str(e['value']))}<br>printed: {html.escape(e['printed'])}<br>"
                        f"quote: {html.escape(e['quote'])}</p><img src='{count:03d}.png'></div>")
        for r in docs:
            for e in r["info"]["absent"]:
                count += 1
                rows.append(f"<div><p><b>{html.escape(e['doc'])}</b> {html.escape(e['path'])} "
                            f"<br>{html.escape(e['why'])}</p></div>")
    (out / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>Tier B review</title>"
                                    "<style>div{border-top:1px solid #aaa;margin:1em 0}img{max-width:100%}</style>"
                                    + "\n".join(rows))
    return count


def sample_rows(rows: list[dict], doc: str) -> list[int]:
    """Indexes of the items to review: all when 12 or fewer, else the first 4, the last 3 and 5 random ones."""
    if len(rows) <= SAMPLE_FIRST + SAMPLE_LAST + SAMPLE_RANDOM:
        return list(range(len(rows)))
    middle = list(range(SAMPLE_FIRST, len(rows) - SAMPLE_LAST))
    return [*range(SAMPLE_FIRST), *sorted(random.Random(doc).sample(middle, SAMPLE_RANDOM)),
            *range(len(rows) - SAMPLE_LAST, len(rows))]


def write_review_lists(data_dir: Path, results: list[dict]) -> int:
    """review-lists/index.html: per document and list its counts, retired cells and a sample of items, each a row of
    cell crops. Returns the number of items shown."""
    out = data_dir / "review-lists"
    out.mkdir(exist_ok=True)
    body, shown, images = [], 0, 0
    for r in results:
        for rec in r["info"]["lists"]:
            c = rec["counts"]
            body.append(f"<h3>{html.escape(rec['doc'])} {html.escape(rec['path'])} ({rec['route']})</h3>")
            body.append(f"<p>items {rec['items']} cells {c['placed']}/{c['cells']} "
                        f"dropped {c['unsourced'] + c['inconsistent'] + c['unplaced']} ambiguous {c['ambiguous']} "
                        f"out of order {c['out_of_order']}</p>")
            if rec["retired"]:
                body.append("<ul>" + "".join(f"<li>retired {html.escape(e['path'])}: {html.escape(e['reason'])}</li>"
                                              for e in rec["retired"]) + "</ul>")
            for i in sample_rows(rec["rows"], rec["doc"]):
                shown += 1
                cells = []
                for key, cell in rec["rows"][i].items():
                    images += 1
                    crop(r["pdf"], cell, out / f"{images:04d}.png")
                    cells.append(f"<figure><img src='{images:04d}.png'><figcaption>{html.escape(key)} "
                                 f"(page {cell['page']})<br>value: {html.escape(str(cell['value']))}<br>"
                                 f"printed: {html.escape(cell['printed'])}</figcaption></figure>")
                body.append(f"<div><p><b>item {i}</b></p><section>{''.join(cells) or 'no cell placed'}"
                            f"</section></div>")
    (out / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>Tier B lists review</title>"
                                    "<style>div{border-top:1px solid #aaa;margin:1em 0}img{max-width:100%}"
                                    "section{display:flex;gap:8px;flex-wrap:wrap}figure{margin:0;max-width:32%}"
                                    "</style>" + "\n".join(body))
    return shown


# --- the run -------------------------------------------------------------------------------------------------------


def pdf_path(entry: dict, data_dir: Path) -> Path:
    return Path(entry["pdf"]["path"]) if "path" in entry["pdf"] else data_dir / "pdfs" / f"{entry['id']}.pdf"


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def line(name: str, n: Counter, status: str) -> str:
    return (f"{name}: fields {n['fields_placed']}/{n['fields']} decoys {n['decoys_placed']}/{n['decoys']} "
            f"absent {n['absent']} unlabelled {n['unlabelled']} unsourced {n['unsourced']} "
            f"inconsistent {n['inconsistent']} "
            f"unplaced {n['unplaced']} ambiguous {n['ambiguous']} {status}")


def lists_line(name: str, n: Counter, status: str) -> str:
    return (f"{name}: lists kept {n['lists_kept']} retired {n['lists_retired']} of {n['lists']} items {n['items']} "
            f"cells {n['placed']}/{n['cells']} dropped unsourced {n['unsourced']} inconsistent {n['inconsistent']} "
            f"unplaced {n['unplaced']} retired unlabelled {n['retired_unlabelled']} dropped {n['retired_dropped']} "
            f"list {n['retired_list']} ambiguous {n['ambiguous']} out_of_order {n['out_of_order']} {status}")


def run_lists(data_dir: Path, only: list[str] | None = None, twins: list[str] = (), review: bool = False) -> list[dict]:
    """Label the lists of every document with a `lists` key in its sources, into labels-lists/; numbers only."""
    manifest = json.loads((data_dir / "manifest.json").read_text())
    results, groups = [], {}
    for entry in manifest:
        source = data_dir / "sources" / f"{entry['id']}.json"
        schema_lists = data_dir / "schemas-lists" / f"{entry['field']}.json"
        if (only and entry["id"] not in only) or not source.exists() or not schema_lists.exists():
            continue
        sources = json.loads(source.read_text())
        if "lists" not in sources:
            continue
        schema = json.loads((data_dir / "schemas" / f"{entry['field']}.json").read_text())
        list_schema = json.loads(schema_lists.read_text())
        path = pdf_path(entry, data_dir)
        pdf = Pdf(path)
        try:
            texts = structured_texts(entry, data_dir)
            golden, info = label_document(entry, sources, schema, texts, pdf)
            lists, retired, info = label_lists(entry, sources, list_schema, texts, pdf)
        finally:
            pdf.close()
        if golden:
            golden = {**golden, "version": 2, "schema": list_schema, "retired": [*golden["retired"], *retired],
                      "lists": lists}
            (data_dir / "labels-lists").mkdir(exist_ok=True)
            write_json(data_dir / "labels-lists" / f"{entry['id']}.json", golden)
            if entry["id"] in twins:
                if not (data_dir / "pdfs" / f"{entry['id']}_scan.pdf").exists():
                    raise FileNotFoundError(f"{entry['id']}: pdfs/{entry['id']}_scan.pdf is missing; "
                                            "build the twin with the default mode first")
                write_json(data_dir / "labels-lists" / f"{entry['id']}_scan.json", twin_labels(golden))
        print(lists_line(entry["id"], info["counts"], "kept" if golden else "dropped"))
        print(*info["problems"], sep="\n", end="\n" if info["problems"] else "")
        for key in (("field", entry["field"]), ("split", entry["split"])):
            g = groups.setdefault(key, [Counter(), Counter()])
            g[0].update(info["counts"])
            g[1]["kept" if golden else "dropped"] += 1
        results.append({"entry": entry, "info": info, "pdf": path, "golden": golden})
    for (kind, name), (n, k) in sorted(groups.items()):
        print(lists_line(f"{kind} {name}", n, f"kept {k['kept']} dropped {k['dropped']}"))
    n = Counter()
    for g in (g for (kind, _), g in groups.items() if kind == "field"):
        n.update(g[0])
    print(lists_line("total", n, f"documents {len(results)}"))
    if review:
        print(f"review items: {write_review_lists(data_dir, [r for r in results if r['golden']])}")
    return results


def run(data_dir: Path, only: list[str] | None = None, twins: list[str] = (), review: bool = False,
        lists: bool = False) -> list[dict]:
    """Label every document that has a sources file; print numbers only. Returns one result per document."""
    if lists:
        return run_lists(data_dir, only, twins, review)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    (data_dir / "labels").mkdir(exist_ok=True)
    results, groups = [], {}
    for entry in manifest:
        source = data_dir / "sources" / f"{entry['id']}.json"
        if (only and entry["id"] not in only) or not source.exists():
            continue
        schema = json.loads((data_dir / "schemas" / f"{entry['field']}.json").read_text())
        path = pdf_path(entry, data_dir)
        pdf = Pdf(path)
        try:
            golden, info = label_document(entry, json.loads(source.read_text()), schema,
                                          structured_texts(entry, data_dir), pdf)
        finally:
            pdf.close()
        if golden:
            write_json(data_dir / "labels" / f"{entry['id']}.json", golden)
            if entry["id"] in twins:
                (data_dir / "pdfs").mkdir(exist_ok=True)
                twin = build_twin(golden, path, data_dir / "pdfs")
                write_json(data_dir / "labels" / f"{entry['id']}_scan.json", twin)
        print(line(entry["id"], info["counts"], "kept" if golden else "dropped"))
        print(*info["problems"], sep="\n", end="\n" if info["problems"] else "")
        for key in (("field", entry["field"]), ("split", entry["split"])):
            g = groups.setdefault(key, [Counter(), Counter()])
            g[0].update(info["counts"])
            g[1]["kept" if golden else "dropped"] += 1
        results.append({"entry": entry, "info": info, "pdf": path, "golden": golden})
    for (kind, name), (n, k) in sorted(groups.items()):
        print(line(f"{kind} {name}", n, f"kept {k['kept']} dropped {k['dropped']}"))
    if review:
        print(f"review entries: {write_review(data_dir, [r for r in results if r['golden']])}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--doc", nargs="+", help="only these document ids")
    parser.add_argument("--twins", default="", help="comma-separated ids of kept documents to make scanned twins of")
    parser.add_argument("--review", action="store_true", help="write review/index.html and PNG crops")
    parser.add_argument("--lists", action="store_true", help="label the lists of the sources into labels-lists/")
    args = parser.parse_args()
    run(args.data_dir, args.doc, [t for t in args.twins.split(",") if t], args.review, args.lists)


if __name__ == "__main__":
    main()
