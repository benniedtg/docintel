"""Tier B golden labels for M3: real public documents, labelled from their structured version.

usage (from backend/):
  uv run python tools/extract_labels.py DATA_DIR [--doc ID ...] [--twins ID,ID,...] [--review]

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
"""

import argparse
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
from tests.fixtures.make_extract_fixtures import TAGS, fix_stamps
from tests.fixtures.make_fixtures import image_pdf, render, scanify
from tools.eval_extract import leaves, text_holds_value

KEEP_SHARE = 0.9  # a document is kept when at least this share of its fields is placed
MAX_GAP = 3  # a later line of a label sits below the previous one within this many line heights
REVIEW_PER_FIELD = 5
REVIEW_DPI = 110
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


# --- twins and the review page -------------------------------------------------------------------------------------


def build_twin(golden: dict, pdf_path: Path, out_dir: Path) -> dict:
    """The scanned twin of a kept document: its pages rendered, made noisy, saved as images; same labels."""
    twin = f"{Path(golden['doc']).stem}_scan.pdf"
    n = len(pdfium.PdfDocument(pdf_path))
    image_pdf([scanify(render(pdf_path, i), seed=i + 1) for i in range(n)], out_dir / twin)
    fix_stamps(out_dir / twin)
    out = json.loads(json.dumps(golden))
    out["doc"] = twin
    for item in out["fields"].values():
        item["tags"] = [t for t in TAGS if t in {*item["tags"], "scan"}]
    return out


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


def run(data_dir: Path, only: list[str] | None = None, twins: list[str] = (), review: bool = False) -> list[dict]:
    """Label every document that has a sources file; print numbers only. Returns one result per document."""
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
    args = parser.parse_args()
    run(args.data_dir, args.doc, [t for t in args.twins.split(",") if t], args.review)


if __name__ == "__main__":
    main()
