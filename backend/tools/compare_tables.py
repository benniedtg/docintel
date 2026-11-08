"""Compare table structure from TableFormer FAST and from grid rebuilding against TableFormer ACCURATE.

usage (from backend/):
  uv run python tools/compare_tables.py NORMALIZED_PDF ACCURATE_RESULT_JSON --out DIR [--pages FIRST-LAST]
                                         [--cache FILE]

NORMALIZED_PDF and ACCURATE_RESULT_JSON are a published final result's normalized.pdf and result.json (in
storage under the attempt's prefix); its tables are the reference. ACCURATE is not ground truth: where the
methods disagree, the report shows the table's image next to each version to judge by eye.

--cache keeps the FAST run (its tables and the pages' words) in FILE and reuses it, so a change to grid
rebuilding is re-measured in seconds. Writes DIR/index.html and DIR/tables.json. They hold the document's table text and images: keep them local
and delete them with the document (deletion does not know about them).

Only tables on pages with native text are compared: grid rebuilding needs the PDF's words.
"""

import argparse
import base64
import html
import io
import json
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

import pypdfium2 as pdfium
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.pipeline_options import (
    OcrMode, PdfPipelineOptions, TableFormerMode, TableStructureOptions, TesseractCliOcrOptions,
)
from docling.datamodel.settings import settings as docling_settings
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.base import BoundingBox

from docintel.config import settings
from docintel.parse import engine, grid
from docintel.schema import ParseResponse

GAP = 2  # also convert up to this many table-free pages between table pages (fewer, longer passes)


def _norm(text: str) -> str:
    return " ".join(text.split())


def _iou(a: tuple, b: tuple) -> float:
    """a, b: (left, top, right, bottom)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _ranges(pages: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for p in sorted(pages):
        if out and p - out[-1][1] <= GAP + 1:
            out[-1] = (out[-1][0], p)
        else:
            out.append((p, p))
    return out


# --- metrics --------------------------------------------------------------------------------------------

def _texts(cells: list[dict]) -> Counter:
    return Counter(t for c in cells if (t := _norm(c["text"])))


def _rows(cells: list[dict]) -> Counter:
    by_row = defaultdict(list)
    for c in cells:
        if _norm(c["text"]):
            by_row[c["row"]].append((c["col"], _norm(c["text"])))
    return Counter(tuple(t for _, t in sorted(row)) for row in by_row.values())


def _body_rows(cells: list[dict]) -> Counter:
    """Rows that hold numbers (line items): label and values in column order. Header conventions aside, this
    is what extraction reads."""
    return Counter(row for row in _rows(cells) if any(grid.is_number(t) for t in row))


def _f1(ref: Counter, got: Counter) -> float:
    if not ref and not got:
        return 1.0
    tp = sum((ref & got).values())
    if tp == 0:
        return 0.0
    precision, recall = tp / sum(got.values()), tp / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def _words(cells: list[dict]) -> Counter:
    return Counter(w for c in cells for w in c["text"].split())


def _shape(cells: list[dict]) -> tuple[int, int]:
    if not cells:
        return (0, 0)
    return (max(c["row"] + c["row_span"] for c in cells), max(c["col"] + c["col_span"] for c in cells))


def _key(cells: list[dict]) -> set:
    return {(c["row"], c["col"], c["row_span"], c["col_span"], _norm(c["text"])) for c in cells if _norm(c["text"])}


def metrics(ref: list[dict], got: list[dict] | None) -> dict:
    if got is None:
        return {"matched": False, "exact": False, "shape_equal": False, "cell_f1": 0.0, "row_f1": 0.0,
                "body_row_f1": 0.0, "text_recall": 0.0}
    ref_words = _words(ref)
    return {
        "matched": True,
        "exact": _key(ref) == _key(got),
        "shape_equal": _shape(ref) == _shape(got),
        "cell_f1": round(_f1(_texts(ref), _texts(got)), 3),
        "row_f1": round(_f1(_rows(ref), _rows(got)), 3),
        "body_row_f1": round(_f1(_body_rows(ref), _body_rows(got)), 3),
        "text_recall": round(sum((ref_words & _words(got)).values()) / max(1, sum(ref_words.values())), 3),
    }


# --- inputs -----------------------------------------------------------------------------------------------

def reference_tables(result: ParseResponse, pages: range | None) -> tuple[list[dict], Counter]:
    """ACCURATE tables on native-text pages, and how many were skipped, by reason."""
    info = {p.page: p for p in result.pages}
    out, skipped = [], Counter()
    for b in result.result.chunks[0].blocks:
        if b.type != "Table" or not b.cells or (pages and b.bbox.page not in pages):
            continue
        page = info[b.bbox.page]
        if page.text_source not in ("native", "mixed"):
            skipped["ocr page"] += 1
            continue
        out.append({
            "id": b.id, "page": b.bbox.page,
            "box": (b.bbox.left, b.bbox.top, b.bbox.left + b.bbox.width, b.bbox.top + b.bbox.height),
            "cells": [{"row": c.row, "col": c.col, "row_span": c.row_span, "col_span": c.col_span, "text": c.text}
                      for c in b.cells],
        })
    return out, skipped


def fast_run(pdf: Path, pages: list[int]):
    """TableFormer FAST over the table pages, keeping each page's words. Returns (tables by page, words by
    page, page sizes, table-structure seconds)."""
    options = PdfPipelineOptions(
        do_ocr=True,
        ocr_options=TesseractCliOcrOptions(lang=["eng"], mode=OcrMode.DEFAULT),
        do_table_structure=True,
        table_structure_options=TableStructureOptions(mode=TableFormerMode.FAST),
        accelerator_options=AcceleratorOptions(device=settings.device, num_threads=settings.worker_threads),
        generate_parsed_pages=True,
    )
    converter = DocumentConverter(format_options={engine.PDF: PdfFormatOption(pipeline_cls=engine._Pipeline,
                                                                              pipeline_options=options)})
    docling_settings.debug.profile_pipeline_timings = True
    engine._Pipeline.timeout_s, engine._Pipeline.tables = None, True
    tables, words, sizes, seconds = defaultdict(list), {}, {}, 0.0
    for first, last in _ranges(pages):
        res = converter.convert(pdf, page_range=(first, last), raises_on_error=False)
        if "table_structure" in res.timings:
            seconds += float(res.timings["table_structure"].total())
        for page in res.pages:
            size = page.size
            sizes[page.page_no] = (size.width, size.height)
            words[page.page_no] = [
                grid.Word(c.text, box.l, box.t, box.r, box.b)
                for c in (page.parsed_page.word_cells if page.parsed_page else [])
                for box in [c.rect.to_bounding_box().to_top_left_origin(size.height)]
            ]
        for t in res.document.tables:
            prov = t.prov[0]
            w, h = sizes[prov.page_no]
            box: BoundingBox = prov.bbox.to_top_left_origin(h)
            tables[prov.page_no].append({
                "box": (box.l / w, box.t / h, box.r / w, box.b / h),
                "cells": [{"row": c.start_row_offset_idx, "col": c.start_col_offset_idx, "row_span": c.row_span,
                           "col_span": c.col_span, "text": c.text} for c in t.data.table_cells],
            })
    return tables, words, sizes, seconds


def rebuild_grid(ref: dict, words: list[grid.Word], size: tuple[float, float]) -> tuple[grid.Grid, float]:
    w, h = size
    left, top, right, bottom = ref["box"][0] * w, ref["box"][1] * h, ref["box"][2] * w, ref["box"][3] * h
    inside = [x for x in words if left <= (x.l + x.r) / 2 <= right and top <= (x.t + x.b) / 2 <= bottom]
    started = time.perf_counter()
    result = grid.rebuild(inside)
    return result, time.perf_counter() - started


# --- report -----------------------------------------------------------------------------------------------

def _crop(pdf: pdfium.PdfDocument, page: int, box: tuple) -> str:
    image = pdf[page - 1].render(scale=1.5).to_pil()
    w, h = image.size
    pad = 8
    region = image.crop((max(0, box[0] * w - pad), max(0, box[1] * h - pad), min(w, box[2] * w + pad),
                         min(h, box[3] * h + pad))).convert("RGB")
    buf = io.BytesIO()
    region.save(buf, "JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode()


def _table_html(cells: list[dict] | None, ref_texts: Counter | None) -> str:
    if cells is None:
        return "<p class='none'>no matching table</p>"
    rows = defaultdict(list)
    for c in cells:
        rows[c["row"]].append(c)
    out = ["<table>"]
    for r in range(_shape(cells)[0]):
        out.append("<tr>")
        for c in sorted(rows.get(r, []), key=lambda c: c["col"]):
            text = _norm(c["text"])
            diff = ref_texts is not None and text and text not in ref_texts
            out.append(f"<td rowspan={c['row_span']} colspan={c['col_span']}{' class=diff' if diff else ''}>"
                       f"{html.escape(text)}</td>")
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


def _mean(xs: list[float]) -> float:
    return round(sum(xs) / len(xs), 3) if xs else 0.0


def summary(rows: list[dict], fast_s: float, grid_s: float) -> dict:
    ok = [r for r in rows if r["grid_ok"]]

    def agg(subset: list[dict], method: str) -> dict:
        m = [r[method] for r in subset]
        return {
            "tables": len(m),
            "exact": _mean([float(x["exact"]) for x in m]),
            "shape_equal": _mean([float(x["shape_equal"]) for x in m]),
            "cell_f1": _mean([x["cell_f1"] for x in m]),
            "row_f1": _mean([x["row_f1"] for x in m]),
            "body_row_f1": _mean([x["body_row_f1"] for x in m]),
            "text_recall": _mean([x["text_recall"] for x in m]),
        }

    return {
        "fast": {**agg(rows, "fast"), "table_structure_s": round(fast_s, 1)},
        "grid_all": {**agg(rows, "grid"), "seconds": round(grid_s, 3)},
        "grid_ok": {**agg(ok, "grid"), "share_ok": _mean([1.0] * len(ok) + [0.0] * (len(rows) - len(ok)))},
        "grid_not_ok_reasons": Counter(r["grid_reason"] for r in rows if not r["grid_ok"]).most_common(),
    }


STYLE = """
body{font:13px system-ui,sans-serif;margin:16px;color:#18181b;background:#fafafa}
h1{font-size:18px}h2{font-size:14px;margin:28px 0 6px}
.sum td,.sum th{border:1px solid #d4d4d8;padding:4px 8px;text-align:right}.sum th:first-child{text-align:left}
.row{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;align-items:start}
.col{background:#fff;border:1px solid #e4e4e7;border-radius:6px;padding:8px;overflow:auto}
.col h3{margin:0 0 6px;font-size:12px;color:#52525b}
.col img{max-width:100%}
.col table{border-collapse:collapse;font-size:11px}.col td{border:1px solid #e4e4e7;padding:2px 4px}
td.diff{background:#fee2e2}.none{color:#a1a1aa}.bad{color:#b91c1c}.good{color:#15803d}
"""


def write_report(out: Path, rows: list[dict], summ: dict, source: str, pdf: pdfium.PdfDocument) -> None:
    def pct(x: float) -> str:
        return f"{x * 100:.0f}%"

    s = summ
    parts = [f"<title>Table comparison</title><style>{STYLE}</style><h1>Table structure vs TableFormer ACCURATE</h1>",
             f"<p>{html.escape(source)}: {len(rows)} tables on native-text pages. "
             "Red cells: text that no cell of the ACCURATE table has. Line items: rows holding numbers, compared as "
             "label plus values in order (header layout aside). Sorted worst first.</p>",
             "<table class=sum><tr><th>method</th><th>tables</th><th>exact</th><th>same shape</th><th>cell F1</th>"
             "<th>row F1</th><th>line-item F1</th><th>text recall</th><th>time</th></tr>"]
    for name, m, t in [("FAST", s["fast"], f"{s['fast']['table_structure_s']} s"),
                       ("grid, all tables", s["grid_all"], f"{s['grid_all']['seconds']} s"),
                       (f"grid, tables it accepts ({pct(s['grid_ok']['share_ok'])})", s["grid_ok"], "")]:
        parts.append(f"<tr><th>{name}</th><td>{m['tables']}</td><td>{pct(m['exact'])}</td><td>{pct(m['shape_equal'])}</td>"
                     f"<td>{m['cell_f1']}</td><td>{m['row_f1']}</td><td>{m['body_row_f1']}</td><td>{m['text_recall']}</td>"
                     f"<td>{t}</td></tr>")
    parts.append("</table><p>Grid rejected tables because: " + html.escape(
        "; ".join(f"{reason} ({n})" for reason, n in s["grid_not_ok_reasons"]) or "none") + "</p>")

    for r in sorted(rows, key=lambda r: min(r["fast"]["body_row_f1"], r["grid"]["body_row_f1"])):
        ref_texts = _texts(r["ref_cells"])
        verdict = "<span class=good>accepted</span>" if r["grid_ok"] else f"<span class=bad>rejected: {html.escape(r['grid_reason'])}</span>"
        parts.append(
            f"<h2>{r['id']} (page {r['page']}): line-item F1 FAST {r['fast']['body_row_f1']}, grid {r['grid']['body_row_f1']}"
            f" &middot; grid {verdict}</h2><div class=row>"
            f"<div class=col><h3>page image</h3><img src='data:image/jpeg;base64,{_crop(pdf, r['page'], r['box'])}'></div>"
            f"<div class=col><h3>ACCURATE (reference)</h3>{_table_html(r['ref_cells'], None)}</div>"
            f"<div class=col><h3>FAST</h3>{_table_html(r['fast_cells'], ref_texts)}</div>"
            f"<div class=col><h3>grid</h3>{_table_html(r['grid_cells'], ref_texts)}</div></div>"
        )
    (out / "index.html").write_text("".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pages", help="FIRST-LAST")
    parser.add_argument("--cache", type=Path, help="reuse (or save) the FAST run here")
    args = parser.parse_args()
    pages = range(int(args.pages.split("-")[0]), int(args.pages.split("-")[1]) + 1) if args.pages else None

    reference, skipped = reference_tables(ParseResponse.model_validate_json(args.result.read_bytes()), pages)
    if args.cache and args.cache.exists():
        fast_tables, words, sizes, fast_s = pickle.loads(args.cache.read_bytes())
    else:
        started = time.monotonic()
        fast_tables, words, sizes, fast_s = fast_run(args.pdf, sorted({t["page"] for t in reference}))
        print(f"FAST pass: {time.monotonic() - started:.0f} s wall, table structure {fast_s:.0f} s")
        if args.cache:
            args.cache.write_bytes(pickle.dumps((dict(fast_tables), words, sizes, fast_s)))

    rows, grid_s = [], 0.0
    for ref in reference:
        candidates = fast_tables.get(ref["page"], [])
        best = max(candidates, key=lambda t: _iou(t["box"], ref["box"]), default=None)
        fast_cells = best["cells"] if best is not None and _iou(best["box"], ref["box"]) >= 0.5 else None
        g, seconds = rebuild_grid(ref, words.get(ref["page"], []), sizes.get(ref["page"], (1, 1)))
        grid_s += seconds
        grid_cells = [{"row": c.row, "col": c.col, "row_span": c.row_span, "col_span": c.col_span, "text": c.text}
                      for c in g.cells]
        rows.append({
            "id": ref["id"], "page": ref["page"], "box": ref["box"],
            "ref_shape": _shape(ref["cells"]), "fast_shape": _shape(fast_cells or []), "grid_shape": (g.rows, g.cols),
            "fast": metrics(ref["cells"], fast_cells), "grid": metrics(ref["cells"], grid_cells),
            "grid_ok": g.ok, "grid_reason": g.reason, "grid_ms": round(seconds * 1000, 2),
            "ref_cells": ref["cells"], "fast_cells": fast_cells, "grid_cells": grid_cells,
        })

    summ = summary(rows, fast_s, grid_s)
    summ["skipped_tables"] = dict(skipped)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables.json").write_text(json.dumps({"summary": summ, "tables": rows}, indent=1))
    pdf = pdfium.PdfDocument(args.pdf)
    write_report(args.out, rows, summ, args.pdf.name, pdf)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
