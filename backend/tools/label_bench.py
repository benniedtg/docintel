"""Tables read as figures and figures read as tables, and which step of the parser decided.

usage (from backend/):
  uv run python tools/label_bench.py DATA_DIR [--limit N] [--json OUT]

DATA_DIR holds pdfs/<name>.pdf, labelled in one of two ways:
- groundtruth/<name>.html beside them (tools/table_bench.py's sets): one page each. A reference with a table marks a
  table page, which is right when a table was found on it; one without marks a figure page, which is right when none
  was.
- without groundtruth/: papers with a text layer. A numbered caption there ("Figure 3: ...", "Table 2 Results") labels
  the table and figure regions it is nearest to, within CAPTION_GAP. Check first that the set's figure floats hold
  images and its table floats hold tables. Captions are read from the PDF, not from the parse, with pypdfium2.

Each document goes through the whole parse pipeline, figure classification included, as the worker runs it. Every
label is taken after each step: the layout model's, after the grid rule (lexer_studio/parse/figures.py: figure regions
whose text or ruling forms a grid become tables), and the final block's (after the caption rule,
lexer_studio/parse/figure_classifier.py). The final label is also given per confidence, to see how many of the mistakes
are among the low-confidence blocks.

Numbers and labels only: no document text is printed or written. Keep data sets that are not ours outside the repo.
"""

import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

# A caption's first line: punctuated, or followed by a capital or nothing (not "Table 3 shows ..." in running text).
CAPTION = re.compile(r"^(Figure|FIGURE|Fig\.|FIG\.|Table|TABLE)\s+([0-9]+|[IVX]+)(?:\s*[.:|]|\s+[A-Z(]|\s*$)")
CAPTION_GAP = 0.06  # of the page's height
STEPS = ("layout", "grid_rule", "final")


def record_regions(pages: dict[int, list[dict]]) -> None:
    """Records each page's table and figure regions in its first pass: the layout model's label, the grid rule's and
    its checks."""
    from lexer_studio.parse import figures

    relabel = figures.relabel_tables

    def recorded(page) -> int:
        checks = {c.id: checks for c, _, checks in figures.figure_checks(page)}
        regions = []
        for c in page.predictions.layout.clusters:
            if c.label.value in ("table", "picture"):
                box = c.bbox.to_top_left_origin(page.size.height)
                regions.append((c, {
                    "layout": "table" if c.label.value == "table" else "figure",
                    "score": round(c.confidence, 3),
                    "box": [round(v, 4) for v in (box.l / page.size.width, box.t / page.size.height,
                                                  box.r / page.size.width, box.b / page.size.height)],
                    "checks": {k: v if isinstance(v, bool | int) else round(v, 3)
                               for k, v in checks.get(c.id, {}).items()},
                }))
        n = relabel(page)
        for c, region in regions:
            region["grid_rule"] = "table" if c.label.value == "table" else "figure"
        pages.setdefault(page.page_no, [region for _, region in regions])
        return n

    figures.relabel_tables = recorded


def _box(block) -> list[float]:
    b = block.bbox
    return [b.left, b.top, b.left + b.width, b.top + b.height]


def _covered(a: list[float], b: list[float]) -> float:
    """The share of a that b covers."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return w * h / area if w > 0 and h > 0 and area > 0 else 0.0


def _gap(caption: list[float], region: list[float]) -> float | None:
    """The space between a caption and a region above or below it; None when they share no width."""
    if min(caption[2], region[2]) <= max(caption[0], region[0]):
        return None
    return max(0.0, caption[1] - region[3], region[1] - caption[3])


def page_label(regions: list[dict], step: str) -> str:
    labels = {r[step] for r in regions}
    return "table" if "table" in labels else "figure" if "figure" in labels else "none"


def label_page(regions: list[dict], blocks: list, truth: str) -> dict:
    """One page of a set with references: what was found on it after each step."""
    types = {b.type for b in blocks}
    final = "table" if "Table" in types else "figure" if "Figure" in types else "none"
    best = max((b for b in blocks if b.type.lower() == final), key=lambda b: b.bbox.width * b.bbox.height, default=None)
    return {"truth": truth, "layout": page_label(regions, "layout"), "grid_rule": page_label(regions, "grid_rule"),
            "final": final, "confidence": best.confidence if best else None,
            "score": max((r["score"] for r in regions), default=None), "regions": regions}


def captions(page) -> list[tuple[list[float], str]]:
    """The first lines of the numbered captions on a PDFium page: (box, "table" or "figure")."""
    width, height = page.get_size()
    text = page.get_textpage()
    lines: list[list] = []  # [left, bottom, right, top, text], runs joined along each line
    for l, b, r, t in sorted((text.get_rect(i) for i in range(text.count_rects())), key=lambda x: (-x[3], x[0])):
        words = text.get_text_bounded(l, b, r, t).strip()
        for line in lines:
            level = min(t, line[3]) - max(b, line[1]) > 0.5 * min(t - b, line[3] - line[1])
            if level and 0 <= l - line[2] + 1 < 2 * (t - b):
                line[2], line[4] = r, f"{line[4]} {words}"
                break
        else:
            lines.append([l, b, r, t, words])
    return [([l / width, 1 - t / height, r / width, 1 - b / height], "table" if m[1].lower() == "table" else "figure")
            for l, b, r, t, words in lines if (m := CAPTION.match(" ".join(words.split())))]


def label_regions(regions: list[dict], blocks: list, found: list[tuple[list[float], str]]) -> list[dict]:
    """The regions of one page of a paper, each with the truth its nearest caption gives (None without one in reach)
    and the final block it became."""
    out = []
    for region in regions:
        gaps = [(gap, kind) for box, kind in found if (gap := _gap(box, region["box"])) is not None]
        gap, truth = min(gaps, default=(None, None))
        block = max((b for b in blocks if b.type in ("Table", "Figure")),
                    key=lambda b: _covered(region["box"], _box(b)), default=None)
        kept = block is not None and _covered(region["box"], _box(block)) >= 0.5
        out.append(region | {
            "truth": truth if gap is not None and gap <= CAPTION_GAP else None,
            "gap": None if gap is None else round(gap, 4),
            "final": block.type.lower() if kept else "none", "confidence": block.confidence if kept else None,
            "figure_class": block.figure_class if kept else None,
        })
    return out


def summarize(rows: list[dict]) -> dict:
    labelled = [r for r in rows if r["truth"]]
    out: dict = {"labelled": len(labelled), "unlabelled": len(rows) - len(labelled)}
    for truth in ("table", "figure"):
        of = [r for r in labelled if r["truth"] == truth]
        out[truth] = {"n": len(of)} | {step: dict(Counter(r[step] for r in of)) for step in STEPS}
    # On a page without a table, a page without a figure either is not a confusion.
    wrong = [r for r in labelled if r["final"] != r["truth"] and r["final"] != "none"]
    out["final_confused"] = len(wrong)
    out["final_confused_by_confidence"] = dict(Counter(r["confidence"] for r in wrong))
    out["blocks_by_confidence"] = dict(Counter(r["confidence"] for r in labelled if r["confidence"]))
    out["grid_rule_changed"] = {
        "right": sum(r["layout"] != r["grid_rule"] == r["truth"] for r in labelled),
        "wrong": sum(r["truth"] == r["layout"] != r["grid_rule"] for r in labelled),
    }
    out["later_changed"] = {  # the caption rule, and a later pass over the page
        "right": sum(r["grid_rule"] != r["final"] == r["truth"] for r in labelled),
        "wrong": sum(r["truth"] == r["grid_rule"] != r["final"] != "none" for r in labelled),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--parse-mode", choices=("fast", "vision"), default="fast",
                        help="fast (Docling) or vision (the document VLM; needs LEXER_STUDIO_VLM_PARSER_URL)")
    args = parser.parse_args()

    import pypdfium2 as pdfium

    from lexer_studio.parse.ingest import sniff
    from lexer_studio.parse.pipeline import parse_document

    pages: dict[int, list[dict]] = {}
    record_regions(pages)
    references = args.data / "groundtruth"
    names = sorted(p.stem for p in (args.data / "pdfs").glob("*.pdf"))[: args.limit]
    rows: list[dict] = []
    for i, name in enumerate(names):
        data = (args.data / "pdfs" / f"{name}.pdf").read_bytes()
        pages.clear()
        with tempfile.TemporaryDirectory() as workdir:
            response = parse_document(data, sniff(data), Path(workdir), document_id="doc_bench", job_id="job_bench",
                                      classify_figures=True, mode=args.parse_mode)
        blocks = [b for c in response.result.chunks for b in c.blocks]
        if references.is_dir():
            markup = (references / f"{name}.html").read_text(errors="replace")
            found = [label_page(pages.get(1, []), blocks, "table" if "<table" in markup.lower() else "figure")]
        else:
            with pdfium.PdfDocument(data) as pdf:
                found = [r | {"page": page} for page, regions in sorted(pages.items())
                         for r in label_regions(regions, [b for b in blocks if b.bbox.page == page],
                                                captions(pdf[page - 1]))]
        rows += [{"name": name} | r for r in found]
        print(f"{i + 1}/{len(names)} {name[:24]} {response.status} "
              f"{sum(r['truth'] is not None and r['final'] != r['truth'] for r in found)} wrong of {len(found)}",
              flush=True)

    summary = summarize(rows)
    print(json.dumps(summary, indent=1))
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
