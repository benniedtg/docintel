"""Table extraction accuracy and speed against a labeled table set: TEDS per table, and seconds per table.

usage (from backend/):
  uv run python tools/table_bench.py DATA_DIR [--split all|dev|holdout] [--limit N] [--json OUT]
                                     [--ocr rapidocr|tesseract|auto|auto-eng] [--tessdata DIR]
                                     [--tables accurate|fast|v2] [--no-rescue] [--profile]
                                     [--threads LAYOUT,TABLES,OCR] [--ocr-scale S] [--rec-batch N]
                                     [--layout-engine torch|onnx] [--quantize-tables] [--images-after] [--why]

DATA_DIR holds pdfs/<name>.pdf and groundtruth/<name>.html: one table per PDF, and its reference as an HTML
table. A reference without a table marks a page that has none (tools/make_table_set.py writes such pages): any
table found there is a false one. Each PDF goes through the whole parse pipeline (parse_document), in this
process: models load once, on the first file, and that file's seconds are left out of the timing. The largest
table found (by cells) is compared with the reference; a PDF where none is found scores 0, and gets a cause:
no_cells (a table region whose structure was not recognized), figure (no table, but a figure) or other.

TEDS (tree edit distance similarity, Zhong et al. 2020) compares the two tables as trees, table > tr > td:
1 is identical. A cell renamed to a cell with the same spans costs the normalized edit distance of their
texts; TEDS-struct ignores the texts and scores rows, columns and spans only. th counts as td, rows without
cells are dropped, and cell text is compared with its whitespace collapsed. Scores are also reported per script
of the reference text (latin, cyrillic, cjk, other) and per confidence of the table block.

--split dev or holdout keeps one half of the set (a hash of the file name decides): try changes on dev, report
on holdout. By default the parser is measured as it is (RapidOCR, and figure regions whose text forms a table
recognized as tables: lexer_studio/parse/figures.py). Variants, for measuring only (the parser itself is unchanged):
  --ocr tesseract   Tesseract's English model in place of RapidOCR (the parser before rev 3.3)
  --ocr auto        Tesseract, detecting each page's script and reading it with that script's model (Docling's
                    automatic mode; needs the osd and script/ traineddata)
  --ocr auto-eng    the same, but pages in Latin script keep the English model
  --tessdata DIR    a tessdata directory in place of Tesseract's own
  --tables fast|v2  TableFormer FAST, or TableFormer V2, in place of TableFormer ACCURATE
  --no-rescue       figure regions stay figures (the parser before rev 3.3, with --ocr tesseract)

Speed levers, also for measuring only (SPEC §9: scanned p50 <= 5 s/page on a CPU-only worker):
  --threads L,T,O     torch threads for layout (L, also ONNX Runtime's for an ONNX layout model) and for table
                      structure (T), set before each call; ONNX Runtime threads for RapidOCR (O)
  --ocr-scale S       render pages for OCR at 72 * S dpi (Docling's default is 3, 216 dpi)
  --rec-batch N       RapidOCR recognition batch size (6 by default)
  --layout-engine onnx  the layout model's ONNX export (same weights) on ONNX Runtime, in place of PyTorch
  --quantize-tables   TableFormer's linear layers in int8 (dynamic quantization)
  --images-after      page images rendered after the conversion, not alongside it in a thread

--profile adds, per file, the seconds of each step: Docling's stage timers (page_init, ocr, layout, table_structure,
...), RapidOCR's own split of the ocr step (ocr_engine, and within it ocr_det, ocr_cls, ocr_rec; the rest of ocr is
rendering the page for it), Lexer Studio's own (prepare, and within it orientation, the model's check, and osd, Tesseract's;
sideways, adapter; images is the page-image
thread, which runs alongside the conversion), the process's CPU seconds and its peak memory. The summary gives each step's mean and median, and
the median seconds per page, which is what SPEC §9 sets. Time a CPU-only worker with the whole process pinned to its
core count (taskset -c 0-3 on Linux), so OCR subprocesses and the page-image thread compete for the same cores.

--why adds, per file, what the layout model found on each page (per label: regions and their share of the page)
and each figure region's checks against figure rescue's table rule (lexer_studio/parse/figures.py: text boxes, grid,
share of the region its text covers, prose share, ruling, and whether it passed), numbers only: to sort the tables
that were missed by cause.

LEXER_STUDIO_DEVICE picks the device (auto by default: CUDA, else CPU for tables; Docling never runs TableFormer
on MPS). --json OUT writes each table's scores, cause and seconds (and, for a table found, its rows and cells against
the reference's), keyed by file name, without any table text.
Keep data sets that are not ours outside the repo.
"""

import argparse
import hashlib
import json
import os
import resource
import statistics
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from apted import APTED, Config
from lxml import html as lxml_html
from rapidfuzz.distance import Levenshtein


@dataclass
class Node:
    tag: str
    text: str = ""
    colspan: int = 1
    rowspan: int = 1
    children: list["Node"] = field(default_factory=list)


def _span(value: str | None) -> int:
    try:
        return max(1, int(value or 1))
    except ValueError:
        return 1


def tree_from_html(markup: str) -> Node | None:
    """The first table in markup as table > tr > td, or None when there is none."""
    tables = lxml_html.fromstring(markup).xpath("//table")
    if not tables:
        return None
    root = Node("table")
    for tr in tables[0].xpath(".//tr"):
        cells = [
            Node("td", " ".join(td.text_content().split()), _span(td.get("colspan")), _span(td.get("rowspan")))
            for td in tr.xpath("./td|./th")
        ]
        if cells:
            root.children.append(Node("tr", children=cells))
    return root


def tree_from_cells(cells) -> Node:
    """A parse result's table cells (each once, at its top-left position) as table > tr > td. Grid positions no
    cell covers become empty cells, as an HTML table writes them."""
    rows = max((c.row + c.row_span for c in cells), default=0)
    cols = max((c.col + c.col_span for c in cells), default=0)
    start = {(c.row, c.col): c for c in cells}
    covered = set()
    root = Node("table")
    for r in range(rows):
        tr = Node("tr")
        for col in range(cols):
            if (r, col) in covered:
                continue
            c = start.get((r, col))
            if c is None:
                tr.children.append(Node("td"))
                continue
            tr.children.append(Node("td", " ".join(c.text.split()), c.col_span, c.row_span))
            covered.update((r + i, col + j) for i in range(c.row_span) for j in range(c.col_span))
        if tr.children:
            root.children.append(tr)
    return root


class _Cost(Config):
    def __init__(self, structure_only: bool):
        self.structure_only = structure_only

    def rename(self, a: Node, b: Node) -> float:
        if (a.tag, a.colspan, a.rowspan) != (b.tag, b.colspan, b.rowspan):
            return 1.0
        if a.tag == "td" and not self.structure_only:
            return Levenshtein.normalized_distance(a.text, b.text)
        return 0.0

    def children(self, node: Node) -> list[Node]:
        return node.children


def _size(node: Node) -> int:
    return 1 + sum(_size(c) for c in node.children)


def teds(predicted: Node, reference: Node, structure_only: bool = False) -> float:
    distance = APTED(predicted, reference, _Cost(structure_only)).compute_edit_distance()
    return 1.0 - distance / max(_size(predicted), _size(reference))


def split_of(name: str) -> str:
    return "dev" if int(hashlib.sha1(name.encode()).hexdigest(), 16) % 2 == 0 else "holdout"


def script_of(text: str) -> str:
    """latin when 90% of the letters are Latin; otherwise the most common other script."""
    counts: Counter = Counter()
    for ch in text:
        if ch.isalpha():
            word = unicodedata.name(ch, "?").split(" ")[0]
            counts["latin" if word == "LATIN" else "cyrillic" if word == "CYRILLIC" else
                   "cjk" if word in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL") else "other"] += 1
    if not counts:
        return "none"
    if counts["latin"] >= 0.9 * sum(counts.values()):
        return "latin"
    return max((k for k in counts if k != "latin"), key=counts.__getitem__)


def use_variant(ocr: str, tessdata: Path | None, tables: str, rescue: bool, rescued: list[int]) -> None:
    """Swaps the engine's converter for one with the variant's options, for this process only, and counts the
    figure regions recognized as tables in rescued[0]."""
    from functools import cache

    import docling.models.stages.ocr.tesseract_ocr_cli_model as tesseract_cli
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        TableFormerMode, TableStructureOptions, TableStructureV2Options, TesseractCliOcrOptions,
    )

    from lexer_studio.parse import engine, figures

    build = engine.converter.__wrapped__
    if tessdata:  # Docling lists the installed languages from Tesseract's own folder unless this is set
        os.environ["TESSDATA_PREFIX"] = str(tessdata)

    @cache
    def converter(full_page_ocr: bool):
        conv = build(full_page_ocr)
        options = conv.format_to_options[InputFormat.PDF].pipeline_options
        if ocr != "rapidocr":
            options.ocr_options = TesseractCliOcrOptions(
                lang=["eng"] if ocr == "tesseract" else [], mode=options.ocr_options.mode,
                path=str(tessdata) if tessdata else None,
            )
        if tables == "fast":
            options.table_structure_options = TableStructureOptions(mode=TableFormerMode.FAST)
        elif tables == "v2":
            options.table_structure_options = TableStructureV2Options()
        return conv

    engine.converter = converter
    if ocr == "auto-eng":
        to_code = tesseract_cli.osd_script_to_tesseract_code
        tesseract_cli.osd_script_to_tesseract_code = lambda script: "eng" if script == "Latin" else to_code(script)
    relabel = figures.relabel_tables

    def counted(page) -> int:
        n = relabel(page) if rescue else 0
        rescued[0] += n
        return n

    figures.relabel_tables = counted


def use_why(why: list[dict]) -> None:
    """--why: appends, per page, the layout regions by label and each figure region's checks to `why`, before
    figure rescue relabels any. Install it after use_variant."""
    from lexer_studio.parse import figures

    relabel = figures.relabel_tables

    def recorded(page) -> int:
        area = (page.size.width * page.size.height) or 1
        labels: dict[str, list] = {}
        for c in page.predictions.layout.clusters:
            n, a = labels.get(c.label.value, [0, 0.0])
            labels[c.label.value] = [n + 1, a + c.bbox.area() / area]
        regions = [
            {k: v if isinstance(v, bool | int) else round(v, 3) for k, v in checks.items()}
            | {"area": round(cluster.bbox.area() / area, 3), "confidence": round(cluster.confidence, 3),
               "table": figures.is_table(checks)}
            for cluster, _, checks in figures.figure_checks(page)
        ]
        why.append({"page": page.page_no, "labels": {k: [n, round(a, 3)] for k, (n, a) in labels.items()},
                    "figures": regions})
        return relabel(page)

    figures.relabel_tables = recorded


def use_levers(
    threads: tuple[int, int, int] | None,
    ocr_scale: float | None,
    rec_batch: int | None,
    layout_engine: str,
    quantize_tables: bool,
) -> None:
    """Swaps the engine's converter for one with these speed settings (on top of use_variant's), for this
    process only."""
    from functools import cache

    import torch
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.object_detection_engine_options import (
        OnnxRuntimeObjectDetectionEngineOptions,
    )
    from docling.datamodel.pipeline_options import (
        LayoutObjectDetectionOptions,
        RapidOcrOptions,
    )
    from docling.models.stages.layout.layout_object_detection_model import (
        LayoutObjectDetectionModel,
    )
    from docling.models.stages.table_structure.table_structure_model import (
        TableStructureModel,
    )

    from lexer_studio.parse import engine

    build = engine.converter

    @cache
    def converter(full_page_ocr: bool):
        conv = build(full_page_ocr)
        options = conv.format_to_options[InputFormat.PDF].pipeline_options
        update: dict = {"scale": ocr_scale} if ocr_scale else {}
        if isinstance(options.ocr_options, RapidOcrOptions):
            params = dict(options.ocr_options.rapidocr_params or {})
            if threads:
                params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads[2]
            if rec_batch:
                params["Rec.rec_batch_num"] = rec_batch
            update["rapidocr_params"] = params
        options.ocr_options = options.ocr_options.model_copy(update=update)
        if threads:  # Docling gives every model this count when it loads; the wrappers below then set torch's per call
            options.accelerator_options = options.accelerator_options.model_copy(update={"num_threads": threads[0]})
        if layout_engine == "onnx":
            options.layout_options = LayoutObjectDetectionOptions(
                engine_options=OnnxRuntimeObjectDetectionEngineOptions()
            )
        return conv

    engine.converter = converter

    def before(method, n_threads: int | None, quantize: bool = False):
        def wrapper(self, *a, **kw):
            if quantize and not getattr(self, "_int8", False):
                engines = torch.backends.quantized.supported_engines  # x86 or fbgemm on Intel/AMD, qnnpack on ARM
                torch.backends.quantized.engine = next(e for e in ("x86", "fbgemm", "qnnpack") if e in engines)
                torch.ao.quantization.quantize_dynamic(
                    self.tf_predictor._model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
                )
                self._int8 = True
            if n_threads:
                torch.set_num_threads(n_threads)  # process-wide: right only while stages run one after another
            return method(self, *a, **kw)

        return wrapper

    if threads:
        LayoutObjectDetectionModel.predict_layout = before(LayoutObjectDetectionModel.predict_layout, threads[0])
    if threads or quantize_tables:
        TableStructureModel.predict_tables = before(
            TableStructureModel.predict_tables, threads[1] if threads else None, quantize_tables
        )


def use_images_after() -> None:
    """Page images rendered when the result first needs them (after the conversion), not in a thread alongside it."""
    from lexer_studio.parse import render

    def result(self) -> list[tuple[float, float]]:
        if not getattr(self, "_rendered", False):
            self._rendered = True
            self.run()
        if self.error is not None:
            raise self.error
        return self.sizes

    render.PageImages.start = lambda self: None
    render.PageImages.result = result


class Profile:
    """Seconds per step of the file being parsed: timers around Lexer Studio's steps, and Docling's own stage timers."""

    def __init__(self) -> None:
        self.s: defaultdict[str, float] = defaultdict(float)

    def timed(self, key: str, fn):
        def wrapper(*a, **kw):
            started = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                self.s[key] += time.perf_counter() - started

        return wrapper


def use_profile(profile: Profile) -> None:
    """Puts timers around Lexer Studio's steps and turns on Docling's stage timers, for this process only. Install it
    after the variants and levers, so it times the steps they put in place."""
    from docling.datamodel.settings import settings as docling_settings
    from rapidocr import RapidOCR

    from lexer_studio.parse import adapter, engine, ingest, orientation, render, sideways

    docling_settings.debug.profile_pipeline_timings = True
    ingest.prepare = profile.timed("prepare", ingest.prepare)
    orientation.turn_seen = profile.timed("orientation", orientation.turn_seen)  # within prepare, on its threads
    ingest._osd_turn = profile.timed("osd", ingest._osd_turn)  # the same, for pages the model sees turned
    sideways.upright_tables = profile.timed("sideways", sideways.upright_tables)
    adapter.build_response = profile.timed("adapter", adapter.build_response)
    convert = engine.convert

    def converted(*a, **kw):
        runs = convert(*a, **kw)
        for run in runs:
            for key, item in run.result.timings.items():
                profile.s[key] += float(sum(item.times))
        return runs

    engine.convert = profile.timed("docling", converted)
    read = RapidOCR.__call__

    def ocr_call(self, *a, **kw):  # inside Docling's ocr step, which also renders the page for it
        out = read(self, *a, **kw)
        for key, seconds in zip(("ocr_det", "ocr_cls", "ocr_rec"), getattr(out, "elapse_list", None) or []):
            profile.s[key] += float(seconds or 0.0)
        return out

    RapidOCR.__call__ = profile.timed("ocr_engine", ocr_call)
    images = render.PageImages.run

    def run(self) -> None:
        wall, cpu = time.perf_counter(), time.thread_time()
        try:
            images(self)
        finally:
            profile.s["images"] += time.perf_counter() - wall
            profile.s["images_cpu"] += time.thread_time() - cpu

    render.PageImages.run = run


def _peak_rss_mb() -> float:
    """This process's peak resident memory so far (ru_maxrss is in KiB on Linux, in bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 if sys.platform.startswith("linux") else 1024 * 1024), 1)


def _table_device() -> str:
    from lexer_studio.parse import engine

    for full_page_ocr in (False, True):
        for pipeline in engine.converter(full_page_ocr).initialized_pipelines.values():
            model = pipeline.table_model
            return str(getattr(model, "device", None) or getattr(getattr(model, "tf_predictor", None), "_device", "?"))
    return "?"


def _mean(rows: list[dict], key: str) -> float:
    return round(statistics.fmean(r[key] for r in rows), 4) if rows else 0.0


def summarize(rows: list[dict]) -> dict:
    positive = [r for r in rows if "teds" in r]
    negative = [r for r in rows if "false_tables" in r]
    timed = rows[1:] or rows  # the first file loads the models
    out: dict = {
        "pages": len(rows),
        "seconds_per_page": _mean(timed, "seconds"),
        "seconds_median": round(statistics.median(r["seconds"] for r in timed), 4) if timed else 0.0,
        "pages_within_5s": sum(r["seconds"] <= 5.0 for r in timed),  # SPEC §9: scanned p50 <= 5 s/page
        "table_s_per_page": _mean(timed, "table_s"),
    }
    profiled = [r for r in timed if "profile" in r]
    if profiled:
        steps = sorted({k for r in profiled for k in r["profile"]})
        out["profile"] = {
            k: {"mean": round(statistics.fmean(r["profile"].get(k, 0.0) for r in profiled), 3),
                "median": round(statistics.median(r["profile"].get(k, 0.0) for r in profiled), 3)}
            for k in steps
        }
        out["cpu_s_per_page"] = _mean(profiled, "cpu_s")
        out["peak_rss_mb"] = max(r["rss_mb"] for r in rows if "rss_mb" in r)
    if positive:
        found = [r for r in positive if r["cause"] == "found"]
        by_script, by_confidence = defaultdict(list), defaultdict(list)
        for r in positive:
            by_script[r["script"]].append(r)
        for r in found:
            by_confidence[r["confidence"]].append(r)
        out |= {
            "tables": len(positive),
            "teds": _mean(positive, "teds"),
            "teds_median": round(statistics.median(r["teds"] for r in positive), 4),
            "teds_struct": _mean(positive, "teds_struct"),
            "found_teds": _mean(found, "teds"),
            "found_teds_struct": _mean(found, "teds_struct"),
            "causes": dict(Counter(r["cause"] for r in positive)),
            "rescued": sum(r["rescued"] for r in positive),
            "by_script": {s: {"n": len(rs), "teds": _mean(rs, "teds"), "teds_struct": _mean(rs, "teds_struct")}
                          for s, rs in sorted(by_script.items(), key=lambda kv: -len(kv[1]))},
            "found_by_confidence": {c: {"n": len(rs), "teds": _mean(rs, "teds")} for c, rs in sorted(by_confidence.items())},
        }
    if negative:
        out |= {
            "pages_without_table": len(negative),
            "pages_with_false_table": sum(r["false_tables"] > 0 for r in negative),
            "false_tables": sum(r["false_tables"] for r in negative),
            "false_rescued": sum(r["rescued"] for r in negative),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--split", choices=["all", "dev", "holdout"], default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--ocr", choices=["rapidocr", "tesseract", "auto", "auto-eng"], default="rapidocr")
    parser.add_argument("--tessdata", type=Path)
    parser.add_argument("--tables", choices=["accurate", "fast", "v2"], default="accurate")
    parser.add_argument("--no-rescue", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--threads", type=lambda s: tuple(int(x) for x in s.split(",")), metavar="LAYOUT,TABLES,OCR")
    parser.add_argument("--ocr-scale", type=float)
    parser.add_argument("--rec-batch", type=int)
    parser.add_argument("--layout-engine", choices=["torch", "onnx"], default="torch")
    parser.add_argument("--quantize-tables", action="store_true")
    parser.add_argument("--images-after", action="store_true")
    parser.add_argument("--why", action="store_true")
    parser.add_argument("--parse-mode", choices=("fast", "vision"), default="fast",
                        help="fast (Docling) or vision (the document VLM; needs LEXER_STUDIO_VLM_PARSER_URL)")
    args = parser.parse_args()
    if args.threads and (len(args.threads) != 3 or min(args.threads) < 1):
        parser.error("--threads takes three positive counts: LAYOUT,TABLES,OCR")

    from docling.models.stages.table_structure.table_structure_model import TableStructureModel
    from docling.models.stages.table_structure.table_structure_model_v2 import TableStructureModelV2

    from lexer_studio.parse.ingest import sniff
    from lexer_studio.parse.pipeline import parse_document

    rescued = [0]
    use_variant(args.ocr, args.tessdata, args.tables, not args.no_rescue, rescued)
    use_levers(args.threads, args.ocr_scale, args.rec_batch, args.layout_engine, args.quantize_tables)
    if args.images_after:
        use_images_after()
    why: list[dict] = []
    if args.why:
        use_why(why)
    profile = Profile() if args.profile else None
    if profile:
        use_profile(profile)

    table_s = [0.0]

    def timed(predict):
        def wrapper(self, *a, **kw):
            started = time.perf_counter()
            try:
                return predict(self, *a, **kw)
            finally:
                table_s[0] += time.perf_counter() - started

        return wrapper

    for model in (TableStructureModel, TableStructureModelV2):
        model.predict_tables = timed(model.predict_tables)

    names = sorted(p.stem for p in (args.data / "pdfs").glob("*.pdf"))
    names = [n for n in names if args.split == "all" or split_of(n) == args.split][: args.limit]
    out: dict[str, dict] = {}
    for i, name in enumerate(names):
        data = (args.data / "pdfs" / f"{name}.pdf").read_bytes()
        reference = tree_from_html((args.data / "groundtruth" / f"{name}.html").read_text(errors="replace"))
        table_s[0], rescued[0] = 0.0, 0
        why.clear()
        if profile:
            profile.s.clear()
        started, cpu = time.perf_counter(), time.process_time()
        with tempfile.TemporaryDirectory() as workdir:
            response = parse_document(data, sniff(data), Path(workdir), document_id="doc_bench", job_id="job_bench",
                                      mode=args.parse_mode)
        blocks = [b for c in response.result.chunks for b in c.blocks]
        table_blocks = [b for b in blocks if b.type == "Table"]
        tables = [b for b in table_blocks if b.cells]
        row = {"seconds": round(time.perf_counter() - started, 3), "table_s": round(table_s[0], 3),
               "status": response.status, "tables": len(tables), "rescued": rescued[0]}
        if profile:
            row |= {"profile": {k: round(v, 3) for k, v in sorted(profile.s.items())},
                    "cpu_s": round(time.process_time() - cpu, 3), "rss_mb": _peak_rss_mb()}
        if args.why:
            row["why"] = list(why)
        if reference is None:
            row["false_tables"] = len(table_blocks)
            shown = f"false tables={row['false_tables']}"
        else:
            row["script"] = script_of(" ".join(td.text for tr in reference.children for td in tr.children))
            if tables:
                best = max(tables, key=lambda b: len(b.cells))
                predicted = tree_from_cells(best.cells)
                row |= {"cause": "found", "teds": round(teds(predicted, reference), 4),
                        "teds_struct": round(teds(predicted, reference, structure_only=True), 4),
                        "confidence": best.confidence,
                        "rows": [len(predicted.children), len(reference.children)],  # found, reference
                        "cells": [sum(len(tr.children) for tr in t.children) for t in (predicted, reference)]}
            else:
                cause = "no_cells" if table_blocks else "figure" if any(b.type == "Figure" for b in blocks) else "other"
                row |= {"cause": cause, "teds": 0.0, "teds_struct": 0.0}
            shown = f"{row['cause']} teds={row['teds']:.3f} struct={row['teds_struct']:.3f}"
        out[name] = row
        steps = ""
        if profile:
            steps = " " + " ".join(f"{k} {profile.s[k]:.1f}" for k in ("prepare", "ocr", "layout") if k in profile.s)
        print(f"{i + 1}/{len(names)} {name[:24]} {shown} {row['seconds']:.1f}s (tables {row['table_s']:.1f}s){steps}",
              flush=True)

    variant = {"ocr": args.ocr, "tables": args.tables, "rescue_figures": not args.no_rescue, "split": args.split,
               "threads": args.threads, "ocr_scale": args.ocr_scale, "rec_batch": args.rec_batch,
               "layout_engine": args.layout_engine, "quantize_tables": args.quantize_tables,
               "images_after": args.images_after}
    summary = {"variant": variant, "table_device": _table_device()} | summarize(list(out.values()))
    print(json.dumps(summary, indent=1))
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "tables": out}, indent=1))


if __name__ == "__main__":
    main()
