"""Docling conversion: OCR mode chosen per page, plus a native-text quality gate."""

import hashlib
import logging
import re
import time
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache, partial
from io import BytesIO
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np
import rapidocr
from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend, ThreadedDoclingParsePageBackend
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.base_models import FailureCategory, InputFormat
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import (
    CodeFormulaVlmOptions,
    HeadingHierarchyOptions,
    OcrMode,
    PdfPipelineOptions,
    RapidOcrOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.datamodel.vlm_engine_options import TransformersVlmEngineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from docling_core.types.doc import BoundingBox, DocItemLabel, PictureItem
from huggingface_hub import snapshot_download
from PIL import Image

from lexer_studio import eta
from lexer_studio.config import settings
from lexer_studio.parse import figures, inline_math, ocr_gpu, rows
from lexer_studio.parse.budget import Deadline, chunk_timeout

if TYPE_CHECKING:
    from lexer_studio.parse.pool import ChunkPool

log = logging.getLogger(__name__)

# Docling grades a page's native text POOR below 0.5 (garbage glyphs, U+FFFD, /G12/G34 runs).
POOR_TEXT = 0.5

ENGINE_INFO = {"layout": "docling-layout-heron", "table": "tableformer-accurate", "ocr": "rapidocr"}

# OCR is RapidOCR's PP-OCRv6 (small), run for English. Its models ship in the rapidocr wheel, which uv.lock pins
# by hash: text detection, line direction, and a recognizer that reads English (also Chinese, Japanese and other
# Latin-script languages, but not Cyrillic or Korean). Naming the files means Docling never looks for models to
# download, and fails at startup if one is missing. The line-direction model stays off: pages reach OCR upright
# (orientation is fixed at ingest, sideways tables are re-read turned), and it turned upright lines of the scanned
# fixture upside down, which then read as noise. On a GPU, the same two models run as PyTorch weights (ocr_gpu.py).
OCR_MODELS = Path(rapidocr.__file__).parent / "models"
PDF = InputFormat.PDF
# Section header levels from the PDF's bookmarks and the headings' numbering. Docling ranks them per conversion; the
# adapter ranks them again over the whole document, with the same options, once the chunks are merged.
HEADINGS = HeadingHierarchyOptions(enabled=True)
# Display formulas are read into LaTeX from their image by CodeFormulaV2 (docling-project, CDLA-Permissive-2.0, 316M
# parameters), on Transformers: in bfloat16 on a GPU, in float32 on the CPU (a page with one formula, on a Mac's CPU:
# 5.6 s against 36.8 s in bfloat16, which it has no native support for), with Docling's image size and batch of 5
# (smaller images read worse, larger batches ran out of GPU memory: docs/symbol-benchmark.md). The weights come from
# the Hugging Face Hub at a pinned commit and are checked against their SHA256; images download them when they are
# built (gpu/parse_app.py, the Dockerfile's first parses). The characters the PDF holds stay the fallback (adapter).
FORMULA_REPO = "docling-project/CodeFormulaV2"
FORMULA_REVISION = "ecedbe111d15c2dc60bfd4a823cbe80127b58af4"
FORMULA_SHA256 = "4b04e77af34c4e682a7ab1617628340d658f3c3dcd12456dd2a7fff805cf79d2"  # model.safetensors

Stage = Literal["primary", "ocr_fallback"]

# What each kind of pass is shown as while it runs (jobs.stage).
STAGES = {"primary": "reading", "ocr_fallback": "ocr"}


@dataclass
class Run:
    """One conversion of pages first..last (source page numbers), table structure included: a chunk of a pass."""

    result: ConversionResult
    stage: Stage
    full_page_ocr: bool
    first: int
    last: int
    timeout_s: float
    elapsed_s: float
    # Per table (self_ref): the share of its text read in reading order and direction (sideways.upright_tables)
    table_checks: dict[str, float] = field(default_factory=dict)
    tables_turned: int = 0  # tables recognized again turned, and tables whose cell text was rebuilt (sideways.py)
    table_text_rebuilt: int = 0
    # Per page: the regions the layout model saw as a title, with its score, before Docling renamed them (_Pipeline)
    titles: dict[int, list[tuple[BoundingBox, float]]] = field(default_factory=dict)
    figure_regions: dict[str, PictureItem | None] = field(default_factory=dict)

    @property
    def pages(self) -> range:
        return range(self.first, self.last + 1)

    @property
    def timed_out(self) -> bool:
        return any(e.category == FailureCategory.TIMEOUT for e in self.result.errors)


# Text cells with the same text whose edges are all this close (points) are one string drawn twice.
OVERPRINT_PT = 1.0


def _without_overprints(cells: list) -> list:
    """Keep one of each string drawn more than once at the same place.

    Some publishing tools draw text twice, exactly on top of itself (31% of the text lines in one annual
    report). It looks like one line, but Docling would read both and repeat every such heading and label.
    """
    kept, placed = [], defaultdict(list)
    for cell in cells:
        box = cell.rect.to_bounding_box()
        if any(
            max(abs(box.l - b.l), abs(box.t - b.t), abs(box.r - b.r), abs(box.b - b.b)) <= OVERPRINT_PT
            for b in placed[cell.text]
        ):
            continue
        placed[cell.text].append(box)
        kept.append(cell)
    return kept


# Dot leaders: the dots between a contents entry and its page number. Some fonts draw them as glyphs with no
# Unicode mapping, which read as U+FFFD (sometimes after a control character).
_LEADER = r"[\ufffd.·…‥․∙⋯\x00-\x08\x0b\x0c\x0e-\x1f]"
_LEADERS = re.compile(rf"(?:{_LEADER}\s*){{3,}}")
# A line of a table of contents: its entry, three or more leader characters, and a page number (Arabic or Roman).
_CONTENTS_LINE = re.compile(rf"^(?P<entry>.*?\S)\s*(?:{_LEADER}\s*){{3,}}(?P<page>\d+|[ivxlcdm]+)$", re.IGNORECASE)


def _without_leaders(parsed_page) -> bool:
    """Remove dot leaders from the lines of a table of contents, and from those lines' words. Returns whether any
    were removed.

    Only lines shaped like a contents entry are touched: elsewhere a run of U+FFFD is text the PDF cannot map, and
    must keep the page graded POOR so that it is read with OCR.
    """
    lines = []
    for cell in parsed_page.textline_cells:
        match = _CONTENTS_LINE.match(cell.text.strip())
        if match:
            cell.text = f"{match['entry']} {match['page']}"
            lines.append(cell.rect.to_bounding_box())
    if not lines:
        return False
    words = []
    for word in parsed_page.word_cells:
        box = word.rect.to_bounding_box()
        x, y = (box.l + box.r) / 2, (box.t + box.b) / 2
        if any(min(line.l, line.r) <= x <= max(line.l, line.r) and min(line.t, line.b) <= y <= max(line.t, line.b)
               for line in lines):
            word.text = _LEADERS.sub("", word.text).strip()  # leaders run into the page number: "....237"
            if not word.text:
                continue
        words.append(word)
    parsed_page.word_cells = words
    return True


class _CleanPageText:
    """Wraps Docling's page preprocessing. The parsed page it stores is the page backend's cached one, which
    layout, OCR, TableFormer and heading inference all read, so removing overprints and dot leaders here fixes
    them all."""

    def __init__(self, model):
        self.model = model

    def __call__(self, conv_res: ConversionResult, page_batch):
        for page in self.model(conv_res, page_batch):
            if page.parsed_page is not None:
                page.parsed_page.textline_cells = _without_overprints(page.parsed_page.textline_cells)
                page.parsed_page.word_cells = _without_overprints(page.parsed_page.word_cells)
                if _without_leaders(page.parsed_page):
                    # Grade the page again, as Docling's preprocessing did (the 10th percentile of its lines'
                    # scores): leaders read as U+FFFD would have graded it POOR and sent it to full-page OCR.
                    scores = [self.model.rate_text_quality(c.text) for c in page.cells]
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
                        conv_res.confidence.pages[page.page_no].parse_score = float(np.nanquantile(scores, q=0.10))
            yield page


# A text line with at least this share of its height inside a table's box is part of the table.
TABLE_LINE_INSIDE = 0.5
# ...and at least this share of its width.
TABLE_LINE_WITHIN = 0.9
TABLE_LABELS = (DocItemLabel.TABLE, DocItemLabel.DOCUMENT_INDEX)


def _clipped(line: BoundingBox, table: BoundingBox) -> bool:
    """The table's box cuts through this line: at least half of it is inside, and it lies within the table's width."""
    height = line.b - line.t
    width = line.r - line.l
    inside_y = min(line.b, table.b) - max(line.t, table.t)
    inside_x = min(line.r, table.r) - max(line.l, table.l)
    return height > 0 and width > 0 and inside_y >= TABLE_LINE_INSIDE * height and inside_x >= TABLE_LINE_WITHIN * width


def _grow_tables(page) -> None:
    """Grow each table's box to cover the text lines it cuts through. A text region whose lines are all such lines
    joins the table."""
    clusters = page.predictions.layout.clusters
    height = page.size.height
    joined: set[int] = set()
    for table in (c for c in clusters if c.label in TABLE_LABELS):
        box = table.bbox.to_top_left_origin(height)
        boxes = [box] + [b for c in table.cells if _clipped(b := c.rect.to_bounding_box().to_top_left_origin(height), box)]
        for other in clusters:
            if other.label != DocItemLabel.TEXT or other.id in joined or not other.cells:
                continue
            lines = [c.rect.to_bounding_box().to_top_left_origin(height) for c in other.cells]
            if all(_clipped(line, box) for line in lines):
                boxes += lines
                table.cells = table.cells + other.cells
                joined.add(other.id)
        table.bbox = BoundingBox.enclosing_bbox(boxes)
    page.predictions.layout.clusters = [c for c in clusters if c.id not in joined]


class _WholeTableLines:
    """Wraps Docling's layout postprocessing. The layout model's box for a table sometimes ends inside its last (or
    first) line: TableFormer then reads only what is inside the box, so that row is missing from the table and its
    text becomes a block of its own, or is lost when the page is OCR'd. Tables are grown to whole lines here, before
    TableFormer runs. First, figure regions whose text forms a table become tables (figures.relabel_tables). Before
    any of that, it records the regions the layout model calls titles (_Pipeline.titles)."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, conv_res: ConversionResult, page_batch):
        pages = list(page_batch)
        for page in pages:  # Docling renames titles section headers in postprocessing; their scores are kept here
            if page.predictions.layout is not None:
                _Pipeline.titles[page.page_no] = [
                    (c.bbox.to_top_left_origin(page.size.height), c.confidence)
                    for c in page.predictions.layout.clusters
                    if c.label == DocItemLabel.TITLE
                ]
        for page in self.model(conv_res, pages):  # in order: Docling matches a stage's output to its input by position
            if page.predictions.layout is not None:
                if relabelled := figures.relabel_tables(page):
                    log.info("Page %d: %d figure regions recognized as tables", page.page_no, relabelled)
                _grow_tables(page)
            yield page


class _TablesInParallel:
    """Wraps Docling's table structure model: the pages of a batch get their table structure on
    settings.table_threads threads at once. TableFormer reads one table at a time, decoding it step by step,
    and leaves much of the CPU idle. Then rows TableFormer merged are split along their text lines (rows.py)."""

    def __init__(self, model, threads: int):
        self.model = model
        self.pool = ThreadPoolExecutor(threads, thread_name_prefix="tables") if threads > 1 else None

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, conv_res: ConversionResult, page_batch):
        for page in self._predicted(conv_res, page_batch):
            if page.predictions.tablestructure is not None:
                for table in page.predictions.tablestructure.table_map.values():
                    if split := rows.split_collapsed(table, page.size.height):
                        log.info("Page %d: %d merged table rows split along their lines", page.page_no, split)
            yield page

    def _predicted(self, conv_res: ConversionResult, page_batch):
        pages = list(page_batch)
        if self.pool is None or len(pages) < 2 or not self.model.enabled:
            yield from self.model(conv_res, pages)
            return
        # map keeps the input order: Docling matches a stage's output to its input by position
        for done in self.pool.map(lambda page: list(self.model(conv_res, [page])), pages):
            yield from done


class _PdfBackend(ThreadedDoclingParseDocumentBackend):
    """Use PDFium model images when pages contain visible PDF text.

    Docling-Parse can draw non-embedded fonts with different faces on each host.
    PDFium provides standard PDF font substitutes. Pages without visible PDF text
    keep their existing OCR input. Docling also needs its native render enabled
    to compute the shapes used by OCR.
    """

    def __init__(self, in_doc: InputDocument, path_or_stream: Path | BytesIO, options: PdfBackendOptions | None = None):
        render_source = BytesIO(path_or_stream.getbuffer()) if isinstance(path_or_stream, BytesIO) else path_or_stream
        self._renderer = PyPdfiumDocumentBackend(in_doc, render_source, options)
        try:
            super().__init__(in_doc, path_or_stream, options)
        except BaseException:
            self._renderer.unload()
            raise

    def iter_pages(self) -> Iterator[ThreadedDoclingParsePageBackend]:
        for page in super().iter_pages():
            if page.get_visible_text_cells():
                page.get_page_image = partial(self._render, page.page_no)
            yield page

    def _render(self, page_no: int, scale: float = 1, cropbox: BoundingBox | None = None) -> Image.Image:
        page = self._renderer.load_page(page_no - 1)
        try:
            return page.get_page_image(scale, cropbox).convert("RGB")
        finally:
            page.unload()

    def unload(self) -> None:
        try:
            super().unload()
        finally:
            self._renderer.unload()


class _Pipeline(StandardPdfPipeline):
    """The standard PDF pipeline, with its document timeout set per conversion, overprinted text and dot leaders
    removed, tables the layout model calls figures recovered, and table boxes grown to whole lines.

    Docling caches pipelines by their options, so a different timeout on the converter's options would
    load another copy of every model. This pipeline keeps its own copy of the options and takes the
    timeout from `timeout_s` when a conversion starts. One conversion at a time per process.
    """

    timeout_s: float | None = None
    # Filled per conversion: page -> (box, score) of each region the layout model called a title. Docling renames
    # them all section headers; the adapter picks the document's title from these scores.
    titles: ClassVar[dict[int, list[tuple[BoundingBox, float]]]] = {}

    def __init__(self, pipeline_options: PdfPipelineOptions):
        super().__init__(pipeline_options.model_copy())
        self.preprocessing_model = _CleanPageText(self.preprocessing_model)
        self.layout_postprocessing_model = _WholeTableLines(self.layout_postprocessing_model)
        self.table_model = _TablesInParallel(self.table_model, settings.table_threads)
        if pipeline_options.ocr_options.backend == "torch":
            ocr_gpu.pick_on_gpu(self.ocr_model.reader)
        # The formula model loads at its first formula; loaded here, it is in the GPU service's warm-up, and so in
        # its snapshot. Docling's internals as of 2.142: the first enrichment model is the code and formula one.
        _check_formula_weights()
        self.enrichment_pipe[0].engine.initialize()

    def _build_document(self, conv_res: ConversionResult) -> ConversionResult:
        self.pipeline_options.document_timeout = _Pipeline.timeout_s
        _Pipeline.titles = {}
        return super()._build_document(conv_res)

    def _enrich_document(self, conv_res: ConversionResult) -> ConversionResult:
        # A formula batch needs GPU memory at once (the model's processor scales each formula's image to 2048 pixels
        # and cuts it into up to 17 tiles, all through its image encoder together), and each process keeps what its
        # page models and formula batches reserved: given back before and after, the processes sharing the GPU can
        # use it. Batches of 8 and 16 ran four processes out of a 24 GB GPU; Docling's 5 did not
        # (docs/symbol-benchmark.md).
        ocr_gpu.release()
        try:
            return super()._enrich_document(conv_res)
        finally:
            ocr_gpu.release()


@cache
def _check_formula_weights() -> None:
    path = Path(snapshot_download(FORMULA_REPO, revision=FORMULA_REVISION)) / "model.safetensors"
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    if digest.hexdigest() != FORMULA_SHA256:
        raise RuntimeError(f"{FORMULA_REPO} does not match its SHA256")


def _formula_options() -> CodeFormulaVlmOptions:
    dtype = "bfloat16" if ocr_gpu.available() else "float32"
    options = CodeFormulaVlmOptions.from_preset("codeformulav2",
                                                engine_options=TransformersVlmEngineOptions(torch_dtype=dtype))
    options.model_spec = options.model_spec.model_copy(update={"revision": FORMULA_REVISION})
    return options


def _ocr_models() -> dict[str, str]:
    """The same OCR models on either engine: PyTorch on a GPU (ocr_gpu.py), ONNX Runtime on the CPU otherwise."""
    if ocr_gpu.available():
        return {"backend": "torch", "det_model_path": str(ocr_gpu.DET), "rec_model_path": str(ocr_gpu.REC),
                "rec_keys_path": str(ocr_gpu.KEYS)}
    return {
        "det_model_path": str(OCR_MODELS / "PP-OCRv6_det_small.onnx"),
        "cls_model_path": str(OCR_MODELS / "ch_ppocr_mobile_v2.0_cls_mobile.onnx"),
        "rec_model_path": str(OCR_MODELS / "PP-OCRv6_rec_small.onnx"),
    }


@cache
def converter(full_page_ocr: bool) -> DocumentConverter:
    """full_page_ocr: OCR the whole page and ignore native text. Otherwise OCR only regions without native text."""
    options = PdfPipelineOptions(
        do_ocr=True,
        ocr_options=RapidOcrOptions(
            lang=["en"],
            mode=OcrMode.FULL_PAGE if full_page_ocr else OcrMode.DEFAULT,
            use_cls=False,
            **_ocr_models(),
        ),
        do_table_structure=True,
        table_structure_options=TableStructureOptions(mode=TableFormerMode.ACCURATE),
        heading_hierarchy_options=HEADINGS,
        do_formula_enrichment=True,
        code_formula_options=_formula_options(),
        accelerator_options=AcceleratorOptions(device=settings.device, num_threads=settings.worker_threads),
    )
    return DocumentConverter(format_options={PDF: PdfFormatOption(backend=_PdfBackend, pipeline_cls=_Pipeline, pipeline_options=options)})


def devices() -> dict[str, dict[str, str]]:
    def device(model, attr: str) -> str:
        # Docling has no public device API; these are its internals as of 2.142 (hence the fallback).
        return str(getattr(getattr(model, attr, None), "_device", "unknown"))

    out = {}
    for full_page_ocr in (False, True):
        pipeline = converter(full_page_ocr)._get_pipeline(PDF)
        out["full_page_ocr" if full_page_ocr else "default"] = {
            "layout": device(pipeline.layout_model, "engine"),
            "table_structure": device(pipeline.table_model, "tf_predictor"),
            # On the CPU, OCR runs on ONNX Runtime; the package installed is CPU-only.
            "ocr": ocr_gpu.device(pipeline.ocr_model.reader) if ocr_gpu.available() else "cpu (onnxruntime)",
        }
    return out


def _ranges(pages: list[int]) -> list[tuple[int, int]]:
    """[1, 2, 3, 7] -> [(1, 3), (7, 7)]"""
    out: list[tuple[int, int]] = []
    for p in sorted(pages):
        if out and p == out[-1][1] + 1:
            out[-1] = (out[-1][0], p)
        else:
            out.append((p, p))
    return out



def convert_pages(
    pdf_path: Path, first: int | None, last: int | None, full_page_ocr: bool, timeout_s: float | None
) -> tuple[ConversionResult, dict[int, list[tuple[BoundingBox, float]]]]:
    """One Docling conversion in this process: pages first..last (every page when None), with table structure, within
    timeout_s (None: no limit). Returns the result and the regions the layout model called titles (_Pipeline.titles)."""
    _Pipeline.timeout_s = timeout_s
    pages = {} if first is None else {"page_range": (first, last)}
    result = converter(full_page_ocr).convert(pdf_path, raises_on_error=False, **pages)
    return result, _Pipeline.titles


Chunk = tuple[int, int, Stage, bool]  # first, last, stage, full_page_ocr


def convert(
    pdf_path: Path,
    native_text: list[bool],
    deadline: Deadline,
    on_progress: Callable[[str, list[tuple[str, int]]], None] | None = None,
    pool: "ChunkPool | None" = None,
) -> list[Run]:
    """Convert every page with its table structure, in chunks of at most settings.chunk_pages; returns the chunks
    in order. A later chunk's completed pages replace earlier ones.

    Pages with native text keep it (OCR only fills image regions); image-only pages get full-page OCR. Pages whose
    native text Docling grades POOR are converted again with full-page OCR (stage "ocr_fallback").
    A chunk runs under a guard (budget.chunk_timeout), not a share of a budget. If it runs past it, Docling stops
    it, and its unfinished pages are converted again in halves, down to single pages: a slow chunk costs time, not
    pages. Only a page that does not finish on its own fails (timeout). With a pool, a round's chunks are converted
    side by side in its processes; without one, in turn in this process. Before each round (each chunk, without a
    pool), `on_progress` gets the stage and the work left (eta.py).
    """
    planned: list[Chunk] = []
    page = 1
    for has_text, group in groupby(native_text):
        n = len(list(group))
        planned += [(first, last, "primary", not has_text) for first, last in _chunks(page, page + n - 1)]
        page += n
    runs = _convert_chunks(pdf_path, planned, deadline, on_progress, pool, len(native_text))

    poor = {p for r in runs if not r.full_page_ocr for p, s in r.result.confidence.pages.items() if s.parse_score < POOR_TEXT}
    planned = []
    for first, last in _ranges(sorted(poor)):
        log.info("Native text unusable on pages %d-%d; re-running with full-page OCR", first, last)
        planned += [(a, b, "ocr_fallback", True) for a, b in _chunks(first, last)]
    return runs + _convert_chunks(pdf_path, planned, deadline, on_progress, pool, len(native_text))


def _chunks(first: int, last: int) -> list[tuple[int, int]]:
    """first..last cut into the fewest ranges of at most settings.chunk_pages pages, of near-equal size."""
    n = last - first + 1
    count = -(-n // settings.chunk_pages)
    out, start = [], first
    for i in range(count):
        size = n // count + (i < n % count)
        out.append((start, start + size - 1))
        start += size
    return out


def _convert_chunks(
    pdf_path: Path,
    planned: list[Chunk],
    deadline: Deadline,
    on_progress: Callable[[str, list[tuple[str, int]]], None] | None,
    pool: "ChunkPool | None",
    n_pages: int,
) -> list[Run]:
    """The planned chunks, then, round after round, the halves of any that their guard stopped."""
    runs: list[Run] = []
    while planned:
        if pool is None:
            done = []
            for i, chunk in enumerate(planned):
                _report(on_progress, planned[i:], n_pages)
                done.append(_convert_here(pdf_path, chunk, deadline))
        else:
            _report(on_progress, planned, n_pages)
            done = _convert_in(pool, pdf_path, planned, deadline)
        runs += done
        planned = [half for run in done for half in _halves(run, deadline)]
    return runs


def _convert_here(pdf_path: Path, chunk: Chunk, deadline: Deadline) -> Run:
    first, last, stage, full_page_ocr = chunk
    timeout = chunk_timeout(last - first + 1, deadline)
    started = time.monotonic()
    result, titles = convert_pages(pdf_path, first, last, full_page_ocr, timeout)
    run = Run(result, stage, full_page_ocr, first, last, timeout, time.monotonic() - started, titles=titles)
    check_tables(run, pdf_path, deadline)
    return run


def check_tables(run: Run, pdf_path: Path, deadline: Deadline) -> None:
    """A chunk's tables put upright and scored (sideways.upright_tables), right after its conversion, in the process
    that converted it. Then write inline math as LaTeX, after the check has compared and repaired the raw cell text."""
    from lexer_studio.parse import sideways  # it imports this module

    run.tables_turned, run.table_text_rebuilt = sideways.upright_tables([run], pdf_path, deadline)
    if not run.full_page_ocr and run.result.document is not None:
        try:
            inline_math.rewrite(run.result, pdf_path)
        except Exception as e:  # noqa: BLE001 (the message could quote the page)
            log.warning("Inline math not rewritten on pages %s-%s: %s", run.first, run.last, type(e).__name__)


def _convert_in(pool: "ChunkPool", pdf_path: Path, planned: list[Chunk], deadline: Deadline) -> list[Run]:
    """The chunks side by side in the pool's processes, each timed there: waiting for a free process doesn't count
    against its guard. Each process checks its chunk's tables too, within what is left of the job's cap."""
    timeouts = [chunk_timeout(last - first + 1, deadline) for first, last, _, _ in planned]
    futures = [pool.submit(pdf_path, first, last, ocr, t, deadline.remaining())
               for (first, last, _, ocr), t in zip(planned, timeouts)]
    runs = []
    for (first, last, stage, ocr), timeout, future in zip(planned, timeouts, futures):
        result, titles, elapsed, checks, (turned, rebuilt) = future.result()
        runs.append(Run(result, stage, ocr, first, last, timeout, elapsed, table_checks=checks, titles=titles,
                        tables_turned=turned, table_text_rebuilt=rebuilt))
    return runs


def _halves(run: Run, deadline: Deadline) -> list[Chunk]:
    """The pages a chunk left unfinished when its guard stopped it, to convert again: each range of them in two
    halves, a single page alone. None from a single-page chunk (that page fails on its own), and none once the
    job's cap is spent."""
    if not run.timed_out or run.first == run.last or deadline.remaining() <= 0:
        return []
    done = {p.page_no for p in run.result.pages}
    out: list[Chunk] = []
    for first, last in _ranges([p for p in run.pages if p not in done]):
        half = (last - first + 1) // 2
        parts = [(first, last)] if half == 0 else [(first, first + half - 1), (first + half, last)]
        out += [(a, b, run.stage, run.full_page_ocr) for a, b in parts]
    return out


def _report(
    on_progress: Callable[[str, list[tuple[str, int]]], None] | None, planned: list[Chunk], n_pages: int
) -> None:
    if on_progress is not None and planned:
        work = [(eta.kind(stage, ocr), last - first + 1) for first, last, stage, ocr in planned]
        on_progress(STAGES[planned[0][2]], [*work, ("finish", n_pages)])
