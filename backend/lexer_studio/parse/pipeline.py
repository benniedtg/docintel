import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from docling.utils.pdf_outline import extract_outline_from_pdfium

from lexer_studio import eta
from lexer_studio.config import settings
from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.parse import adapter, engine, ingest
from lexer_studio.parse.budget import Deadline
from lexer_studio.parse.render import PageImages
from lexer_studio.schema import ParseResponse, PassInfo, Processing, SpreadsheetConfig
from lexer_studio.sheets.reader import WorkbookReader
from lexer_studio.sheets.source import SheetFile

if TYPE_CHECKING:
    from lexer_studio.parse.fanout import FanOut
    from lexer_studio.parse.pool import ChunkPool


def parse_document(
    data: bytes,
    content_type: str,
    workdir: Path,
    *,
    document_id: str,
    job_id: str,
    deadline_for: Callable[[int], Deadline] | None = None,
    on_progress: Callable[[str, list[tuple[str, int]]], None] | None = None,
    pool: "ChunkPool | FanOut | None" = None,
    recipe: bool = False,
    classify_figures: bool = False,
    mode: str = "standard",
    spreadsheet: SpreadsheetConfig | None = None,
) -> ParseResponse:
    """Ingest -> split spreads -> orient -> deskew -> Docling (+ quality gate) -> ParseResponse, rendering page images
    alongside.

    Writes workdir/normalized.pdf and workdir/pages/<n>.webp; with recipe, also how to make normalized.pdf again from
    the upload (ingest.RECIPE, and ingest.STRAIGHTENED/<page index>.pdf for its straightened pages; ingest.rebuild),
    which the GPU service sends back instead of it. Raises ProcessingError for document-level failures; page-level
    failures come back as a "partial" response.
    Every stage shares one deadline, the job's cap: deadline_for(page_count), by default a fresh one (budget.py).
    on_progress gets each stage as it starts, with the work left (eta.py). With a pool, its processes convert the
    chunks (engine.convert) and check their tables (sideways.py), and read every page's orientation and a scan's
    skew first (ingest.prepare); otherwise this process does.
    mode: "standard" (this pipeline), "fast" (rules over the PDF's own characters: fastmode/parser.py) or "agentic" (a
    document VLM reads the pages: vlmparse/pipeline.py). A spreadsheet is read the same way in the last two, by
    sheets/reader.py with the `spreadsheet` switches, and writes no files.
    """
    if content_type in SheetFile.TYPES:
        if mode == "fast":
            raise ProcessingError(ErrorCode.UNSUPPORTED_TYPE, SheetFile.NOT_FAST)
        return WorkbookReader(
            spreadsheet or SpreadsheetConfig(), mode=mode, document_id=document_id, job_id=job_id
        ).parse(data, content_type, deadline_for=deadline_for, on_progress=on_progress)
    if mode == "fast":
        from lexer_studio.fastmode.parser import FastParser

        return FastParser(workdir, document_id=document_id, job_id=job_id).parse(
            data, content_type, deadline_for=deadline_for, on_progress=on_progress
        )
    if mode == "agentic":
        from lexer_studio.vlmparse.pipeline import parse_document_vlm

        return parse_document_vlm(
            data, content_type, workdir, document_id=document_id, job_id=job_id, deadline_for=deadline_for,
            on_progress=on_progress, pool=pool, recipe=recipe, classify_figures=classify_figures,
        )
    started = time.monotonic()
    pdf = ingest.open_pdf(ingest.to_pdf(data, content_type))
    images: PageImages | None = None
    try:
        if len(pdf) > settings.max_pages:
            raise ProcessingError(
                ErrorCode.TOO_MANY_PAGES, f"The document has {len(pdf)} pages; the limit is {settings.max_pages}."
            )
        # Spreads are cut before the deadline is set: it records the page count. Only pages with upright text at
        # /Rotate 0 are cut, so orientation leaves them as they are.
        pdf, source_pages = ingest.split_spreads(pdf)
        deadline = deadline_for(len(pdf)) if deadline_for else Deadline(len(pdf), started)
        deadline.check("starting")  # a recovery attempt may inherit a spent cap
        if on_progress:
            on_progress("preparing", eta.initial_work(len(pdf), content_type != ingest.PDF))
        prepared = ingest.prepare(pdf, pool)
        native_text = prepared.native
        normalized = workdir / "normalized.pdf"
        workdir.mkdir(parents=True, exist_ok=True)
        pdf.save(normalized)
        if recipe:
            (workdir / ingest.RECIPE).write_text(json.dumps(ingest.recipe(pdf, source_pages)))
            for k, page in prepared.straightened.items():
                (workdir / ingest.STRAIGHTENED).mkdir(exist_ok=True)
                (workdir / ingest.STRAIGHTENED / f"{k}.pdf").write_bytes(page)
        outline = extract_outline_from_pdfium(pdf)  # bookmarks, for heading levels (adapter._heading_levels)
        rotations = [page.get_rotation() for page in pdf]
        images = PageImages(pdf, workdir / "pages", settings.render_scale)  # from here on, only it uses pdf
        images.start()
        preparation_s = deadline.elapsed()
        deadline.check("preparing pages (orient, deskew)")

        runs = engine.convert(normalized, native_text, deadline, on_progress, pool)
        if on_progress:
            on_progress("finishing", [("finish", len(native_text))])
        tables_turned = sum(r.tables_turned for r in runs)  # each chunk's tables checked where it was converted
        table_text_rebuilt = sum(r.table_text_rebuilt for r in runs)
        sizes = images.result()
        if classify_figures:
            from lexer_studio.parse.figure_classifier import enrich

            deadline.check("classifying figures")
            enrich(runs, normalized, len(sizes))
        out = adapter.build_response(
            runs, sizes, rotations, document_id=document_id, job_id=job_id,
            duration=time.monotonic() - started, phase="final", source_pages=source_pages, outline=outline,
        )
        timed_out = next((r for r in runs if r.timed_out), None)
        out.processing = Processing(
            mode="standard",
            budget_s=deadline.budget_s,
            page_count=deadline.pages,
            elapsed_s=round(deadline.elapsed(), 2),
            preparation_s=round(preparation_s, 2),
            tables_turned=tables_turned,
            table_text_rebuilt=table_text_rebuilt,
            spreads_split=len(source_pages) - len(set(source_pages)),
            passes=[
                PassInfo(
                    stage=r.stage,
                    pages=[r.first, r.last],
                    full_page_ocr=r.full_page_ocr,
                    timeout_s=round(r.timeout_s, 2),
                    elapsed_s=round(r.elapsed_s, 2),
                    completed_pages=len(r.result.pages),
                    timed_out=r.timed_out,
                )
                for r in runs
            ],
            timeout_stage=f"{timed_out.stage} pages {timed_out.first}-{timed_out.last}" if timed_out else None,
        )
        return out
    finally:
        if images is not None and images.is_alive():
            images.join()  # it still reads pdf
        pdf.close()
