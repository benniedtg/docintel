import time
from collections.abc import Callable
from pathlib import Path

from docintel import eta
from docintel.config import settings
from docintel.errors import ErrorCode, ProcessingError
from docintel.parse import adapter, engine, ingest, sideways
from docintel.parse.budget import Deadline
from docintel.parse.render import PageImages
from docintel.schema import ParseResponse, PassInfo, Processing


def parse_document(
    data: bytes,
    content_type: str,
    workdir: Path,
    *,
    document_id: str,
    job_id: str,
    deadline_for: Callable[[int], Deadline] | None = None,
    on_preliminary: Callable[[ParseResponse], None] | None = None,
    on_progress: Callable[[str, list[tuple[str, int]]], None] | None = None,
) -> ParseResponse:
    """Ingest -> split spreads -> orient -> deskew -> Docling (+ quality gate) -> ParseResponse, rendering page images
    alongside.

    Writes workdir/normalized.pdf and workdir/pages/<n>.webp. Raises ProcessingError for
    document-level failures; page-level failures come back as a "partial" response.
    Every stage shares one deadline: deadline_for(page_count), by default a fresh budget (budget.py).
    When text comes first (engine.convert), on_preliminary gets a "preliminary" response, with page images
    written, while table structure is still being recognized. on_progress gets each stage as it starts, with the
    work left (eta.py).
    """
    started = time.monotonic()
    pdf = ingest.open_pdf(ingest.to_pdf(data, content_type))
    images: PageImages | None = None
    try:
        if len(pdf) > settings.max_pages:
            raise ProcessingError(
                ErrorCode.TOO_MANY_PAGES, f"The document has {len(pdf)} pages; the limit is {settings.max_pages}."
            )
        # Spreads are cut before the deadline is set: the job's budget comes from its page count. Only pages with
        # upright text at /Rotate 0 are cut, so orientation leaves them as they are.
        pdf, source_pages = ingest.split_spreads(pdf)
        deadline = deadline_for(len(pdf)) if deadline_for else Deadline(len(pdf), started)
        deadline.check("starting")  # a recovery attempt may inherit a spent budget
        if on_progress:
            on_progress("preparing", eta.initial_work(len(pdf), content_type != ingest.PDF))
        native_text = ingest.orient_pages(pdf)
        ingest.deskew_pages(pdf, native_text)
        normalized = workdir / "normalized.pdf"
        workdir.mkdir(parents=True, exist_ok=True)
        pdf.save(normalized)
        rotations = [page.get_rotation() for page in pdf]
        images = PageImages(pdf, workdir / "pages", settings.render_scale)  # from here on, only it uses pdf
        images.start()
        preparation_s = deadline.elapsed()
        deadline.check("preparing pages (orient, deskew)")

        preliminary_s: float | None = None
        tables_turned = table_text_rebuilt = 0

        def response(runs: list[engine.Run], phase: str) -> ParseResponse:
            sizes = images.result()
            out = adapter.build_response(
                runs, sizes, rotations, document_id=document_id, job_id=job_id,
                duration=time.monotonic() - started, phase=phase, source_pages=source_pages,
            )
            timed_out = next((r for r in runs if r.timed_out), None)
            out.processing = Processing(
                budget_s=deadline.budget_s,
                page_count=deadline.pages,
                elapsed_s=round(deadline.elapsed(), 2),
                preparation_s=round(preparation_s, 2),
                preliminary_s=preliminary_s,
                tables_turned=tables_turned,
                table_text_rebuilt=table_text_rebuilt,
                spreads_split=len(source_pages) - len(set(source_pages)),
                passes=[
                    PassInfo(
                        stage=r.stage,
                        pages=[r.first, r.last],
                        full_page_ocr=r.full_page_ocr,
                        tables=r.tables,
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

        def on_text(runs: list[engine.Run]) -> None:
            nonlocal preliminary_s
            preliminary = response(runs, "preliminary")
            preliminary_s = preliminary.processing.preliminary_s = round(deadline.elapsed(), 2)
            on_preliminary(preliminary)

        runs = engine.convert(normalized, native_text, deadline, on_text if on_preliminary else None, on_progress)
        if on_progress:
            on_progress("finishing", [("finish", len(native_text))])
        tables_turned, table_text_rebuilt = sideways.upright_tables(runs, normalized, deadline)
        return response(runs, "final")
    finally:
        if images is not None and images.is_alive():
            images.join()  # it still reads pdf
        pdf.close()
