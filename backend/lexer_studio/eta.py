"""Estimated time left for parse jobs.

The work left is a list of (kind, pages): the kinds of pass the parse is made of, each with its own seconds per
page. The rates come from this deployment's recently finished jobs (each job's stats record its preparation and
every pass: pages and seconds), so they follow the host the workers run on; defaults stand in until there is
history. A running job's converter reports the work left at each stage, and the worker stores the estimate
(jobs.eta_at). A queued job's estimate is computed when it is read: the work of the jobs ahead of it, then its
own from its page count.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from lexer_studio.config import settings
from lexer_studio.db import Document, Job
from lexer_studio.schema import EnhanceConfig, ParseConfig
from lexer_studio.sheets.source import SheetFile

# Seconds per page of each kind of work, until this deployment has history: "prep" orientation and deskew; "page" a
# page with native text, read with its tables; "scan" an image-only page (full-page OCR and tables); "ocr" a page
# re-read with full-page OCR because its text was unusable; "vlm" the enhancement pass; "agentic" a page read by the
# document VLM in agentic mode (measured 0.57 pages a second with four in flight); "text" a page read by rules in fast
# mode, with its picture; "sheet" a sheet of an Excel or CSV file; "finish" assembling and publishing the result.
DEFAULT_S_PER_PAGE = {
    "prep": 0.5, "page": 4.0, "scan": 8.0, "ocr": 8.0, "vlm": 5.0, "agentic": 1.75, "text": 0.1, "sheet": 0.5,
    "finish": 0.1,
}
RECENT_JOBS = 50
MIN_PAGES = 5  # pages of history a rate needs before it replaces the default

Work = Sequence[tuple[str, int]]


def kind(stage: str, full_page_ocr: bool) -> str:
    """The kind of work of one conversion chunk (engine.Run)."""
    if stage == "vlm":
        return "vlm"
    if stage == "vlm_parse":
        return "agentic"
    if stage == "text":
        return "text"
    if stage == "ocr_fallback":
        return "ocr"
    return "scan" if full_page_ocr else "page"


def initial_work(
    pages: int, image_only: bool, vlm: bool = False, agentic: bool = False, fast: bool = False, sheet: bool = False
) -> list[tuple[str, int]]:
    """The work of a whole parse, before preparation has found which pages are scans; vlm: with enhancement; agentic:
    the document VLM reads every page (agentic mode), in place of Docling's pass; fast: rules read every page, and
    nothing else is done; sheet: the pages are sheets of a spreadsheet, whatever the mode."""
    if sheet:
        return [("sheet", pages)]
    if fast:
        return [("text", pages)]
    if agentic:
        work = [("prep", pages), ("agentic", pages), ("finish", pages)]
        return [*work, ("vlm", pages)] if vlm else work
    work = [("prep", pages), ("scan" if image_only else "page", pages), ("finish", pages)]
    return [*work, ("vlm", pages)] if vlm else work


@dataclass(frozen=True)
class Rates:
    s_per_page: dict[str, float]

    def seconds(self, work: Iterable[Sequence]) -> float:
        return sum(pages * self.s_per_page[k] for k, pages in work)


def rates(session: Session) -> Rates:
    """Seconds per page of each kind of work, over this deployment's recently finished parse jobs."""
    rows = session.scalars(
        select(Job.stats)
        .where(Job.kind == "parse", Job.status.in_(("succeeded", "partial")), Job.stats.is_not(None))
        .order_by(Job.finished_at.desc())
        .limit(RECENT_JOBS)
    )
    seconds: defaultdict[str, float] = defaultdict(float)
    pages: defaultdict[str, int] = defaultdict(int)
    for stats in rows:
        proc = stats.get("processing") or {}
        n, passes = proc.get("page_count"), proc.get("passes") or []
        if not n or proc.get("preparation_s") is None:
            continue
        if any(p["stage"] in ("text", "sheet") for p in passes):  # fast mode, a spreadsheet: one pass does it all
            seconds[passes[0]["stage"]] += passes[0]["elapsed_s"]
            pages[passes[0]["stage"]] += n
            continue
        seconds["prep"] += proc["preparation_s"]
        pages["prep"] += n
        passed = 0.0
        for p in passes:
            passed += p["elapsed_s"]
            # Jobs read text first, before 2026-11-21, had passes without table structure and passes for tables
            # alone: neither is a kind of work any more.
            if p["stage"] == "tables" or not p.get("tables", True):
                continue
            if done := p.get("completed_pages") or 0:
                k = kind(p["stage"], p.get("full_page_ocr", False))
                seconds[k] += p["elapsed_s"]
                pages[k] += done
        if stats.get("duration_s") is not None:
            passed += proc.get("server_wait_s") or 0  # waiting for the model server is no kind of work
            seconds["finish"] += max(0.0, stats["duration_s"] - proc["preparation_s"] - passed)
            pages["finish"] += n
    return Rates({
        k: seconds[k] / pages[k] if pages[k] >= MIN_PAGES else default for k, default in DEFAULT_S_PER_PAGE.items()
    })


def _seconds_until(at: datetime | None, now: datetime) -> int | None:
    return None if at is None else max(0, round((at - now).total_seconds()))


def estimates(session: Session, jobs: Iterable[Job]) -> dict[str, tuple[str, int | None]]:
    """(stage, estimated seconds until the final result) of each active parse job and running split job among `jobs`. A
    queued parse waits for the work of every job ahead of it, shared among the workers busy now (at least one)."""
    now = datetime.now(UTC)
    out: dict[str, tuple[str, int | None]] = {}
    for job in jobs:
        if job.kind in ("parse", "split") and job.status == "running":
            out[job.id] = (job.stage or "preparing", _seconds_until(job.eta_at, now))
    wanted = {job.id for job in jobs if job.kind == "parse" and job.status == "queued"}
    if not wanted:
        return out
    r = rates(session)
    active = session.execute(
        select(Job.id, Job.status, Job.eta_at, Document.page_count, Document.content_type, Document.enhance,
               Document.parsing)
        .join(Document, Document.id == Job.document_id)
        .where(Job.kind == "parse", Job.status.in_(("queued", "running")))
        .order_by(Job.created_at)
    ).all()

    def own(row) -> float | None:
        if not row.page_count:
            return None
        vlm = bool(settings.vlm_url) and EnhanceConfig.model_validate(row.enhance).enabled
        mode = ParseConfig.model_validate(row.parsing).mode
        return r.seconds(initial_work(
            row.page_count, row.content_type.startswith("image/"), vlm, agentic=mode == "agentic", fast=mode == "fast",
            sheet=row.content_type in SheetFile.TYPES,
        ))

    running = [row for row in active if row.status == "running"]
    ahead = sum(_seconds_until(row.eta_at, now) or own(row) or 0 for row in running)
    workers = max(1, len(running))
    for row in active:
        if row.status != "queued":
            continue
        mine = own(row)
        if row.id in wanted:
            out[row.id] = ("queued", None if mine is None else round(ahead / workers + mine))
        ahead += mine or 0
    return out
