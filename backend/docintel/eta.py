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

from docintel.db import Document, Job

# Documents of this many pages or more are read text first (engine.convert), then their table pages again.
TEXT_FIRST_MIN_PAGES = 10

# Seconds per page of each kind of work, until this deployment has history: "prep" orientation and deskew;
# "page" a page read whole, tables included (short documents); "text" a page read without table structure (text
# first); "scan" an image-only page (full-page OCR and tables); "tables" a page redone for table structure; "ocr" a
# page re-read with full-page OCR because its text was unusable; "finish" assembling and publishing the result.
DEFAULT_S_PER_PAGE = {"prep": 0.5, "page": 4.0, "text": 1.5, "scan": 8.0, "tables": 8.0, "ocr": 8.0, "finish": 0.1}
# Share of a text-first document's pages that come back for table structure, until there is history.
DEFAULT_TABLE_SHARE = 0.3
RECENT_JOBS = 50
MIN_PAGES = 5  # pages of history a rate needs before it replaces the default

Work = Sequence[tuple[str, int]]


def kind(stage: str, full_page_ocr: bool, tables: bool) -> str:
    """The kind of work of one conversion pass (engine.Run)."""
    if stage == "tables":
        return "tables"
    if stage == "ocr_fallback":
        return "ocr"
    if full_page_ocr:
        return "scan"
    return "page" if tables else "text"


def initial_work(pages: int, image_only: bool) -> list[tuple[str, int]]:
    """The work of a whole parse, before preparation has found which pages are scans. "maybe_tables": pages that
    may come back for table structure (a share of them, from history)."""
    if image_only:
        read = [("scan", pages)]
    elif pages >= TEXT_FIRST_MIN_PAGES:
        read = [("text", pages), ("maybe_tables", pages)]
    else:
        read = [("page", pages)]
    return [("prep", pages), *read, ("finish", pages)]


@dataclass(frozen=True)
class Rates:
    s_per_page: dict[str, float]
    table_share: float

    def seconds(self, work: Iterable[Sequence]) -> float:
        total = 0.0
        for k, pages in work:
            if k == "maybe_tables":
                total += pages * self.table_share * self.s_per_page["tables"]
            else:
                total += pages * self.s_per_page[k]
        return total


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
    text_pages = table_pages = 0
    for stats in rows:
        proc = stats.get("processing") or {}
        n, passes = proc.get("page_count"), proc.get("passes") or []
        if not n or proc.get("preparation_s") is None:
            continue
        seconds["prep"] += proc["preparation_s"]
        pages["prep"] += n
        passed = 0.0
        for p in passes:
            done = p.get("completed_pages") or 0
            # Passes recorded before text first have no "tables": they all recognized table structure.
            k = kind(p["stage"], p.get("full_page_ocr", False), p.get("tables", True))
            passed += p["elapsed_s"]
            if done:
                seconds[k] += p["elapsed_s"]
                pages[k] += done
            if k == "text":
                text_pages += done
            elif k == "tables":
                table_pages += done
        if stats.get("duration_s") is not None:
            seconds["finish"] += max(0.0, stats["duration_s"] - proc["preparation_s"] - passed)
            pages["finish"] += n
    s_per_page = {
        k: seconds[k] / pages[k] if pages[k] >= MIN_PAGES else default for k, default in DEFAULT_S_PER_PAGE.items()
    }
    share = table_pages / text_pages if text_pages >= 20 else DEFAULT_TABLE_SHARE
    return Rates(s_per_page, min(share, 1.0))


def _seconds_until(at: datetime | None, now: datetime) -> int | None:
    return None if at is None else max(0, round((at - now).total_seconds()))


def estimates(session: Session, jobs: Iterable[Job]) -> dict[str, tuple[str, int | None]]:
    """(stage, estimated seconds until the final result) of each active parse job among `jobs`. A queued job waits
    for the work of every job ahead of it, shared among the workers busy now (at least one)."""
    now = datetime.now(UTC)
    out: dict[str, tuple[str, int | None]] = {}
    for job in jobs:
        if job.kind == "parse" and job.status == "running":
            out[job.id] = (job.stage or "preparing", _seconds_until(job.eta_at, now))
    wanted = {job.id for job in jobs if job.kind == "parse" and job.status == "queued"}
    if not wanted:
        return out
    r = rates(session)
    active = session.execute(
        select(Job.id, Job.status, Job.eta_at, Document.page_count, Document.content_type)
        .join(Document, Document.id == Job.document_id)
        .where(Job.kind == "parse", Job.status.in_(("queued", "running")))
        .order_by(Job.created_at)
    ).all()

    def own(row) -> float | None:
        if not row.page_count:
            return None
        return r.seconds(initial_work(row.page_count, row.content_type.startswith("image/")))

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
