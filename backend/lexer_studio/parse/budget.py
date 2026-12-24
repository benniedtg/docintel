"""Time limits. A conversion chunk gets a guard, which catches a conversion that is stuck; a job gets a cap, shared by
all its attempts, which only stops a runaway. Neither cuts a conversion that is slow but working: engine.convert
converts the unfinished pages of a chunk that ran past its guard again, in halves, down to single pages."""

import time

from lexer_studio.config import settings
from lexer_studio.errors import ErrorCode, ProcessingError


class Deadline:
    """A job's cap (settings.max_timeout_s), shared by preparation, every chunk and assembly, and by every attempt of
    the job: a recovery attempt passes the cap and start its first attempt set."""

    def __init__(self, pages: int, started: float, budget_s: float | None = None):
        self.pages = pages
        self.budget_s = settings.max_timeout_s if budget_s is None else budget_s
        self.started = started  # time.monotonic() at which the job first started processing

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def remaining(self) -> float:
        return self.budget_s - self.elapsed()

    def check(self, stage: str) -> None:
        if self.remaining() <= 0:
            raise ProcessingError(
                ErrorCode.TIMEOUT,
                f"The {self.budget_s:.0f} s limit for this job ran out while {stage} "
                f"({self.elapsed():.0f} s elapsed).",
            )


def chunk_timeout(pages: int, deadline: Deadline) -> float:
    """A chunk's guard: settings.guard_s_per_page for each page, at least settings.guard_min_s; capped by what is
    left of the job's cap."""
    guard = max(settings.guard_min_s, settings.guard_s_per_page * pages)
    return max(0.0, min(guard, deadline.remaining()))


def vlm_chunk_timeout(pages: int, deadline: Deadline) -> float:
    """Guard for work reading a chunk's crops, separate from the server's startup wait."""
    guard = max(settings.guard_min_s, settings.vlm_per_page_budget_s * pages)
    return max(0.0, min(guard, deadline.remaining()))
