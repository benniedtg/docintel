"""Processing time budgets: one deadline per job, and a time limit per conversion pass within it."""

import time

from docintel.config import settings
from docintel.errors import ErrorCode, ProcessingError


def timeout_for(pages: int) -> float:
    """min(max_timeout_s, startup_budget_s + per_page_budget_s * pages)"""
    return min(settings.max_timeout_s, settings.startup_budget_s + settings.per_page_budget_s * pages)


class Deadline:
    """A job's budget for all its pages, shared by preparation, every conversion pass and assembly,
    and by every attempt of the job: a recovery attempt passes the budget and start its first attempt set."""

    def __init__(self, pages: int, started: float, budget_s: float | None = None):
        self.pages = pages
        self.budget_s = timeout_for(pages) if budget_s is None else budget_s
        self.started = started  # time.monotonic() at which the job first started processing

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def remaining(self) -> float:
        return self.budget_s - self.elapsed()

    def pass_timeout(self, pages: int) -> float:
        """A pass's own budget for the pages it converts, capped by what is left of the job's."""
        return max(0.0, min(timeout_for(pages), self.remaining()))

    def check(self, stage: str) -> None:
        if self.remaining() <= 0:
            raise ProcessingError(
                ErrorCode.TIMEOUT,
                f"The {self.budget_s:.0f} s budget for {self.pages} pages ran out while {stage} "
                f"({self.elapsed():.0f} s elapsed).",
            )
