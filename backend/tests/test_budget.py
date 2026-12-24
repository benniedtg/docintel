import pytest

from lexer_studio.config import settings
from lexer_studio.errors import ProcessingError
from lexer_studio.parse.budget import Deadline, chunk_timeout


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    monkeypatch.setattr(settings, "guard_s_per_page", 30)
    monkeypatch.setattr(settings, "guard_min_s", 180)
    monkeypatch.setattr(settings, "max_timeout_s", 14400)


@pytest.mark.parametrize(("pages", "guard"), [(1, 180), (6, 180), (7, 210), (16, 480)])
def test_a_chunks_guard_grows_with_its_pages_from_a_minimum(monkeypatch, pages, guard):
    monkeypatch.setattr("lexer_studio.parse.budget.time.monotonic", lambda: 0.0)
    assert chunk_timeout(pages, Deadline(245, started=0.0)) == guard


def test_a_guard_is_capped_by_what_is_left_of_the_jobs_cap(monkeypatch):
    clock = iter([14300.0, 14500.0])  # monotonic() at each chunk_timeout call
    monkeypatch.setattr("lexer_studio.parse.budget.time.monotonic", lambda: next(clock))
    deadline = Deadline(245, started=0.0)

    assert chunk_timeout(16, deadline) == 100
    assert chunk_timeout(16, deadline) == 0  # cap spent: never negative


def test_the_jobs_cap_does_not_depend_on_its_pages():
    assert Deadline(1, started=0.0).budget_s == Deadline(500, started=0.0).budget_s == 14400


def test_check_names_the_stage_that_ran_out(monkeypatch):
    monkeypatch.setattr("lexer_studio.parse.budget.time.monotonic", lambda: 200.0)
    deadline = Deadline(10, started=0.0, budget_s=170)

    with pytest.raises(ProcessingError, match="170 s limit for this job ran out while rendering"):
        deadline.check("rendering")
