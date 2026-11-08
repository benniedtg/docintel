import pytest

from docintel.config import settings
from docintel.errors import ProcessingError
from docintel.parse.budget import Deadline, timeout_for


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    monkeypatch.setattr(settings, "startup_budget_s", 120)
    monkeypatch.setattr(settings, "per_page_budget_s", 5)
    monkeypatch.setattr(settings, "max_timeout_s", 3600)


@pytest.mark.parametrize(("pages", "timeout"), [(1, 125), (12, 180), (206, 1150), (207, 1155), (696, 3600), (5000, 3600)])
def test_timeout_grows_with_pages_up_to_the_maximum(pages, timeout):
    assert timeout_for(pages) == timeout


def test_each_pass_gets_its_own_pages_budget_capped_by_what_is_left(monkeypatch):
    clock = iter([100.0, 1100.0, 1300.0])  # monotonic() at each pass_timeout call
    monkeypatch.setattr("docintel.parse.budget.time.monotonic", lambda: next(clock))
    deadline = Deadline(207, started=0.0)  # budget 1155 s

    assert deadline.pass_timeout(206) == 1055  # primary over 1-206: min(1150, 1155 - 100)
    assert deadline.pass_timeout(1) == 55  # a later pass: min(125, 1155 - 1100), not a fresh allowance
    assert deadline.pass_timeout(1) == 0  # budget spent: never negative


def test_check_names_the_stage_that_ran_out(monkeypatch):
    monkeypatch.setattr("docintel.parse.budget.time.monotonic", lambda: 200.0)
    deadline = Deadline(10, started=0.0)  # budget 170 s

    with pytest.raises(ProcessingError, match="170 s budget for 10 pages ran out while rendering"):
        deadline.check("rendering")
