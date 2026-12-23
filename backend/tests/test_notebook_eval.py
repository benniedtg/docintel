"""The notebook eval and bench tools (tools/notebook_eval.py, tools/notebook_bench.py): the golden set, the scoring and
the scope checks, with no model server."""

import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from tests.conftest import bag_vector  # noqa: F401  (conftest sets the test database before docintel is imported)
from tools import eval_search, notebook_bench, notebook_eval
from tools.notebook_eval import (
    check_golden, holds, load_golden, norm, part_ranks, question_rank, score, scope_problems, summarize,
)

GENERATED = Path(__file__).parent / "fixtures" / "generated"


@pytest.fixture(scope="module")
def golden() -> dict:
    return load_golden()


# --- the golden set --------------------------------------------------------------------------------------------


def test_the_golden_set_is_a_notebook_of_ten_files_with_each_type_of_question(golden):
    files = golden["files"]
    assert 8 <= len(files) <= 12
    assert {f["path"].split("/")[0] for f in files} >= {"handbook", "finance", "invoices", "lab"}
    assert all(f["path"] != "manual.pdf" and "manual" not in f["fixture"] for f in files)
    assert 30 <= len(notebook_eval.answerable(golden["queries"])) <= 50
    assert Counter(q["type"] for q in notebook_eval.answerable(golden["queries"])).keys() == set(notebook_eval.TYPES)
    assert all(f["tags"] for f in files) and {"kind", "year", "client"} <= {k for f in files for k in f["tags"]}


def test_every_expected_text_is_in_the_text_layer_of_its_fixture_on_its_page(golden):
    """The labels come from the generators: check them against the PDFs' own text, not against our parser."""
    fixtures = {f["path"]: GENERATED / f["fixture"] for f in golden["files"]}
    pages: dict[tuple[str, int], str] = {}
    for path, pdf_path in fixtures.items():
        if not pdf_path.is_file():
            pytest.skip(f"{pdf_path.name} is not generated: run tests.fixtures.make_fixtures and make_extract_fixtures")
        pdf = pdfium.PdfDocument(pdf_path)
        assert len(pdf) == next(f["pages"] for f in golden["files"] if f["path"] == path)
        for number in range(len(pdf)):
            pages[path, number + 1] = norm(pdf[number].get_textpage().get_text_range())
    for q in notebook_eval.answerable(golden["queries"]):
        for part in q["expect"]:
            assert any(norm(t) in pages[part["path"], p] for t in part["texts"] for p in part["pages"]), (q["query"], part)


def test_questions_that_look_the_same_in_the_golden_files_agree_with_them(golden):
    search_golden = {q["query"]: q for q in json.loads((GENERATED.parent / "search_golden.json").read_text())["queries"]}
    ledger_golden = {q["query"]: q for q in json.loads((GENERATED.parent / "ledger_golden.json").read_text())["queries"]}
    reused = 0
    for q in notebook_eval.answerable(golden["queries"]):
        old = search_golden.get(q["query"]) or ledger_golden.get(q["query"])
        if old is not None:
            reused += 1
            (part,) = q["expect"]
            assert part["pages"] == [old["page"]] and set(old["expect"]) <= set(part["texts"]), q["query"]
    assert reused >= 12  # single questions reuse the handbook's and the ledger's


def _flat(f: dict) -> dict:
    """What a filter reads from a file, written out again here: a second reading of SPEC's file fields."""
    return {
        "file.path": f["path"], "file.type": "application/pdf", "file.pages": f["pages"], "file.mode": "fast",
        "file.uploaded_at": datetime.fromisoformat(f["uploaded_at"]).astimezone(UTC),
        **{f"tags.{k}": v for k, v in f["tags"].items()},
    }


def _holds(f: dict, flt: dict) -> bool:
    have = _flat(f).get(flt["field"])
    value = flt["value"]
    if have is None:
        return False
    if flt["field"] == "file.uploaded_at":
        at = lambda v: datetime.fromisoformat(v).astimezone(UTC)  # noqa: E731
        value = [at(v) for v in value] if isinstance(value, list) else at(value)
    if flt["op"] == "prefix":
        return have.startswith(value)
    if flt["op"] in ("in", "nin"):
        return (have in value) == (flt["op"] == "in")
    if type(have) is not type(value) and not (isinstance(have, datetime) and isinstance(value, datetime)):
        return False
    return {"eq": have == value, "ne": have != value, "gt": have > value, "gte": have >= value,
            "lt": have < value, "lte": have <= value}[flt["op"]]


def test_each_filtered_questions_scope_is_what_its_filters_and_ticked_files_leave(golden):
    by_path = {f["path"]: f for f in golden["files"]}
    filtered = [q for q in golden["queries"] if q["type"] == "filtered"]
    assert len(filtered) >= 6
    for q in filtered:
        left = [p for p, f in by_path.items() if all(_holds(f, flt) for flt in q.get("filters", []))
                and (p in q["document_paths"] if "document_paths" in q else True)]
        assert sorted(left) == sorted(q["scope"]), q["query"]
        assert all(part["path"] in q["scope"] for part in q["expect"])


def test_filters_in_the_golden_set_pass_the_servers_validation(golden):
    from docintel import notebooks

    for q in golden["queries"]:
        if q["type"] == "filtered":
            assert len(notebooks.valid_filters(q.get("filters"))) == len(q.get("filters", []))


def _broken(golden, change) -> dict:
    copy = json.loads(json.dumps(golden))
    change(copy)
    return copy


@pytest.mark.parametrize("change, message", [
    (lambda g: g["files"].append(dict(g["files"][0])), "twice"),
    (lambda g: g["queries"][0].update(type="other"), "known type"),
    (lambda g: g["queries"][0].update(expect=[]), "expected part"),
    (lambda g: g["queries"][0]["expect"][0].update(path="nope.pdf"), "known path"),
    (lambda g: g["queries"][0]["expect"][0].update(pages=[99]), "past the end"),
    (lambda g: g["queries"][0]["expect"][0].update(texts=[]), "known path"),
    (lambda g: g["queries"][0].update(filters=[]), "only a filtered question"),
    (lambda g: next(q for q in g["queries"] if q["type"] == "filtered").pop("scope"), "needs a scope"),
    (lambda g: next(q for q in g["queries"] if q["type"] == "filtered").update(scope=["nope.pdf"]), "name files"),
    (lambda g: next(q for q in g["queries"] if q["type"] == "two_files")["expect"].pop(), "two"),
    (lambda g: next(q for q in g["queries"] if q["type"] == "two_files")["expect"][1].update(
        path=next(q for q in g["queries"] if q["type"] == "two_files")["expect"][0]["path"]), "two"),
])
def test_a_broken_golden_set_is_refused(golden, change, message):
    with pytest.raises(ValueError, match=message):
        check_golden(_broken(golden, change))


# --- scoring ---------------------------------------------------------------------------------------------------


def hit(path="a.pdf", pages=(1,), content="the fuel limit is 120  litres\nper day"):
    return {"path": path, "pages": list(pages), "content": content}


PART = {"path": "a.pdf", "pages": [1], "texts": ["120 litres per day", "other"]}


def test_a_hit_is_evidence_when_file_page_and_text_all_fit():
    assert holds(hit(), PART)  # whitespace collapsed on both sides
    assert not holds(hit(path="b.pdf"), PART)  # the text, in another file
    assert not holds(hit(pages=(2,)), PART)
    assert not holds(hit(content="nothing here"), PART)
    assert holds(hit(pages=(1, 2)), PART)


def test_a_part_is_ranked_by_its_first_evidence_in_the_top_ten_and_a_question_by_its_worst_part():
    other = {"path": "b.pdf", "pages": [3], "texts": ["x"]}
    hits = [hit(path="c.pdf"), hit(), hit(path="b.pdf", pages=(3,), content="x")]
    assert part_ranks(hits, [PART, other]) == [2, 3]
    assert question_rank([2, 3]) == 3
    assert question_rank([2, None]) is None
    assert part_ranks([hit(path="c.pdf")] * 10 + [hit()], [PART]) == [None]  # an 11th hit does not count


def test_recall_and_mrr_overall_by_type_and_for_the_parts_of_two_file_questions():
    queries = [{"type": "single"}, {"type": "single"}, {"type": "two_files"}, {"type": "filtered"}]
    ranks = [1, None, 4, 2]
    parts = [[1], [None], [2, 4], [2]]

    out = summarize(queries, ranks, parts)

    assert out["overall"] == {"n": 4, "recall@10": 0.75, "mrr": round((1 + 0.25 + 0.5) / 4, 3)}
    assert out["by_type"]["single"] == {"n": 2, "recall@10": 0.5, "mrr": 0.5}
    assert out["by_type"]["two_files"] == {"n": 1, "recall@10": 1.0, "mrr": 0.25}
    assert out["two_files_parts"] == {"n": 2, "recall@10": 1.0, "mrr": 0.375}
    assert "which_file" not in out["by_type"]
    assert score([]) == {"n": 0, "recall@10": 0.0, "mrr": 0.0}


def test_scope_checks_name_a_wrong_scope_and_hits_from_outside_it():
    q = {"scope": ["a.pdf", "b.pdf"]}
    assert scope_problems(q, ["b.pdf", "a.pdf"], ["a.pdf", "b.pdf", "a.pdf"]) == []
    assert scope_problems(q, ["a.pdf"], ["a.pdf"]) == ["scope is not the expected files (1 found, 2 expected)"]
    assert scope_problems(q, ["a.pdf", "c.pdf"], ["a.pdf"]) == ["scope is not the expected files (2 found, 2 expected)"]
    assert scope_problems(q, ["a.pdf", "b.pdf"], ["a.pdf", "c.pdf", "d.pdf"]) == ["2 file(s) outside the scope gave hits"]
    assert scope_problems(q, [], []) == ["scope is not the expected files (0 found, 2 expected)"]


# --- the command lines ------------------------------------------------------------------------------------------


def test_eval_search_notebook_refuses_a_database_that_is_not_an_eval_one(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval_search.py", "--notebook", "--database-url", "postgresql+psycopg://x@h/docintel"])
    with pytest.raises(SystemExit, match="_eval"):
        eval_search.main()


def test_eval_search_notebook_takes_no_other_golden_set(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval_search.py", "--notebook", "--haystack"])
    with pytest.raises(SystemExit, match="own golden set"):
        eval_search.main()


def test_the_notebook_bench_refuses_a_database_that_is_not_an_eval_one(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["notebook_bench.py", "--database-url", "postgresql+psycopg://x@h/docintel"])
    with pytest.raises(SystemExit, match="_eval"):
        notebook_bench.main()


def test_the_bench_percentiles_are_nearest_rank():
    xs = [5.0, 1.0, 4.0, 2.0, 3.0]
    assert [notebook_bench.percentile(xs, q) for q in (0.5, 0.95, 1.0)] == [3.0, 5.0, 5.0]
    assert notebook_bench.percentile([7.0], 0.95) == 7.0


def test_the_bench_times_both_candidate_queries_over_a_few_files(session):
    from docintel.db import ChunkRow, ChunkSet
    from sqlalchemy import func, select

    out = notebook_bench.bench(session, 2, 6, notebook_bench.handbook_rows(), ["fuel card", "INC-04", "lost parcel"], 1)

    assert (out["files"], out["total_rows"]) == (2, 12)
    assert session.scalar(select(func.count()).select_from(ChunkSet)) == 2
    assert session.scalar(select(func.count()).select_from(ChunkRow)) == 12
    assert out["candidates"]["vector"] == [12, 12]  # exact distance: every row of both sets is a candidate (under 50)
    assert out["candidates"]["keyword"][0] >= 0
    for kind in ("vector", "keyword", "both"):
        assert 0 <= out[kind]["p50"] <= out[kind]["p95"] <= out[kind]["max"]


# --- a whole run, on tiny synthetic files and the fake model server --------------------------------------------


def test_evaluate_indexes_with_and_without_file_context_and_scores_each_type(session, model_server, capsys):
    from sqlalchemy import select

    from docintel.db import ChunkRow, ChunkSet
    from tests.test_chunking import response, stack

    def doc(title, sentence):
        return response(stack([("t", "Title", title), ("a", "Text", sentence)]))

    files = [
        {"path": "ops/handbook.pdf", "pages": 1, "uploaded_at": "2026-01-01T00:00:00Z", "tags": {"kind": "handbook"}},
        {"path": "fin/ledger.pdf", "pages": 1, "uploaded_at": "2026-02-01T00:00:00Z", "tags": {"kind": "ledger"}},
    ]
    responses = {
        "ops/handbook.pdf": doc("Operations Handbook", "A diesel van is limited to 120 litres of fuel per day."),
        "fin/ledger.pdf": doc("Fleet Ledger", "The brake service on NW-305 cost 450.58 dollars."),
    }
    part_h = {"path": "ops/handbook.pdf", "pages": [1], "texts": ["120 litres"]}
    part_l = {"path": "fin/ledger.pdf", "pages": [1], "texts": ["450.58"]}
    queries = [
        {"type": "single", "query": "diesel van fuel limit per day", "expect": [part_h]},
        {"type": "which_file", "query": "brake service cost NW-305", "expect": [part_l]},
        {"type": "two_files", "query": "diesel fuel limit and brake service cost", "expect": [part_h, part_l]},
        {"type": "filtered", "query": "diesel van fuel limit per day", "expect": [part_h],
         "filters": [{"field": "tags.kind", "op": "eq", "value": "handbook"}], "scope": ["ops/handbook.pdf"]},
        {"type": "filtered", "query": "brake service cost NW-305", "expect": [part_l],
         "filters": [{"field": "tags.kind", "op": "eq", "value": "ledger"}], "scope": ["ops/handbook.pdf"]},  # wrong
    ]

    model_server.reply = lambda body: f"About {body['messages'][0]['content'].split()[-2]}"

    report = notebook_eval.evaluate(session, files, queries, responses, ("on", "off"), 1000)

    out = capsys.readouterr().out
    assert set(report["runs"]) == {"on", "off"} and "file context on vs off" in out
    for run in report["runs"].values():
        assert run["by_type"]["single"] == {"n": 1, "recall@10": 1.0, "mrr": 1.0}
        assert run["by_type"]["two_files"]["recall@10"] == 1.0 and run["two_files_parts"]["n"] == 2
        assert run["single_baseline"] == {"n": 1, "recall@10": 1.0, "mrr": 1.0}
        assert list(run["scope_problems"]) == ["brake service cost NW-305"]  # the wrong scope is named
        assert run["ranks"][3] == 1  # the filtered question found its evidence in its scope
    contexts = sorted(
        (cs.file_context or "") for cs in session.scalars(select(ChunkSet)).all()
    )
    assert contexts == ["", "", "About 450.58 — fin / ledger (pdf), ledger.pdf", "About per — ops / handbook (pdf), handbook.pdf"]
    embeds = session.scalars(select(ChunkRow.embed).join(ChunkSet).where(ChunkSet.file_context.is_not(None))).all()
    assert embeds and all(" — " in e.split("\n")[0] for e in embeds)
