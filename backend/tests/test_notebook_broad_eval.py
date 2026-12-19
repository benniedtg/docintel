"""tools/notebook_broad_eval.py: matching key points, checking labels, scoring answers. No model server."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import notebook_broad_eval as broad

DOCS = {
    "a": {"id": "a", "split": "dev", "pages": 2}, "b": {"id": "b", "split": "dev", "pages": 1},
    "c": {"id": "c", "split": "check", "pages": 1},
}
PAGES = {"a": ["The encoder has a stack of six iden-\ntical layers.", "Training took 3.5 days."], "b": ["Dropout is 0.1 in the base model."], "c": ["Nothing."]}


def point(**changes) -> dict:
    return {"point": "The encoder stacks 6 identical layers.", "accept": [["six", "6"], ["layer"]], "pages": [1],
            "evidence": "stack of six identical layers"} | changes


def question(**changes) -> dict:
    return {"id": "a-1", "type": "explain", "files": ["a"], "question": "How is the encoder built?",
            "points": [point(), point(), point()]} | changes


@pytest.mark.parametrize("needle, text, held", [
    ("multi-head", "**Multi-Head** attention", True),
    ("8", "with 8 heads", True),
    ("8", "28.8 and 8.5 and 18", False),
    ("normali", "Layer normalisation", True),
    ("d_model", r"\(d_{\text{model}} = 512\)", True),
    ("36,000", "36000 pairs", True),
    ("head", "overhead", False),
    ("10^-9", "\\(10^{-9}\\)", True),
])
def test_has(needle, text, held):
    assert broad.has(needle, broad.norm(text)) is held


def test_a_point_needs_one_string_of_every_group():
    assert broad.holds(point(), broad.norm("Six layers"))
    assert not broad.holds(point(), broad.norm("Six heads"))


def test_good_labels_have_no_problems():
    both = [point(file="a"), point(file="a"), point(file="b", point="Dropout is 0.1.", accept=[["0.1"]], evidence="Dropout is 0.1 in")]
    assert broad.problems([
        question(),
        question(id="x-1", type="cross_file", files=["a", "b"], question="Compare a with b", points=both),
        {"id": "u-1", "type": "unanswerable", "files": ["a"], "question": "Summarise its cost", "answerable": False},
    ], DOCS, PAGES) == []


@pytest.mark.parametrize("bad, says", [
    (question(type="other"), "type is one of"),
    (question(files=["z"]), "ids of docs.json"),
    (question(points=[point()]), "1 points"),
    (question(type="cross_file", files=["a", "c"]), "one split"),
    (question(files=["a", "b"]), "a cross_file question"),
    (question(answerable=False), "no points"),
    (question(points=[point(), point(), point(pages=[2])]), "point 3: evidence is not on page [2]"),
    (question(points=[point(), point(), point(pages=[3])]), "pages of the file"),
    (question(points=[point(), point(), point(accept=[["seven"]])]), "own sentence"),
    (question(question="Why six layers?"), "the question itself"),
    (question(points=[point(), point(), point(accept=[])]), "accept groups"),
])
def test_bad_labels_are_named(bad, says):
    assert any(says in p for p in broad.problems([bad], DOCS, PAGES))


def test_ids_and_questions_are_not_repeated():
    found = broad.problems([question(), question()], DOCS, PAGES)
    assert any("another question has this id" in p for p in found) and any("no other has" in p for p in found)


def record(answer, status="verified", **changes) -> dict:
    return {"id": "a-1", "status": status, "answer": answer, "quotes": 2, "quotes_verified": 1, "seconds": 4.0} | changes


def test_score_counts_points_and_numbers_the_file_does_not_hold():
    q = question(points=[point(), point(accept=[["3.5"]]), point(accept=[["residual"]]), point(accept=[["days"]])])
    s = broad.score(q, record("Six layers, trained for 3.5 days on 4096 cards."), "\n".join(PAGES["a"]))
    assert (s["points"], s["missed"], s["coverage"]) == (4, [3], 0.75)
    assert (s["numbers"], s["numbers_unknown"]) == (2, ["4096"])


def test_summary_of_scores():
    text = "\n".join(PAGES["a"])
    un = {"id": "u-1", "type": "unanswerable", "files": ["a"], "question": "Its cost?", "answerable": False}
    out = broad.summarize([
        broad.score(question(), record("Six layers."), text),
        broad.score(question(), record(None, "not_found", quotes=0, quotes_verified=0), text),
        broad.score(un, record(None, "not_found", quotes=0, quotes_verified=0), text),
        broad.score(un, record(None, "failed", quotes=0, quotes_verified=0), text),
    ])
    assert (out["coverage"], out["half_or_more"], out["wrong_not_found"]) == (0.5, 0.5, 0.5)
    assert (out["abstains"], out["failed"], out["quotes_verified"]) == (0.5, 1, 0.5)
    assert out["coverage_by_type"] == {"explain": [2, 0.5]}
