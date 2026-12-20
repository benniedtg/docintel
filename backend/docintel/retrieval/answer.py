"""Grounded answers in one document (M2c, SPEC §5): passages from the document's chunk set, one VLM reply in JSON
that quotes before it answers, and each quote checked against its passage and located in the parse result's blocks.
Nothing is stored: no question, answer or quote leaves this module except in the return value.

The constants were measured on the model server in Phase 9 (docs/m2c-eval.md, 2026-11-19).
"""

import html
import math
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import zip_longest
from typing import Literal

import httpx
from pydantic import BaseModel, ValidationError
from rapidfuzz import fuzz
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from docintel.gpu import models
from docintel.db import ChunkRow, ChunkSet
from docintel.markdown import block_markdown
from docintel.retrieval import search
from docintel.schema import AskCitation, Block, CellRef, Cite, ParseResponse, SearchHit

WHOLE_DOC_CHARS = 0  # the whole document is the context when its chunks' content totals this or less (0: off;
# reranked hits answered more questions right than the whole document on both fixtures, Phase 9)
CONTEXT_CHARS = 8_000  # otherwise the reranked hits, in score order, up to this many characters
MIN_SCORE = 0.02  # a best reranker score below this is not_found without calling the model
QUOTE_MIN = 90  # partial_ratio at or above which a quote not found exactly is a fuzzy match
MAX_TOKENS = 1024  # a reply cut off here is a failure, not an answer
MAX_CITATIONS = 3  # only the reply's first citations count
MAX_QUOTE = 400  # characters: a longer quote is unverified

Context = Literal["auto", "document", "search"]

INSTRUCTION = (
    "Answer the question using only the numbered passages below. First cite the passages that answer it: for each, "
    "give its number and quote, exactly as they are written, only the words that answer it: one sentence, or one "
    "table row, never a whole table. Then answer. If the passages do not answer the question, set found to false. "
    "Do not use outside knowledge."
)
ANSWER_SCHEMA = {  # the field order makes the model quote before it answers; the limits keep a reply short
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "citations": {
            "type": "array",
            "maxItems": MAX_CITATIONS,
            "items": {
                "type": "object",
                "properties": {"passage": {"type": "integer"}, "quote": {"type": "string", "maxLength": MAX_QUOTE}},
                "required": ["passage", "quote"],
            },
        },
        "answer": {"type": "string"},
    },
    "required": ["found", "citations", "answer"],
}
NOTEBOOK_INSTRUCTION = (  # over a notebook, whose files are often near an answer without holding it
    "Answer the question using only the numbered passages below. First cite the passages that answer it: for each, "
    "give its number and quote, exactly as they are written, only the words that answer it: one sentence, or one "
    "table row, never a whole table. Then answer. Do not use outside knowledge. Each passage is labelled with its file. "
    "Never mention passage numbers in the answer. Last, set found: true when the passages state what the question asks "
    "for, false when they don't or when the answer says that something is missing."
)
NOTEBOOK_SCHEMA = {  # found comes last: decided first, the model said yes and then answered that nothing was stated
    "type": "object",
    "properties": {k: ANSWER_SCHEMA["properties"][k] for k in ("citations", "answer", "found")},
    "required": ["citations", "answer", "found"],
}


KIND_INSTRUCTION = (
    "What does this question ask for?\n"
    "A: a particular fact, such as an amount, a number, a name, a date, a term's value, or which file it is in\n"
    "B: a summary, an explanation, a comparison, steps, reasons, results, or the main points of something"
)
KINDS = ["A", "B"]
TOPICS = 5
TOPICS_INSTRUCTION = (
    f"A full answer to the question below covers several topics. Write {TOPICS} of them, one on each line, each as a "
    "short phrase that the text itself would use. Do not name files."
)
TOPICS_FORM = r"(- [^\n]+\n){%d}- [^\n]+" % (TOPICS - 1)
PAGES_INSTRUCTION = (
    "Below are summaries of the pages of a user's files, each with its number, and a question. Write the numbers of the "
    "pages a full answer needs, the most important first, separated by commas."
)
PAGES_FORM = r"[0-9]{1,2}(, [0-9]{1,2}){0,15}"
PAGES_CHARS = 20_000  # of summaries the model picks from, inside its 8,192 tokens
DETAIL_CHARS = 32_000  # what a detailed answer reads
# One call writes about eight points however much it reads, so short parts give more of them (docs/notebook-plan.md, N8).
DETAIL_PART_CHARS = 8_000
DETAIL_MAX_TOKENS = 1800
SAME_POINT = 90  # fuzz.ratio at or above which a point repeats an earlier one, and is dropped
POINTS = 24  # the most a detailed answer keeps (the user's choice: docs/notebook-plan.md, N9)
DETAIL_TIMEOUT_S = 90.0  # the model writes about 70 tokens a second
DETAIL_INSTRUCTION = (
    "Write the points of a detailed answer to the question using only the numbered passages below. Do not use outside "
    "knowledge. Each passage is labelled with its file. Use this form:\n\n"
    "Topics: <the topics of a full answer that the passages cover, six at most, separated by semicolons>\n"
    "## <heading>\n"
    '[<passage number>] "<the 5 to 15 words of that passage that show it, copied exactly>"\n'
    "- <the point: one or two full sentences with the names, numbers and formulas that matter>\n\n"
    "Write two or three points under each heading, each with its own quote line before it. A point says only what its "
    "passage says. Keep to what the question asks, and do not say the same thing twice. Write formulas in LaTeX between "
    "\\( and \\). Never mention passage numbers in a point."
)
# Not JSON, where a formula's backslashes are escapes; and a reply cut off at DETAIL_MAX_TOKENS is still whole lines.
# No length limits in it: counted repeats like {1,400} cut the model server to a sixth of its speed for every caller.
DETAIL_FORM = (  # no line starts with the "<" of the instruction's placeholders
    r'Topics: [^\n;<][^\n;]*(; [^\n;]+){0,5}'
    r'(\n## [^\n<][^\n]*(\n\[[0-9]{1,2}\] "[^\n<][^\n]*"\n- [^\n<][^\n]*){1,3}){0,6}'
)
OVERVIEW_INSTRUCTION = (
    "Below are a question about a user's files and the points found in them. Write one or two short sentences, 40 words "
    "at most, that answer the question directly, using only the points. Write formulas in LaTeX between \\( and \\)."
)
OVERVIEW_MAX_TOKENS = 300
# The calls that write points don't see each other's headings: together they made 15 in the median answer, many the same.
HEADINGS = 7  # points under more than this are arranged under new ones
ARRANGE_INSTRUCTION = (
    "Below are a question and the numbered points of its answer. Arrange the points under headings, so that a reader finds "
    "what belongs together in one place. First write three to seven headings, the most important first, each with a letter: "
    "A, B, C. No two headings may mean the same. Then write for each point its number and the letter of its heading."
)
ARRANGE_MAX_TOKENS = 600
# Asked for short points at once, the model copies quotes and writes long ones all the same; given "at most 12 words", it
# drops facts (docs/notebook-plan.md, N9).
NOTES_INSTRUCTION = (
    "Below are a question and numbered points of its answer. Write every point again as a short note: as few words as you "
    "can without losing a fact. Keep every name, term, number, formula and condition; leave out filler and whole-sentence "
    "grammar. Write each on its own line after its number."
)
NOTES = 8  # points one call writes again
NOTES_MAX_TOKENS = 700
# Asked before a detailed answer is written, which would be made of whatever the passages do say: "how does it make dance
# from music?" of a paper on motion from text.
HOLDS_INSTRUCTION = (
    "Below are passages from a user's files and a question. Can the passages answer the question, or a part of it? Answer "
    "no only when they never mention what the question asks about, even if they are about the same subject. Answer yes or no."
)
HOLDS_PART_CHARS = 16_000  # what one such call reads, inside the model's 8,192 tokens
REFUSE_AT = 0.9  # how sure a "no" must be, of every part: less sure ones are mostly wrong (docs/notebook-plan.md, N8)


class AnswerFailed(Exception):
    """The model's reply was cut off, refused or invalid. The message is shown to API clients: no text in it."""


class _Citation(BaseModel):
    passage: int
    quote: str


class _Reply(BaseModel):
    found: bool
    citations: list[_Citation]
    answer: str


@dataclass
class _Point:
    heading: str
    passage: int
    quote: str
    text: str


@dataclass
class Answer:
    status: Literal["verified", "unverified", "not_found"]
    answer: str | None
    confidence: Literal["high", "low"]
    citations: list[AskCitation]
    passages: list[SearchHit]
    context: Literal["document", "search"]
    reply: models.Reply | None  # None when the model was not called
    search_s: float
    generate_s: float


def run(
    session: Session, chunk_set: ChunkSet, question: str, parse: Callable[[], ParseResponse], context: Context = "auto"
) -> Answer:
    """Answers the question from the chunk set. `parse` reads the set's parse result; it is called at most once, and
    only when a quote is verified. `context` other than "auto" is for the eval. Raises
    models.ModelServerUnavailable when the model server cannot answer, AnswerFailed when its reply is unusable."""
    started = time.perf_counter()
    used, passages = _passages(session, chunk_set, question, context)
    search_s = time.perf_counter() - started
    return respond(passages, lambda: prompt(passages, question), lambda hit: parse(), used, search_s)


def respond(
    passages: list[SearchHit], make_prompt: Callable[[], str], read: Callable[[SearchHit], ParseResponse], used: Literal["document", "search"],
    search_s: float, schema: dict = ANSWER_SCHEMA,
) -> Answer:
    """The answer to the prompt `make_prompt` writes from these passages (the context is already chosen): not_found
    below MIN_SCORE without a model call, and without writing the prompt, else one reply, its quotes checked and located. `read` gives the parse result a passage's
    blocks are looked up in; it is called once per chunk set, and only when a quote is verified. `schema` is the reply's,
    NOTEBOOK_SCHEMA for a notebook's prompt. Raises as `run`."""
    if not passages or (used == "search" and passages[0].score < MIN_SCORE):
        return Answer("not_found", None, "low", [], passages, used, None, search_s, 0.0)

    started = time.perf_counter()
    try:
        reply = models.chat(None, make_prompt(), json_schema=schema, max_tokens=MAX_TOKENS)
    except httpx.HTTPStatusError as e:
        raise AnswerFailed(f"The model server refused the prompt (HTTP {e.response.status_code}).") from None
    generate_s = time.perf_counter() - started
    if reply.finish_reason == "length":
        raise AnswerFailed(f"The model's reply was cut off at {MAX_TOKENS} tokens.")
    try:
        parsed = _Reply.model_validate_json(reply.text)
    except ValidationError:
        raise AnswerFailed("The model's reply was not valid answer JSON.") from None

    if not parsed.found:
        return Answer("not_found", None, "low", [], passages, used, reply, search_s, generate_s)
    citations, confidences = _check(parsed.citations[:MAX_CITATIONS], passages, read)
    verified = bool(citations) and all(c.match for c in citations)
    high = verified and all(c == "high" for c in confidences)
    return Answer(
        "verified" if verified else "unverified", parsed.answer, "high" if high else "low", citations, passages, used,
        reply, search_s, generate_s,
    )


def wants_detail(question: str) -> bool:
    """Whether the question asks for a detailed answer (a summary, an explanation, a comparison) and not for a fact."""
    return _write(f"{KIND_INSTRUCTION}\n\nQuestion: {question}", choice=KINDS, max_tokens=4).text == "B"


def topics(question: str) -> list[str]:
    """What else to search for when a question wants detail: its own words ("summarise the main terms") match few of the
    parts an answer needs. The model guesses, so a topic may be wrong; it only finds passages, and is never shown."""
    reply = _write(f"{TOPICS_INSTRUCTION}\n\nQuestion: {question}", regex=TOPICS_FORM, max_tokens=200)
    return [line[2:].strip() for line in reply.text.split("\n") if line.startswith("- ")]


def pick_pages(question: str, summaries: list[ChunkRow], labels: dict[str, str]) -> list[ChunkRow]:
    """The pages a full answer to the question needs, the most important first, picked by the model from summaries in
    score order. A search finds the passages that sound like the question; a page's summary says what the page is about.
    `labels` names each chunk set's file."""
    size, read = 0, []
    for row in summaries:
        size += len(row.content)
        if size > PAGES_CHARS:
            break
        read.append(row)
    if not read:
        return []
    files = list(dict.fromkeys(row.chunk_set_id for row in read))  # a file's pages together, in order
    read.sort(key=lambda row: (files.index(row.chunk_set_id), row.ordinal))
    told = "\n".join(f"{n}. ({labels[r.chunk_set_id]}, page {r.pages[0]}) {r.content}" for n, r in enumerate(read, 1))
    reply = _write(f"{PAGES_INSTRUCTION}\n\n{told}\n\nQuestion: {question}", regex=PAGES_FORM, max_tokens=70)
    numbers = dict.fromkeys(int(n) for n in reply.text.split(", ") if n.isdigit())
    return [read[n - 1] for n in numbers if 1 <= n <= len(read)]


def _write(prompt: str, **options) -> models.Reply:
    try:
        return models.chat(None, prompt, **options)
    except httpx.HTTPStatusError as e:
        raise AnswerFailed(f"The model server refused the prompt (HTTP {e.response.status_code}).") from None


def respond_detail(
    passages: list[SearchHit], question: str, make_prompt: Callable[[list[SearchHit], str], str],
    read: Callable[[SearchHit], ParseResponse], search_s: float,
) -> Answer:
    """A detailed answer from passages in score order: Markdown, an overview and then points under headings, each with the
    [n] of its citation. Calls side by side read a part of the passages each: first whether it answers the question at all,
    and unless none does, shorter parts for their points, of which the best POINTS stay. Last, the overview is written, and
    the points are arranged under few headings and made short. `make_prompt` gives the prompt for some of the passages and
    an instruction. not_found when the passages don't answer the question."""
    if not passages:
        return Answer("not_found", None, "low", [], passages, "search", None, search_s, 0.0)
    started = time.perf_counter()
    parts = _parts(passages, DETAIL_PART_CHARS)
    with ThreadPoolExecutor(len(parts)) as pool:
        replies = list(pool.map(lambda part: _ask_part(
            part, passages, lambda p: make_prompt(p, HOLDS_INSTRUCTION), choice=["yes", "no"], max_tokens=2,
        )[0], _parts(passages, HOLDS_PART_CHARS)))
        points = []
        if not all(r.text == "no" and math.exp(r.token_logprobs[0]) >= REFUSE_AT for r in replies):
            written = list(pool.map(lambda part: _write_points(part, passages, make_prompt), parts))
            replies += [reply for reply, _ in written]
            points = _best(_merge([p for _, part_points in written for p in part_points]), question)
    overview = ""
    if points:
        told = "\n".join(f"- {p.text}" for p in points)
        with ThreadPoolExecutor(1 + math.ceil(len(points) / NOTES)) as pool:  # beside the overview
            arranged = pool.submit(_arrange, points, question)
            noted = [pool.submit(_notes, points[i : i + NOTES], question) for i in range(0, len(points), NOTES)]
            last = _write(f"{OVERVIEW_INSTRUCTION}\n\nQuestion: {question}\n\nPoints:\n{told}", regex=r"[^\n<][^\n]*",
                          max_tokens=OVERVIEW_MAX_TOKENS)
            points, arranging = arranged.result()
            notes = {text: note for future in noted for text, note in future.result()[0].items()}
        points = [replace(p, text=notes.get(p.text, p.text)) for p in points]
        replies += [*arranging, *(future.result()[1] for future in noted), last]
        overview = last.text
    generate_s = time.perf_counter() - started
    reply = models.Reply(  # every call's tokens, as one reply
        overview, None, replies[-1].finish_reason, sum(r.prompt_tokens for r in replies),
        sum(r.completion_tokens for r in replies),
    )
    if not points:
        return Answer("not_found", None, "low", [], passages, "search", reply, search_s, generate_s)
    citations, confidences = _check([_Citation(passage=p.passage, quote=p.quote) for p in points], passages, read)
    verified = all(c.match for c in citations)
    high = verified and all(c == "high" for c in confidences)
    return Answer("verified" if verified else "unverified", _markdown(points, overview), "high" if high else "low",
                  citations, passages, "search", reply, search_s, generate_s)


def _parts(passages: list[SearchHit], chars: int) -> list[list[int]]:
    """The indexes of the passages, best first, in parts of `chars`: one call reads the best passages, and the next ones
    what is left of them. The last part takes what is over."""
    parts: list[list[int]] = [[]]
    size = 0
    for i, p in enumerate(passages):
        if size + len(p.content) > chars and parts[-1] and len(parts) < DETAIL_CHARS // chars:
            parts.append([])
            size = 0
        parts[-1].append(i)
        size += len(p.content)
    return parts


def _ask_part(
    part: list[int], passages: list[SearchHit], make_prompt: Callable[[list[SearchHit]], str], **options
) -> tuple[models.Reply, list[int]]:
    """The reply to the prompt for a part of the passages, and the part it was sent. When the prompt doesn't fit the model
    (formulas and tables take more tokens than prose), the last third of the part, the worst, is left out, twice at most."""
    cuts = 0
    while True:
        try:
            return models.chat(None, make_prompt([passages[i] for i in part]), timeout_s=DETAIL_TIMEOUT_S, **options), part
        except httpx.HTTPStatusError as e:
            if cuts == 2 or e.response.status_code != 400 or len(part) < 2:
                raise AnswerFailed(f"The model server refused the prompt (HTTP {e.response.status_code}).") from None
            part, cuts = part[: len(part) * 2 // 3], cuts + 1


def _write_points(
    part: list[int], passages: list[SearchHit], make_prompt: Callable[[list[SearchHit], str], str]
) -> tuple[models.Reply, list[_Point]]:
    """The reply to one part of the passages, and its points, citing passages by their number among all of them."""
    reply, part = _ask_part(part, passages, lambda p: make_prompt(p, DETAIL_INSTRUCTION), regex=DETAIL_FORM,
                            max_tokens=DETAIL_MAX_TOKENS)
    points = _read_points(reply.text, cut=reply.finish_reason == "length")
    for p in points:
        p.passage = part[p.passage - 1] + 1 if 1 <= p.passage <= len(part) else 0
    return reply, points


_QUOTE_LINE = re.compile(r'\[(\d+)\] "(.+)"')


def _read_points(text: str, cut: bool) -> list[_Point]:
    """The points of a reply in DETAIL_FORM. A reply that was cut off loses its last line."""
    lines = text.split("\n")
    points, heading, quote = [], "", None
    for line in lines[:-1] if cut else lines:
        if line.startswith("## "):
            heading = line[3:].strip("* ")
        elif m := _QUOTE_LINE.fullmatch(line):
            quote = (int(m[1]), m[2])
        elif line.startswith("- ") and quote:
            points.append(_Point(heading, *quote, line[2:]))
            quote = None
    return points


def _merge(points: list[_Point]) -> list[_Point]:
    """The points without those that repeat an earlier one, and those of one heading together."""
    kept: list[_Point] = []
    for p in points:
        if all(fuzz.ratio(p.text, k.text) < SAME_POINT for k in kept):
            kept.append(p)
    headings = list(dict.fromkeys(p.heading.casefold() for p in kept))
    return sorted(kept, key=lambda p: headings.index(p.heading.casefold()))


def _best(points: list[_Point], question: str) -> list[_Point]:
    """At most POINTS of the points, in their order. They are taken one at a time: the one most relevant to the question
    (the reranker's score, from 0 for the lowest to 1) less its likeness to the nearest one already taken (cosine of the
    embeddings), so that what is left out is beside the question or close to a point that stays. Raises
    models.ModelServerUnavailable."""
    if len(points) <= POINTS:
        return points
    texts = [p.text for p in points]
    vectors = models.embed(texts).vectors
    lengths = [math.hypot(*v) or 1.0 for v in vectors]
    scores = models.rerank(question, texts)
    low, spread = min(scores), (max(scores) - min(scores)) or 1.0
    nearest = [0.0] * len(points)
    left, taken = set(range(len(points))), []
    while len(taken) < POINTS:
        best = max(sorted(left), key=lambda i: (scores[i] - low) / spread - nearest[i])
        left.remove(best)
        taken.append(best)
        for i in left:
            nearest[i] = max(nearest[i], math.sumprod(vectors[i], vectors[best]) / (lengths[i] * lengths[best]))
    return [points[i] for i in sorted(taken)]


def _arrange(points: list[_Point], question: str) -> tuple[list[_Point], list[models.Reply]]:
    """The points under at most HEADINGS headings, and the call that arranged them, if it took one. The model names the
    headings and gives every point the letter of one: it cannot reword a point or leave one out. A point whose letter
    names no heading keeps its own, after the others."""
    if len({p.heading.casefold() for p in points}) <= HEADINGS:
        return points, []
    told = "\n".join(f"{n}. {p.text}" for n, p in enumerate(points, 1))
    more = ""
    for letter in "GFED":  # each only after the one before it
        more = rf"(\n{letter}\. [^\n]+{more})?"
    form = r"A\. [^\n]+\nB\. [^\n]+\nC\. [^\n]+" + more + r"\n" + "".join(rf"\n{n} [A-G]" for n in range(1, len(points) + 1))
    reply = _write(f"{ARRANGE_INSTRUCTION}\n\nQuestion: {question}\n\nPoints:\n{told}", regex=form, max_tokens=ARRANGE_MAX_TOKENS)
    named, _, placed = reply.text.partition("\n\n")
    headings = {line[:1]: line[3:].replace("**", "").strip() for line in named.split("\n")}
    letters = [line.partition(" ")[2] for line in placed.split("\n")]
    letters += [""] * (len(points) - len(letters))  # a reply cut off at ARRANGE_MAX_TOKENS
    order = list(headings)
    pairs = sorted(zip(letters, points, strict=True), key=lambda x: order.index(x[0]) if x[0] in headings else len(order))
    return [replace(p, heading=headings.get(letter, p.heading)) for letter, p in pairs], [reply]


_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _notes(points: list[_Point], question: str) -> tuple[dict[str, str], models.Reply]:
    """Each point's text -> the same as a short note, and the call that wrote them. A note with a number that its point
    doesn't have is left out, and so is the last one of a reply cut off: those points stay as they were."""
    told = "\n".join(f"{n}. {p.text}" for n, p in enumerate(points, 1))
    form = r"\n".join(rf"{n}\. [^\n]+" for n in range(1, len(points) + 1))
    reply = _write(f"{NOTES_INSTRUCTION}\n\nQuestion: {question}\n\nPoints:\n{told}", regex=form, max_tokens=NOTES_MAX_TOKENS)
    lines = reply.text.split("\n")
    if reply.finish_reason == "length":
        lines.pop()
    notes = {p.text: line.partition(". ")[2].strip() for p, line in zip(points, lines)}
    return {t: note for t, note in notes.items() if note and set(_NUMBER.findall(note)) <= set(_NUMBER.findall(t))}, reply


_REFERENCE = re.compile(r"\s*\[\d+(?:\s*[,–-]\s*\d+)*\]")  # a paper's own [12] or [3, 7], which would read as a citation of ours


def _markdown(points: list[_Point], overview: str) -> str:
    """The overview, then "- point [n]" lines under "**heading**" lines; Studio's AnswerText reads this form."""
    lines, heading = [_plain(overview)] if overview else [], None
    for n, p in enumerate(points, 1):
        if p.heading.casefold() != (heading or "").casefold():
            heading = p.heading
            lines.append(f"\n**{heading}**")
        lines.append(f"- {_plain(p.text)} [{n}]")
    return "\n".join(lines).strip()


_DOLLARS = re.compile(r"(?<![$\\])\$(?=[^\s$])([^$\n]*?[\\^_{=][^$\n]*?|[A-Za-z])(?<=[^\s$])\$(?![$\d])")  # $h$ and $d_k$, not $7.00


def _plain(text: str) -> str:
    """One line of the answer: without a paper's own reference marks, and with formulas between \\( and \\), the one form
    Studio typesets, where the model wrote them between dollar signs."""
    return " ".join(_DOLLARS.sub(r"\\(\1\\)", _REFERENCE.sub("", text)).split())


def prompt(passages: list[SearchHit], question: str, files: list[str] | None = None, instruction: str | None = None) -> str:
    """The instruction, the passages as `[n] (page p)` and their content (never embed text), then the question. With
    `files` (each passage's file label, for a notebook) a passage reads `[n] (label, page p)` and the instruction is
    NOTEBOOK_INSTRUCTION, unless `instruction` gives another."""
    label = [_pages(p.pages) for p in passages]
    if files is not None:
        label = [f"{f}, {x}" for f, x in zip(files, label, strict=True)]
    body = "\n\n".join(f"[{n}] ({label[n - 1]})\n{p.content}" for n, p in enumerate(passages, 1))
    instruction = instruction or (INSTRUCTION if files is None else NOTEBOOK_INSTRUCTION)
    return f"{instruction}\n\nPassages:\n\n{body}\n\nQuestion: {question}"


def _pages(pages: list[int]) -> str:
    return f"page {pages[0]}" if len(pages) == 1 else f"pages {pages[0]}–{pages[-1]}"


# --- context --------------------------------------------------------------------------------------------------------


def _passages(
    session: Session, chunk_set: ChunkSet, question: str, context: Context
) -> tuple[Literal["document", "search"], list[SearchHit]]:
    chunks = (ChunkRow.org_id == chunk_set.org_id, ChunkRow.chunk_set_id == chunk_set.id, ChunkRow.kind == "chunk")
    if context == "document" or (
        context == "auto" and (session.scalar(select(func.sum(func.length(ChunkRow.content))).where(*chunks)) or 0)
        <= WHOLE_DOC_CHARS
    ):
        rows = session.scalars(select(ChunkRow).where(*chunks).order_by(ChunkRow.ordinal)).all()
        return "document", [
            SearchHit(chunk_id=r.id, kind=r.kind, score=0.0, content=r.content, pages=r.pages,
                      blocks=[Cite.model_validate(c) for c in r.cites])
            for r in rows
        ]
    return "search", budget(search.run(session, chunk_set, question, limit=search.RERANK))


def widen(session: Session, searches: list[list[SearchHit]], pages: list[ChunkRow] = ()) -> list[SearchHit]:
    """What a detailed answer reads, up to DETAIL_CHARS: the hits of its searches fused by reciprocal rank, the question's
    own search (the first) counting twice, in turn with the chunks of the picked `pages`. Entries under a References or
    Bibliography heading are left out: a paper's reference list matches any question about its subject and answers none."""
    scores: dict[str, float] = {}
    hits: dict[str, SearchHit] = {}
    for n, found in enumerate(searches):
        for rank, hit in enumerate(found, 1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + (1 if n else 2) / (search.RRF_K + rank)
            hits.setdefault(hit.chunk_id, hit)
    on_pages: list[str] = []
    for page in pages:
        rows = session.scalars(select(ChunkRow).where(
            ChunkRow.chunk_set_id == page.chunk_set_id, ChunkRow.kind == "chunk", ChunkRow.pages.overlap(page.pages)
        ).order_by(ChunkRow.ordinal))
        for row in rows:
            hits.setdefault(row.id, search.hit(row, 0.0))
            on_pages.append(row.id)
    heading = func.split_part(ChunkRow.embed, "\n", 1)  # the heading path is the first line of the embedded text
    listed = set(session.scalars(select(ChunkRow.id).where(
        ChunkRow.id.in_(hits), heading.op("~*")(r"› *[0-9. ]*(references|bibliography)[ .:]*$")
    )))
    best = sorted(scores, key=lambda i: -scores[i])
    in_turn = dict.fromkeys(i for pair in zip_longest(
        (i for i in best if i not in listed), (i for i in on_pages if i not in listed)
    ) for i in pair if i)
    return budget([hits[i] for i in in_turn], DETAIL_CHARS)


def budget(hits: list[SearchHit], chars: int | None = None) -> list[SearchHit]:
    """In score order up to `chars` (default CONTEXT_CHARS), always the top hit. A table row already held by a chunk
    taken before it (the chunk cites its block whole, or with rows covering it) is skipped, and so are the lines of a
    figure entry that such a chunk holds. Block ids repeat from one file to the next, so only a chunk of the same chunk set holds."""
    taken: list[SearchHit] = []
    size = 0
    for hit in hits:
        if hit.kind == "table_row" and _held(hit, taken):
            continue
        if hit.kind == "figure" and _held(hit, taken):
            same = [t for t in taken if t.kind == "chunk" and t.chunk_set_id == hit.chunk_set_id]
            lines = [x for x in hit.content.split("\n") if not any(x in t.content for t in same)]
            if not lines:
                continue
            hit = hit.model_copy(update={"content": "\n".join(lines)})
        if taken and size + len(hit.content) > (chars or CONTEXT_CHARS):
            break
        taken.append(hit)
        size += len(hit.content)
    return taken


def _held(entry: SearchHit, taken: list[SearchHit]) -> bool:
    row = entry.blocks[0]
    r = row.rows[0] if row.rows else None
    return any(
        c.id == row.id and (c.rows is None or r is None or c.rows[0] <= r <= c.rows[1])
        for hit in taken if hit.kind == "chunk" and hit.chunk_set_id == entry.chunk_set_id for c in hit.blocks
    )


# --- checking and locating quotes ------------------------------------------------------------------------------------

_TAG = re.compile(r"<[^>]+>")
_RULE = re.compile(r"-{3,}")  # a Markdown table's separator row, once its pipes are gone
_EMPHASIS = re.compile(r"[*_`]+")
_ELLIPSIS = re.compile(r"\s*(?:\.{3,}|…)\s*")  # where a model shortened a quote
_QUOTES = str.maketrans(
    {c: "'" for c in "‘’‚‛′"} | {c: '"' for c in "“”„‟″"}
    | {c: "-" for c in "‐‑‒–—―−"}
)


def normalize(text: str) -> str:
    """For comparing a quote with its passage: tags, table pipes and emphasis removed; quote marks and dashes unified;
    casefolded; whitespace collapsed."""
    text = html.unescape(_TAG.sub(" ", text)).replace("\\|", " ").replace("|", " ").translate(_QUOTES)
    text = _EMPHASIS.sub("", _RULE.sub(" ", text))
    return " ".join(text.casefold().split())


def match(quote: str, passage: str) -> Literal["exact", "fuzzy"] | None:
    """`exact` when the normalized quote is inside the normalized passage, or its pieces around an ellipsis are, in
    order; `fuzzy` when it scores partial_ratio of QUOTE_MIN or more against it; otherwise None (also for an empty
    quote or one over MAX_QUOTE characters)."""
    q, p = normalize(quote), normalize(passage)
    if not q or len(quote) > MAX_QUOTE:
        return None
    if q in p or _in_order(pieces(q), p):
        return "exact"
    if len(q) <= len(p) and fuzz.partial_ratio(q, p) >= QUOTE_MIN:  # never a short passage inside a long quote
        return "fuzzy"
    return None


def pieces(quote: str) -> list[str]:
    """A normalized quote's pieces around its ellipses: the quote itself when it has none, or when a piece is a single
    word (too little to place)."""
    parts = [x for x in _ELLIPSIS.split(quote) if x]
    return parts if len(parts) > 1 and all(" " in x for x in parts) else [quote]


def _in_order(parts: list[str], passage: str) -> bool:
    if len(parts) < 2:
        return False
    at = 0
    for x in parts:
        at = passage.find(x, at)
        if at < 0:
            return False
        at += len(x)
    return True


def _check(
    cited: list[_Citation], passages: list[SearchHit], read: Callable[[SearchHit], ParseResponse]
) -> tuple[list[AskCitation], list[str]]:
    """Each citation with its match and cited blocks, and the confidence of every cited block. An unverified
    citation cites no blocks. A chunk set's parse result is read once, however many citations use it."""
    results: dict[str | None, dict[str, Block]] = {}
    out, confidences = [], []
    for c in cited:
        n, kind = _find(c, passages)
        cites: list[Cite] = []
        if kind is not None:
            hit = passages[n - 1]
            if hit.chunk_set_id not in results:
                results[hit.chunk_set_id] = {b.id: b for chunk in read(hit).result.chunks for b in chunk.blocks}
            blocks = results[hit.chunk_set_id]
            cites = _locate(hit, normalize(c.quote), kind, blocks)
            confidences += [_confidence(blocks.get(x.id)) for x in cites]
        out.append(AskCitation(passage=n, quote=c.quote, match=kind, blocks=cites))
    return out, confidences


def _confidence(block: Block | None) -> Literal["high", "low"]:
    """A cited block's confidence: low for a figure the VLM described, whose text is not the document's own."""
    if block is None or (block.vlm is not None and block.vlm.scope == "figure"):
        return "low"
    return block.confidence


def _find(c: _Citation, passages: list[SearchHit]) -> tuple[int, Literal["exact", "fuzzy"] | None]:
    """The passage a quote comes from, and its match: the cited one when the quote matches it. Otherwise (the model
    sometimes cites the wrong number, or one out of range) the first other passage it matches exactly, then the first
    it matches fuzzily; failing those, the cited number, unverified."""
    if 1 <= c.passage <= len(passages) and (kind := match(c.quote, passages[c.passage - 1].content)):
        return c.passage, kind
    found = {n: match(c.quote, p.content) for n, p in enumerate(passages, 1) if n != c.passage}
    for want in ("exact", "fuzzy"):
        n = next((n for n, k in found.items() if k == want), None)
        if n is not None:
            return n, want
    return c.passage, None


def _locate(hit: SearchHit, quote: str, kind: str, blocks: dict[str, Block]) -> list[Cite]:
    """A table row: its cite, with the row's cells. A chunk: its blocks whose text holds the quote (for a fuzzy match,
    the best-scoring one), or all of them when none does; a table among them is narrowed to the quote's rows."""
    if hit.kind == "table_row":
        return hit.blocks
    texts = {c.id: normalize(block_markdown(blocks[c.id])) for c in hit.blocks if c.id in blocks}
    if kind == "exact":
        holding = [c for c in hit.blocks if any(x in texts.get(c.id, "") for x in pieces(quote))]
    else:
        scored = [(fuzz.partial_ratio(quote, texts[c.id]), c) for c in hit.blocks if texts.get(c.id)]
        holding = [max(scored, key=lambda s: s[0])[1]] if scored else []
    if kind == "exact":
        return [_rows(c, quote, blocks[c.id]) if c.id in blocks else c for c in holding] or hit.blocks
    return holding or hit.blocks


def _rows(cite: Cite, quote: str, block: Block) -> Cite:
    """A table's cite narrowed to the rows an exact quote comes from, with their cells: the one row holding it, or
    the consecutive rows it spans. Unchanged for other blocks, and when no row or several rows hold it."""
    if not block.cells:
        return cite
    first, last = cite.rows or (0, max(c.row + c.row_span for c in block.cells) - 1)
    cells = sorted(block.cells, key=lambda c: (c.row, c.col))
    in_row = {r: [c for c in cells if c.row <= r < c.row + c.row_span] for r in range(first, last + 1)}
    text = {r: normalize(" ".join(c.text for c in row)) for r, row in in_row.items()}
    rows = [r for r, t in text.items() if t and quote in t]
    if not rows:
        rows = [r for r, t in text.items() if t and t in quote]
        if not rows or rows != list(range(rows[0], rows[-1] + 1)):
            return cite
    elif len(rows) > 1:
        return cite
    refs = {(c.row, c.col): CellRef(row=c.row, col=c.col, bbox=c.bbox) for r in rows for c in in_row[r]}
    return cite.model_copy(update={"rows": [rows[0], rows[-1]], "cells": list(refs.values())})
