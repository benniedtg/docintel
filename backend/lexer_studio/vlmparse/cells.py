"""Table cell boxes: the model gives a table's cell text, not where each cell is, so each cell's text is found among
the words inside the table's box (the PDF's, or a model's word spotting for a scan)."""

from dataclasses import dataclass

from docling_core.types.doc import TableCell as DoclingCell
from rapidfuzz.distance import Levenshtein

from lexer_studio.parse.sideways import _key as _plain_key
from lexer_studio.vlmparse.regions import Box
from lexer_studio.vlmparse.words import Word

# How alike a cell's text and the words found for it must be (on text without spaces, quotes or dash variants).
CELL_MATCH = 0.8
# A cell's first word is looked for among this many words not yet taken, from the first one in reading order: cells come
# row by row, and a merged cell's words sit where its middle is, so a cell's words need not follow the previous cell's.
MAX_ANCHORS = 120
# Words on one line belong to one cell when no more than this (times the word's height) apart; columns lie wider apart.
MAX_GAP = 0.8


@dataclass
class CellRead:
    box: Box
    text: str  # the words' text, joined with spaces


def _joined(chain: list[Word]) -> str:
    """The words' text: a space between words, none where a line ends in a hyphen."""
    out = chain[0].text
    for before, word in zip(chain, chain[1:]):
        out += word.text if out.endswith("-") and word.line != before.line else " " + word.text
    return out


def _key(text: str) -> str:
    """Text as cells are compared: the text layer's own comparison key (no spaces, one dash, one quote), in lower case."""
    return _plain_key(text).casefold()


def _similarity(a: str, b: str) -> float:
    return Levenshtein.normalized_similarity(a, b)


def _next(chain: list[int], words: list[Word], used: list[bool]) -> int | None:
    """The word a cell's text goes on with: the next one on the same line, else, on the line below, the first one
    that lies under the words so far (a wrapped cell)."""
    last = words[chain[-1]]
    i = chain[-1] + 1
    if (
        i < len(words) and not used[i] and words[i].group == last.group and words[i].line == last.line
        and words[i].up[0] - last.up[2] <= MAX_GAP * (last.up[3] - last.up[1])
    ):
        return i
    left = min(words[j].up[0] for j in chain)
    right = max(words[j].up[2] for j in chain)
    below = [
        j for j, w in enumerate(words)
        if not used[j] and w.group == last.group and w.line == last.line + 1
        and min(w.up[2], right) - max(w.up[0], left) > 0
    ]
    return min(below, key=lambda j: words[j].up[0], default=None)


def _chain(anchor: int, target: str, words: list[Word], used: list[bool]) -> tuple[list[int], float]:
    """Words from `anchor` on that read most like `target`: the best prefix of the run of words found for it."""
    chain = [anchor]
    keys = [_key(words[anchor].text)]
    best, best_score = list(chain), _similarity(keys[0], target)
    while sum(map(len, keys)) < len(target):
        nxt = _next(chain, words, used)
        if nxt is None:
            break
        chain.append(nxt)
        keys.append(_key(words[nxt].text))
        score = _similarity("".join(keys), target)
        if score > best_score:
            best, best_score = list(chain), score
    return best, best_score


def match_cells(cells: list[DoclingCell], words: list[Word]) -> list[CellRead | None]:
    """For each cell, in the order given (row by row): where its text is among `words` (in reading order), or None
    for an empty cell and for one whose text was not found. A word is given to one cell only."""
    used = [False] * len(words)
    out: list[CellRead | None] = []
    for cell in cells:
        target = _key(cell.text)
        anchors = [i for i, taken in enumerate(used) if not taken][:MAX_ANCHORS]
        if not target or not anchors:
            out.append(None)
            continue
        best, best_score = None, 0.0
        for anchor in anchors:
            head = _key(words[anchor].text)
            if _similarity(head, target[:len(head)]) < CELL_MATCH:
                continue
            chain, score = _chain(anchor, target, words, used)
            if score > best_score:
                best, best_score = chain, score
            if score >= 0.98:
                break
        if best is None or best_score < CELL_MATCH:
            out.append(None)
            continue
        for i in best:
            used[i] = True
        boxes = [words[i].box for i in best]
        out.append(CellRead(
            (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)),
            _joined([words[i] for i in best]),
        ))
    return out
