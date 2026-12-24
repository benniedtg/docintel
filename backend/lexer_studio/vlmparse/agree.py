"""How alike two readings of the same text are."""

import unicodedata

from lexer_studio.parse.vlm import _agreement


def fold(text: str) -> str:
    """Text with every dash a hyphen and every quote mark a straight one, the asterisk operator (U+2217) an asterisk (NFKC first): a model writes the
    plain character where the PDF has a typographic one, which is no disagreement about the words."""
    out = []
    for ch in unicodedata.normalize("NFKC", text):
        category = unicodedata.category(ch)
        out.append(
            "-" if category == "Pd" or ch == "−" else "'" if category in ("Pi", "Pf") or ch in "'\"" else "*" if ch == "\u2217" else ch
        )
    return "".join(out)


def _bare(text: str) -> str:
    return "".join(text.split())


def agreement(a: str, b: str) -> float:
    """parse/vlm.py's agreement (case ignored) on folded text without its spaces: where a word ends is not a matter of
    the characters read, and the text layer's words are split by the gaps between its characters, so two letters set
    close together (small print, tight spacing) run into one word."""
    return _agreement(_bare(fold(a)), _bare(fold(b)))


def spaced(pdf: str, model: str) -> str:
    """The PDF's text with a space wherever the PDF's or the model's reading has one, when both are the same
    characters (spaces aside): the text layer's gaps lose a space the model saw, and the model's run-together words
    (a label and its value on two lines of one cell) lose one the text layer has. Otherwise the PDF's text."""
    if _bare(pdf) != _bare(model):
        return pdf
    breaks, n = set(), 0
    for text in (pdf, model):
        n = 0
        for ch in text:
            if ch.isspace():
                breaks.add(n)
            else:
                n += 1
    out, n = [], 0
    for ch in _bare(pdf):
        if n in breaks and out:
            out.append(" ")
        out.append(ch)
        n += 1
    return "".join(out)
