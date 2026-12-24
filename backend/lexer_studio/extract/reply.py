"""Reads a model reply's JSON text with positions, and the probability of the tokens that spell a value (M3 plan, D7;
M4 plan, D6). Shared by the scalar groups (run.py) and the lists (lists.py)."""

import math
import re
from dataclasses import dataclass
from json.decoder import scanstring

from lexer_studio.gpu import models

_LITERAL = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null")


@dataclass
class _Node:
    start: int  # a string's span leaves out its quotes
    end: int
    null: bool = False
    items: "dict[str, _Node] | list[_Node] | None" = None


def _scan(text: str) -> _Node:
    """The spans of every value in a JSON text: a position-tracking scan, since json.loads keeps no offsets."""

    def skip(i: int) -> int:
        while text[i] in " \t\r\n":
            i += 1
        return i

    def value(i: int) -> tuple[_Node, int]:
        i = skip(i)
        c = text[i]
        if c == '"':
            _, end = scanstring(text, i + 1)
            return _Node(i + 1, end - 1), end
        if c in "{[":
            close = "}" if c == "{" else "]"
            fields: dict[str, _Node] = {}
            elements: list[_Node] = []
            j = skip(i + 1)
            if text[j] == close:
                return _Node(i, j + 1, items=fields if c == "{" else elements), j + 1
            while True:
                j = skip(j)
                if c == "{":
                    if text[j] != '"':
                        raise ValueError("key")
                    key, j = scanstring(text, j + 1)
                    j = skip(j)
                    if text[j] != ":":
                        raise ValueError("colon")
                    fields[key], j = value(j + 1)
                else:
                    node, j = value(j)
                    elements.append(node)
                j = skip(j)
                if text[j] == ",":
                    j += 1
                elif text[j] == close:
                    return _Node(i, j + 1, items=fields if c == "{" else elements), j + 1
                else:
                    raise ValueError("separator")
        m = _LITERAL.match(text, i)
        if m is None:
            raise ValueError("value")
        return _Node(i, m.end(), null=m[0] == "null"), m.end()

    try:
        return value(0)[0]
    except IndexError:
        raise ValueError("truncated") from None


def _probability(spans: list[tuple[int, int, float]], node: _Node | None) -> float | None:
    """exp of the logprobs of the tokens that overlap the node's span; None without a span."""
    if node is None or node.null or node.end <= node.start:
        return None
    hit = [lp for a, b, lp in spans if a < node.end and b > node.start]
    return min(1.0, math.exp(sum(hit))) if hit else None


_SPECIAL = re.compile(r"<\|.*\|>", re.DOTALL)


def _spans(reply: models.Reply) -> list[tuple[int, int, float]] | None:
    """Each token's (start, end, logprob) in the reply's text; None when the tokens don't add up to it."""
    tokens, logprobs = list(reply.tokens), list(reply.token_logprobs)
    # vLLM lists the stop token (such as <|im_end|>) after the text
    while len(tokens) == len(logprobs) and "".join(tokens) != reply.text and tokens and _SPECIAL.fullmatch(tokens[-1]):
        tokens.pop()
        logprobs.pop()
    if len(tokens) != len(logprobs) or "".join(tokens) != reply.text:
        return None
    spans, at = [], 0
    for token, logprob in zip(tokens, logprobs, strict=True):
        spans.append((at, at + len(token), logprob))
        at += len(token)
    return spans
