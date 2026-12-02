"""Inline math in born-digital text, rebuilt as LaTeX from the PDF's own characters.

Docling reads the math inside a sentence or a table cell as plain characters on a line: a subscript or superscript
lands beside its base ("θ2t" for θ_t^2), calligraphic and blackboard letters read as plain capitals, and a prime from
a TeX symbol font can read as "0". This module reads a page's characters with pdfium, finds the runs of math on each
line, writes each run as LaTeX (scripts from a character's size and baseline; letters and symbols from its font and
Unicode), and puts it in place of those characters in the text of Docling's blocks and table cells, as \\(LaTeX\\).

A run is anchored on characters set in a math font (TeX's CMMI, CMSY, CMEX and their successors, OpenType math
fonts), and on scripts raised or lowered from a number or a single letter. It grows over what math also writes in
text fonts: digits, operators, brackets, operator names such as "exp". A word in a text font ends it. A run holding
a character this cannot read is left as it was. Pages read with full-page OCR are left alone.
"""

import ctypes
import re
import unicodedata
from dataclasses import dataclass, field, replace
from functools import cache, cached_property
from pathlib import Path
from statistics import median

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from docling.datamodel.document import ConversionResult
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    ProvenanceItem,
    TableCell,
    TableItem,
    TextItem,
)

# Fonts whose characters are math: TeX's math italic, symbol and extension fonts and their successors (Latin Modern,
# newtx, newpx, Libertine), the AMS and Euler fonts, and OpenType math fonts.
MATH_FONT = re.compile(
    r"^(CMMI|CMSY|CMBSY|CMEX|MSAM|MSBM|EUFM|EUFB|EUSM|EUSB|EURM|EURB|RSFS|LMMath|LatinModernMath|LibertineMath"
    r"|NewTXMI|NewPXMI|NewTXBMI|rtxmi|rtxbmi|rtxsy|txmi|txbmi|txsy|txbsy|txex|pxmi|pxbmi|pxsy|pxbsy|pxex|zxmi"
    r"|STIX\w*Math|XITS\w*Math|Cambria\W?Math|TeXGyre\w*Math|Asana\W?Math|FiraMath|Euclid)",
    re.IGNORECASE,
)
# Within the math fonts: those that draw capitals calligraphic, blackboard, fraktur, script; big operators and
# delimiters (extension fonts); bold ones.
CALLIGRAPHIC = re.compile(r"^(CMSY|CMBSY|txsy|txbsy|rtxsy|pxsy|pxbsy|LMMathSymbols|EUSM|EUSB)", re.IGNORECASE)
BLACKBOARD = re.compile(r"^MSBM", re.IGNORECASE)
FRAKTUR = re.compile(r"^EUF", re.IGNORECASE)
SCRIPT = re.compile(r"^RSFS", re.IGNORECASE)
EXTENSION = re.compile(r"^(CMEX|txex|pxex|LMMathExtension|\w*MathExtension)", re.IGNORECASE)
BOLD = re.compile(r"Bold|Medi|Semibold|Heavy|Black|^CMBX|^CMMIB|^CMBSY|^\w*bmi|^\w*bsy|-Bd|BX\d*$", re.IGNORECASE)
ITALIC = re.compile(r"Ital|Oblique|-It\b|-BdIt|^CMTI|^CMMI|^LMMathItalic", re.IGNORECASE)
# TeX's symbol fonts without a Unicode map: pdfium gives the character code. OMS (CMSY) codes for the characters it
# can only mean as codes: control codes, digits and small letters (CMSY has no digits or small letters).
OMS = dict(enumerate(
    [
        "-", r"\cdot", r"\times", r"\ast", r"\div", r"\diamond", r"\pm", r"\mp", r"\oplus", r"\ominus", r"\otimes",
        r"\oslash", r"\odot", r"\bigcirc", r"\circ", r"\bullet", r"\asymp", r"\equiv", r"\subseteq", r"\supseteq",
        r"\le", r"\ge", r"\preceq", r"\succeq", r"\sim", r"\approx", r"\subset", r"\supset", r"\ll", r"\gg", r"\prec",
        r"\succ", r"\leftarrow", r"\to", r"\uparrow", r"\downarrow", r"\leftrightarrow", r"\nearrow", r"\searrow",
        r"\simeq", r"\Leftarrow", r"\Rightarrow", r"\Uparrow", r"\Downarrow", r"\Leftrightarrow", r"\nwarrow",
        r"\swarrow", r"\propto", "'", r"\infty", r"\in", r"\ni", r"\triangle", r"\triangledown", r"\not", r"\mapsto",
        r"\forall", r"\exists", r"\neg", r"\emptyset", r"\Re", r"\Im", r"\top", r"\bot", r"\aleph"
    ]))
OMS.update(zip(range(0x60, 0x7B), [
    r"\vdash", r"\dashv", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil", r"\{", r"\}", r"\langle", r"\rangle", "|",
    r"\|", r"\updownarrow", r"\Updownarrow", r"\backslash", r"\wr", r"\surd", r"\amalg", r"\nabla", r"\smallint",
    r"\sqcup", r"\sqcap", r"\sqsubseteq", r"\sqsupseteq", r"\S", r"\dagger", r"\ddagger"
]))
# OML (CMMI) codes below 0x20: Greek.
OML = dict(enumerate(
    [
        r"\Gamma", r"\Delta", r"\Theta", r"\Lambda", r"\Xi", r"\Pi", r"\Sigma", r"\Upsilon", r"\Phi", r"\Psi",
        r"\Omega", r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\zeta", r"\eta", r"\theta", r"\iota",
        r"\kappa", r"\lambda", r"\mu", r"\nu", r"\xi", r"\pi", r"\rho", r"\sigma", r"\tau", r"\upsilon", r"\phi",
        r"\chi"
    ]))
# OMX (CMEX and the extension fonts that follow it): delimiters in their sizes, and big operators. Other codes are
# pieces of delimiters built up, which do not read as one character: a run holding one is left as text.
OMX = {**dict(zip(range(0x10), [
    "(", ")", "[", "]", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil", r"\{", r"\}", r"\langle", r"\rangle", "|",
    r"\|", "/", r"\backslash"
])),
       **dict(zip(range(0x10, 0x20), [
           "(", ")", "(", ")", "[", "]", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil", r"\{", r"\}", r"\langle",
           r"\rangle", "/", r"\backslash"
       ])),
       **dict(zip(range(0x20, 0x30), [
           "(", ")", "[", "]", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil", r"\{", r"\}", r"\langle", r"\rangle",
           "/", r"\backslash", "/", r"\backslash"
       ])),
       **dict(zip(range(0x44, 0x62), [
           r"\langle", r"\rangle", r"\bigsqcup", r"\bigsqcup", r"\oint", r"\oint", r"\bigodot", r"\bigodot",
           r"\bigoplus", r"\bigoplus", r"\bigotimes", r"\bigotimes", r"\sum", r"\prod", r"\int", r"\bigcup",
           r"\bigcap", r"\biguplus", r"\bigwedge", r"\bigvee", r"\sum", r"\prod", r"\int", r"\bigcup", r"\bigcap",
           r"\biguplus", r"\bigwedge", r"\bigvee", r"\coprod", r"\coprod"
       ])),
       **dict.fromkeys(range(0x70, 0x75), r"\surd")}
# Unicode -> LaTeX.
GREEK = dict(zip(
    "αβγδεϵζηθϑικϰλμµνξπϖρϱσςτυφϕχψωΓΔΘΛΞΠΣΥϒΦΨΩ",
    [
        r"\alpha", r"\beta", r"\gamma", r"\delta", r"\varepsilon", r"\epsilon", r"\zeta", r"\eta", r"\theta",
        r"\vartheta", r"\iota", r"\kappa", r"\varkappa", r"\lambda", r"\mu", r"\mu", r"\nu", r"\xi", r"\pi",
        r"\varpi", r"\rho", r"\varrho", r"\sigma", r"\varsigma", r"\tau", r"\upsilon", r"\varphi", r"\phi", r"\chi",
        r"\psi", r"\omega", r"\Gamma", r"\Delta", r"\Theta", r"\Lambda", r"\Xi", r"\Pi", r"\Sigma", r"\Upsilon",
        r"\Upsilon", r"\Phi", r"\Psi", r"\Omega"
    ]))
SYMBOLS = {
    **GREEK, **dict(zip("ΑΒΕΖΗΙΚΜΝΟΡΤΧο", "ABEZHIKMNOPTXo")),
    **dict(zip("±∓×÷·⋅∗⋆∘◦•⊕⊖⊗⊘⊙∪∩⊔⊓∖∧∨¬∑∏∐∫∬∮∂∇∞∅∀∃∄ℓℏℜℑℵ⊤⊥†‡…⋯⋮⋱⟨⟩⌊⌋⌈⌉∥‖∣∤√♭♯",
               [
                   r"\pm", r"\mp", r"\times", r"\div", r"\cdot", r"\cdot", r"\ast", r"\star", r"\circ", r"\circ",
                   r"\bullet", r"\oplus", r"\ominus", r"\otimes", r"\oslash", r"\odot", r"\cup", r"\cap", r"\sqcup",
                   r"\sqcap", r"\setminus", r"\wedge", r"\vee", r"\neg", r"\sum", r"\prod", r"\coprod", r"\int",
                   r"\iint", r"\oint", r"\partial", r"\nabla", r"\infty", r"\emptyset", r"\forall", r"\exists",
                   r"\nexists", r"\ell", r"\hbar", r"\Re", r"\Im", r"\aleph", r"\top", r"\bot", r"\dagger",
                   r"\ddagger", r"\ldots", r"\cdots", r"\vdots", r"\ddots", r"\langle", r"\rangle", r"\lfloor",
                   r"\rfloor", r"\lceil", r"\rceil", r"\|", r"\|", r"\mid", r"\nmid", r"\surd", r"\flat", r"\sharp"
               ])),
    **dict(zip("≤≥≠≈∼≃≅≡∝≪≫∈∉∋⊂⊆⊃⊇⊊⊋≺≻⪯⪰≜≐⊨⊢⊣≲≳⩽⩾≍∡∠△▽□◇",
               [
                   r"\le", r"\ge", r"\ne", r"\approx", r"\sim", r"\simeq", r"\cong", r"\equiv", r"\propto", r"\ll",
                   r"\gg", r"\in", r"\notin", r"\ni", r"\subset", r"\subseteq", r"\supset", r"\supseteq",
                   r"\subsetneq", r"\supsetneq", r"\prec", r"\succ", r"\preceq", r"\succeq", r"\triangleq", r"\doteq",
                   r"\models", r"\vdash", r"\dashv", r"\lesssim", r"\gtrsim", r"\leqslant", r"\geqslant", r"\asymp",
                   r"\measuredangle", r"\angle", r"\triangle", r"\triangledown", r"\square", r"\diamond"
               ])),
    **dict(zip("→←↑↓↔⇒⇐⇔↦⟶⟵⟹⟸⟺↗↘⇀↪",
               [
                   r"\to", r"\leftarrow", r"\uparrow", r"\downarrow", r"\leftrightarrow", r"\Rightarrow",
                   r"\Leftarrow", r"\Leftrightarrow", r"\mapsto", r"\longrightarrow", r"\longleftarrow",
                   r"\Longrightarrow", r"\Longleftarrow", r"\Longleftrightarrow", r"\nearrow", r"\searrow",
                   r"\rightharpoonup", r"\hookrightarrow"
               ])),
    **dict(zip("ℝℕℤℚℂℙ", (rf"\mathbb{{{c}}}" for c in "RNZQCP"))),
    **dict(zip("ℒℋℱℰℳℬℐℛ", (rf"\mathcal{{{c}}}" for c in "LHFEMBIR"))),
    "−": "-", "′": "'", "″": "''", "‴": "'''", "{": r"\{", "}": r"\}", "\\": r"\setminus", "#": r"\#", "%": r"\%",
    "&": r"\&", "$": r"\$", "_": r"\_", "~": r"\sim", "^": r"\wedge", "∕": "/", "⁄": "/", "∶": ":", "≔": ":=",
    "∆": r"\Delta", "Ω": r"\Omega", "µ": r"\mu", "∣": r"\mid", "\u0338": r"\not",
}
SUPERSCRIPTS = dict(zip("0123456789+-−=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿⁱ"))
# Accents drawn over a letter: the character, and LaTeX's command.
ACCENTS = {"ˆ": r"\hat", "^": r"\hat", "˜": r"\tilde", "~": r"\tilde", "¯": r"\bar", "˙": r"\dot", "¨": r"\ddot",
           "´": r"\acute", "˘": r"\breve", "ˇ": r"\check", "→": r"\vec", "⃗": r"\vec"}
SUBSCRIPTS = dict(zip("0123456789+-−=()aeoxhklmnpst", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ"))
# Operator names written upright in a text font: LaTeX's commands, and others it writes with \operatorname.
OPERATORS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "coth", "exp",
    "log", "ln", "lg", "max", "min", "sup", "inf", "lim", "liminf", "limsup", "arg", "det", "dim", "ker", "deg",
    "gcd", "hom", "Pr"
}
OPERATOR_NAMES = OPERATORS | {
    "tr", "Tr", "diag", "sgn", "sign", "var", "Var", "cov", "Cov", "softmax", "argmax", "argmin", "erf", "rank",
    "span", "supp", "logit", "sigmoid", "relu", "ReLU", "KL"
}
PUNCTUATION = ".,;:"
FOOTNOTE_MARKS = {"*", r"\ast", r"\dagger", r"\ddagger"}
OPEN, CLOSE = "([{⟨⌊⌈", ")]}⟩⌋⌉"
# A character this much smaller than its line's body size, and raised or lowered this much (shares of the body
# size), is a superscript or subscript. TeX raises a superscript by about 0.36 of the size and lowers a subscript by
# 0.15 (0.25 under a superscript).
SCRIPT_SIZE = 0.88
SUPER_RISE = 0.18
SUB_DROP = 0.08
# A character within this share of a line's body size from its baseline, not going back left by more, is on the
# line (a script or a big operator, 0.4 more).
SAME_LINE = 0.6
# Characters further apart than this share of their size are not in one run of math (TeX's widest space, \quad, is
# 1): table cells on one line.
GAP = 1.5
# A path this thin (points, with its stroke) and at least this wide is a rule: a fraction bar, a radical's top.
RULE_HEIGHT = 1.5
RULE_WIDTH = 1.5
# A space before a script narrower than this share of the size is an italic letter's overhang, not a space.
ITALIC_GAP = 0.2


@dataclass
class _Char:
    text: str
    font: str  # without its subset prefix
    size: float
    left: float
    right: float
    y: float  # baseline
    role: int = 0  # 1 superscript, -1 subscript
    accent: str = ""  # an accent drawn over it

    @property
    def space(self) -> bool:
        return _is_space(self.text)

    @property
    def math_font(self) -> bool:
        return _font_class(self.font)[0]

    @property
    def extension(self) -> bool:
        return _font_class(self.font)[1]


def _is_space(ch: str) -> bool:
    """Python counts 0x1C-0x1F as spaces: here they are TeX symbol font codes (0x1C is ≪)."""
    return ch.isspace() and not "\x1c" <= ch <= "\x1f"


@cache
def _font_class(font: str) -> tuple[bool, bool, bool]:
    """(math font, extension font, TeX symbol font) by the font's name."""
    symbol = bool(re.match(r"^(CMSY|CMBSY)", font, re.IGNORECASE))
    return bool(MATH_FONT.match(font)), bool(EXTENSION.match(font)), symbol


@dataclass(eq=False)
class Span:
    """A run of math on a line: its characters, its box (page points, origin bottom left) and its LaTeX; and the
    patterns that find it in Docling's text (_pattern)."""

    run: list["_Char"] = field(repr=False)
    box: tuple[float, float, float, float]  # left, bottom, right, top
    latex: str

    @property
    def chars(self) -> str:
        return "".join(c.text for c in self.run if not c.space)

    @cached_property
    def pattern(self) -> re.Pattern:
        return _pattern(self.run)

    @cached_property
    def loose(self) -> re.Pattern | None:  # tried where the pattern finds nothing
        return _pattern(self.run, loose=True)


def _page_chars(page: pdfium.PdfPage) -> list[list[_Char]]:
    """The page's characters in lines (_lines), in page points from the crop box's corner. Characters not drawn
    upright are left out."""
    textpage = page.get_textpage()
    left, bottom, _, _ = page.get_cropbox()
    buf = ctypes.create_string_buffer(256)
    flags = ctypes.c_int()
    x, y = ctypes.c_double(), ctypes.c_double()
    box = [ctypes.c_double() for _ in range(4)]
    chars, pending = [], None
    for i in range(textpage.count_chars()):
        code = pdfium_c.FPDFText_GetUnicode(textpage, i)
        if pending is not None:  # UTF-16 surrogate pair
            code, pending = 0x10000 + ((pending - 0xD800) << 10) + (code - 0xDC00), None
        elif 0xD800 <= code <= 0xDBFF:
            pending = code
            continue
        ch = chr(code)
        if _is_space(ch):  # line breaks too: pdfium breaks lines at scripts and big operators (_lines)
            if chars and not chars[-1].space:
                chars.append(_Char(" ", "", 0, chars[-1].right, chars[-1].right, chars[-1].y))
            continue
        if abs(pdfium_c.FPDFText_GetCharAngle(textpage, i)) > 0.01:
            continue
        pdfium_c.FPDFText_GetFontInfo(textpage, i, buf, len(buf), ctypes.byref(flags))
        font = re.sub(r"^[A-Z]{6}\+", "", buf.value.decode("latin-1"))
        pdfium_c.FPDFText_GetCharOrigin(textpage, i, ctypes.byref(x), ctypes.byref(y))
        pdfium_c.FPDFText_GetCharBox(textpage, i, *(ctypes.byref(b) for b in box))  # left, right, bottom, top
        size = pdfium_c.FPDFText_GetFontSize(textpage, i)
        chars.append(_Char(ch, font, size, box[0].value - left, box[1].value - left, y.value - bottom))
    return [part for line in _lines(chars) for part in _split_at_gaps(line)]


def _lines(chars: list[_Char]) -> list[list[_Char]]:
    """Characters in visual lines, in pdfium's order: a character is on the line if it is near the baseline of the
    line's largest characters so far (scripts and big operators further than body text) and does not go back left.
    pdfium's own line breaks fall wherever a script or a big operator leaves the baseline."""
    lines: list[list[_Char]] = []
    line: list[_Char] = []
    size = base = last_left = 0.0
    for c in chars:
        if c.space:
            if line:
                line.append(c)
            continue
        full = not c.extension and c.size >= SCRIPT_SIZE * size
        reach = SAME_LINE * size if full else (SAME_LINE + 0.4) * size
        if line and abs(c.y - base) <= reach and c.left >= last_left - SAME_LINE * size:
            line.append(c)
        else:
            if line:
                lines.append(line[:-1] if line[-1].space else line)
            line, size, base = [c], 0.0, c.y
        if not c.extension and c.size >= SCRIPT_SIZE * size:
            size, base = max(size, c.size), c.y
        last_left = c.left
    if line:
        lines.append(line)
    return lines


def _accented(line: list[_Char]) -> list[_Char]:
    """Accent characters drawn over the letter beside them (pdfium has them before or after it) set on it."""
    out = list(line)
    for k, c in enumerate(line):
        if c.text not in ACCENTS:
            continue
        centre = (c.left + c.right) / 2
        for n in (k - 1, k + 1):
            if 0 <= n < len(line) and not line[n].space and line[n].text not in ACCENTS and not line[n].accent:
                letter = line[n]
                slack = 0.2 * letter.size
                if letter.left - slack <= centre <= letter.right + slack and c.y >= letter.y:
                    letter.accent = c.text
                    out.remove(c)
                    break
    return out


def _split_at_gaps(line: list[_Char]) -> list[list[_Char]]:
    """A line cut where characters are further apart than any space in math: table cells on one line."""
    parts, last = [[]], None
    for c in line:
        if not c.space:
            if last is not None and c.left - last.right > GAP * max(c.size, last.size):
                parts.append([])
            last = c
        parts[-1].append(c)
    return [p for p in parts if any(not c.space for c in p)]


def _body(line: list[_Char]) -> tuple[float, float]:
    """A line's body size and baseline: the commonest size among its largest characters (not big operators or
    delimiters, which hang from the baseline), and those characters' median baseline."""
    chars = [c for c in line if not c.space and not c.extension] or [c for c in line if not c.space]
    top = max(c.size for c in chars)
    sizes = [round(c.size, 1) for c in chars if c.size >= 0.8 * top]
    size = max(set(sizes), key=sizes.count)
    return size, median(c.y for c in chars if abs(c.size - size) <= 0.1 * size)


def _scripts(chars: list[_Char]) -> list[_Char]:
    """Marks each script against the characters' body size and baseline, and returns them without the spaces pdfium
    puts before a script for the gap an italic letter leaves: a script is not apart from its base."""
    size, base = _body(chars)
    prev = None
    for c in chars:
        if c.space or c.extension:
            continue
        if c.size <= SCRIPT_SIZE * size:
            rise = (c.y - base) / size
            c.role = 1 if rise >= SUPER_RISE else -1 if rise <= -SUB_DROP else 0
            if not c.role and prev is not None and prev.role and c.size <= prev.size:
                c.role = prev.role  # on a script, near the baseline: the script's own script (L^2 in _{L^2(D)})
        if prev is not None and prev.role and not c.role and _is_prime(c) and c.size <= prev.size:
            c.role = prev.role  # a prime on a script's letter (x′ in a subscript)
        prev = c
    return [c for k, c in enumerate(chars)
            if not (c.space and 0 < k < len(chars) - 1 and chars[k + 1].role
                    and chars[k + 1].left - chars[k - 1].right < ITALIC_GAP * size)]


def _symbol_code(c: _Char) -> bool:
    """A character of TeX's symbol font (CMSY) that pdfium gives as its code: one the font has no Unicode form for
    (the font has none of these ASCII characters; braces, bar and backslash it has)."""
    return _font_class(c.font)[2] and (
        ord(c.text) < 0x30 and c.text not in "-*" or c.text.isdigit() or c.text in ":;<=>?@[]^_`"
        or "a" <= c.text <= "z")


def _fraction(chars: list[_Char], i: int, rules: "_Rules") -> tuple[int, int] | None:
    """(end of numerator, end of denominator) if chars[i:] starts a fraction set in a line (\\frac in text): a raised
    group, then a lowered one, with a rule between them as wide as they are. Without the rule they are a base's
    superscript and subscript."""
    if chars[i].role != 1:
        return None
    j = i
    while j < len(chars) and chars[j].role == 1:
        j += 1
    k = j
    while k < len(chars) and chars[k].role == -1:
        k += 1
    if k == j:
        return None
    top, bottom = [c for c in chars[i:j] if not c.space], [c for c in chars[j:k] if not c.space]
    left, right = min(c.left for c in top + bottom), max(c.right for c in top + bottom)
    slack = 0.3 * max(c.size for c in top + bottom)
    if any(r_left <= left + slack and r_right >= right - slack and max(c.y for c in bottom) < y < min(c.y for c in top)
           for r_left, r_right, y in rules.get()):
        return j, k
    return None


def _radicand(chars: list[_Char], i: int, rules: "_Rules") -> int | None:
    """The end of the radicand if chars[i] is a radical sign with its rule over the characters after it."""
    c = chars[i]
    if _symbol(c) != r"\surd":
        return None
    slack = 0.3 * c.size
    for r_left, r_right, y in rules.get():
        if abs(r_left - c.right) <= slack and y > c.y:
            k = i + 1
            while k < len(chars) and (chars[k].space or (chars[k].left + chars[k].right) / 2 < r_right):
                k += 1
            return k if k > i + 1 else None
    return None


class _Rules:
    """A page's thin horizontal rules (fraction bars, radical signs' rules) as (left, right, y), read when first
    needed."""

    def __init__(self, page: pdfium.PdfPage | None, rules: list[tuple[float, float, float]] | None = None):
        self.page, self.rules = page, rules

    def get(self) -> list[tuple[float, float, float]]:
        if self.rules is None:
            left, bottom, _, _ = self.page.get_cropbox()
            self.rules = []
            for obj in self.page.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_PATH,), max_depth=3):
                l, b, r, t = obj.get_bounds()
                if t - b <= RULE_HEIGHT and r - l >= RULE_WIDTH:
                    self.rules.append((l - left, r - left, (b + t) / 2 - bottom))
        return self.rules


def _is_prime(c: _Char) -> bool:
    if _symbol_code(c):
        return c.text == "0"
    return c.text in "′″‴'"


def _letter(c: _Char) -> bool:
    return unicodedata.normalize("NFKC", c.text).isalpha() and not c.extension


def _alnum(c: _Char) -> bool:
    return _letter(c) or c.text.isdigit()


def _words(line: list[_Char]) -> dict[int, str]:
    """Runs of letters in text fonts (not scripts): index of each letter -> the run's text."""
    words, i = {}, 0
    while i < len(line):
        c = line[i]
        if c.text.isalpha() and not c.math_font and c.role == 0:
            j = i
            while j < len(line) and line[j].text.isalpha() and not line[j].math_font and line[j].role == 0:
                j += 1
            word = "".join(c.text for c in line[i:j])
            words.update(dict.fromkeys(range(i, j), word))
            i = j
        else:
            i += 1
    return words


def _kinds(line: list[_Char], math_punctuation: bool, rules: _Rules) -> list[str]:
    """Per character: "a" anchors math, "m" can be part of it, "t" is text, " " a space."""
    words = _words(line)
    kinds = []
    for i, c in enumerate(line):
        if c.space:
            kinds.append(" ")
        elif c.role:
            kinds.append("m")  # decided below, with its base
        elif c.math_font:
            kinds.append("m" if c.text in PUNCTUATION else "a")
        elif i in words:
            kinds.append("w:" + words[i])
        elif (c.text.isdigit() or c.text in "+-=<>/*()[]{}|!'" or c.text in PUNCTUATION or c.text in SYMBOLS
              or unicodedata.category(c.text) == "Sm"):
            kinds.append("m")
        else:
            kinds.append("t")
    # Words: an operator name before math, or one upright letter against math ("d" in dx), is math; others are text.
    i = 0
    while i < len(line):
        if not kinds[i].startswith("w:"):
            i += 1
            continue
        word = kinds[i][2:]
        j = i + len(word)
        after = next((k for k in kinds[j:] if k != " "), "t")
        touching = ((i and kinds[i - 1] in "am" and line[i - 1].text not in PUNCTUATION)
                    or (j < len(line) and kinds[j] in "am" and line[j].text not in PUNCTUATION))
        math = (word in OPERATOR_NAMES and after in "am") or (len(word) == 1 and touching)
        kinds[i:j] = ["m" if math else "t"] * len(word)
        i = j
    # A fraction (_fraction) is math. Scripts are, anchoring it, when their base is math, a number, a closing
    # bracket or a single letter, or when they hold a math font's character (Pe_{H,ε}). Footnote marks on words
    # are text even when printed in a math symbol font.
    i = 0
    while i < len(line):
        if not line[i].role:
            i += 1
            continue
        fraction = _fraction(line, i, rules)
        if fraction:
            kinds[i:fraction[1]] = ["a" if any(_alnum(c) for c in line[i:fraction[1]]) else "m"] * (fraction[1] - i)
            i = fraction[1]
            continue
        j = i
        while j < len(line) and line[j].role:
            j += 1
        base = i - 1
        script = "".join(c.text for c in line[i:j])
        if base < 0 or kinds[base] == " ":
            kind = "t"
        elif (kinds[base] == "a" or line[base].text in CLOSE
              or line[base].text.isdigit() and re.search(r"[\d+\-−]", script)
              or kinds[base] == "m" and line[base].text.isalpha()):
            kind = "a"
        elif (kinds[base] == "t" and line[base].text.isalpha()
              and all(c.role == 1 and _symbol(c) in FOOTNOTE_MARKS for c in line[i:j])):
            kind = "t"
        elif any(c.math_font for c in line[i:j]):
            kind = "a"
            while base >= 0 and kinds[base] == "t" and line[base].text.isalpha():
                kinds[base] = "m"
                base -= 1
        else:
            kind = "t"
        if all(_is_prime(c) for c in line[i:j]) and kind == "t" and kinds[base] in "am":
            kind = "m"
        kinds[i:j] = [kind] * (j - i)
        i = j
    # Where math sets its commas and periods in its own font (TeX's do), punctuation in a text font ends a run:
    # "$x$, $y$" are two runs, "$x, y$" one.
    if math_punctuation:
        for k, c in enumerate(line):
            if c.text in ",;." and not c.math_font and not c.role:
                kinds[k] = "t"
    return kinds


def _trimmed(line: list[_Char], kinds: list[str], start: int, end: int) -> tuple[int, int]:
    """A run's ends: without spaces, punctuation and hyphens, nor a bracket at an end not closed (or opened) inside
    it. A bracket inside it not closed or opened, with a space on its outer side, is text's: the run is cut there,
    keeping the side with more of it ("(t+1)d² (t" is "(t+1)d²")."""
    while start < end:
        first, last = line[start], line[end - 1]
        if first.space or first.text in PUNCTUATION or first.text == "-" and start + 1 < end and line[start + 1].space:
            start += 1
            continue
        if last.space or last.text in PUNCTUATION + "-" and kinds[end - 1] != "a":
            end -= 1
            continue
        k = _unmatched(line, start, end)
        if k is None:
            break
        if k == start:
            start += 1
        elif k == end - 1:
            end -= 1
        elif line[k].text in OPEN and line[k - 1].space or line[k].text in CLOSE and line[k + 1].space:
            if k - start >= end - k:
                end = k
            else:
                start = k + 1
        else:
            break
    return start, end


def _unmatched(line: list[_Char], start: int, end: int) -> int | None:
    """The first bracket in line[start:end] not closed or opened inside it."""
    opened: list[int] = []
    for k in range(start, end):
        t = line[k].text
        if t in OPEN:
            opened.append(k)
        elif t in CLOSE:
            if opened and line[opened[-1]].text == OPEN[CLOSE.index(t)]:
                opened.pop()
            else:
                return k
    return opened[0] if opened else None


def _symbol(c: _Char) -> str | None:
    """One character as LaTeX; None when it cannot be read (a piece of a built-up delimiter, a private-use code)."""
    ch, code = c.text, ord(c.text)
    if c.extension:
        if ch in SYMBOLS and code > 0x7F:
            return SYMBOLS[ch]
        return OMX.get(code)
    if _symbol_code(c):
        return OMS.get(code)
    if (code < 0x20 or ch in "@`") and c.font[:4].upper() == "CMMI":
        return OML.get(code) or {"@": r"\partial", "`": r"\ell"}.get(ch)
    style = ""
    if 0x1D400 <= code <= 0x1D7FF:  # mathematical alphanumerics: a style and a letter, digit or Greek letter
        name = unicodedata.name(ch, "")
        ch = unicodedata.normalize("NFKC", ch)
        styles = (("DOUBLE-STRUCK", r"\mathbb"), ("FRAKTUR", r"\mathfrak"), ("SCRIPT", r"\mathcal"),
                  ("SANS-SERIF", r"\mathsf"), ("MONOSPACE", r"\mathtt"))
        style = next((s for key, s in styles if key in name), "")
        if not style and "BOLD" in name:
            style = r"\boldsymbol" if "ITALIC" in name or ch in GREEK else r"\mathbf"
    elif ch.isascii() and ch.isalpha() and c.math_font:
        style = (r"\mathcal" if CALLIGRAPHIC.match(c.font) and ch.isupper() else r"\mathbb" if BLACKBOARD.match(c.font)
                 else r"\mathfrak" if FRAKTUR.match(c.font) else r"\mathscr" if SCRIPT.match(c.font)
                 else r"\boldsymbol" if BOLD.search(c.font) else "")
    elif ch in GREEK and c.math_font and BOLD.search(c.font):
        style = r"\boldsymbol"
    elif ch.isascii() and ch.isalnum() and BOLD.search(c.font) and not c.math_font:
        style = r"\mathbf"
    token = SYMBOLS.get(ch, ch)
    if unicodedata.category(token[0]) in ("Cc", "Co", "Cs", "Cn"):
        return None
    return f"{style}{{{token}}}" if style else token


def _tokens(chars: list[_Char], kinds: list[str] | None = None) -> list[str] | None:
    """LaTeX tokens of a run of characters on one level (scripts are written by _latex)."""
    out, i = [], 0
    while i < len(chars):
        c = chars[i]
        if c.space:
            i += 1
            continue
        if c.text.isalpha() and c.text.isascii() and not c.math_font and not BOLD.search(c.font) and not c.accent:
            j = i
            while (j < len(chars) and chars[j].text.isalpha() and chars[j].text.isascii() and not chars[j].math_font
                   and not chars[j].accent):
                j += 1
            word = "".join(ch.text for ch in chars[i:j])
            if word in OPERATORS:
                out.append("\\" + word)
            elif word in OPERATOR_NAMES:
                out.append(rf"\operatorname{{{word}}}")
            elif len(word) == 1 and ITALIC.search(c.font):
                out.append(word)
            else:
                out.append(rf"\mathrm{{{word}}}")
            i = j
            continue
        token = "'" if _is_prime(c) else _symbol(c)
        if token is None:
            return None
        out.append(f"{ACCENTS[c.accent]}{{{token}}}" if c.accent else token)
        i += 1
    return out


def _latex(chars: list[_Char], rules: _Rules) -> str | None:
    """A run of math as LaTeX: base characters, fractions, and each script group as ^{...} or _{...}, written as a
    run of its own (its scripts are found against its own size and baseline: f_{L_t}). A subscript goes before the
    superscript stacked with it, as LaTeX has it."""
    parts: list[tuple[str, str]] = []  # (kind: "", "^" or "_", LaTeX)
    i = 0
    while i < len(chars):
        c = chars[i]
        if c.role and _is_prime(c):  # x′: a prime is written x', not as a superscript
            parts.append(("", "'"))
            i += 1
            continue
        fraction = _fraction(chars, i, rules)
        if fraction:
            j, k = fraction
            top = _latex(_scripts([replace(ch, role=0) for ch in chars[i:j]]), rules)
            bottom = _latex(_scripts([replace(ch, role=0) for ch in chars[j:k]]), rules)
            if top is None or bottom is None:
                return None
            parts.append(("", rf"\frac{{{top}}}{{{bottom}}}"))
            i = k
            continue
        radicand = _radicand(chars, i, rules)
        if radicand:
            inner = _latex(chars[i + 1:radicand], rules)
            if inner is None:
                return None
            parts.append(("", rf"\sqrt{{{inner}}}"))
            i = radicand
            continue
        j = i + 1
        while j < len(chars) and chars[j].role == c.role and not _radicand(chars, j, rules):
            j += 1
        if c.role:
            group = [replace(ch, role=0) for ch in chars[i:j]]
            inner = _latex(_scripts(group), rules)
            if inner is None:
                return None
            parts.append(("^" if c.role > 0 else "_", "{" + inner + "}"))
        else:
            tokens = _tokens(chars[i:j])
            if tokens is None:
                return None
            parts.append(("", _joined_tokens(tokens)))
        i = j
    for k in range(len(parts) - 1):
        if parts[k][0] == "^" and parts[k + 1][0] == "_":
            parts[k], parts[k + 1] = parts[k + 1], parts[k]
    # A second script of a kind on one base (x_t_F, where the PDF's ‖ is a drawn line), or a prime after a
    # superscript, gets an empty base of its own: LaTeX allows one of each.
    out, used = [], set()
    for kind, text in parts:
        if kind == "" and not text.startswith("'"):
            used = set()
        elif (kind or "^") in used:
            out.append("{}")
            used = set()
        if kind:
            used.add(kind)
        elif text != "'":
            used = set()
        out.append(kind + text)
    return _joined_tokens(out)


def _joined_tokens(tokens: list[str]) -> str:
    out = ""
    for t in tokens:
        if re.search(r"\\[A-Za-z]+$", out) and re.match(r"[A-Za-z]", t):
            out += " "
        out += t
    return out


def _pattern(chars: list[_Char], loose: bool = False) -> re.Pattern | None:
    """Finds the run in Docling's text: its characters in order with any spaces between, where a character pdfium
    reads as a code may read as its symbol, and not inside a longer word or number.

    loose: a character inside the run other than an ASCII letter or digit may be any one character, or none
    (docling-parse reads some math glyphs as others, or drops them: "ϵ ∈ (0, 1)" as "∈ ∈ (0, 1)"). None when that
    would leave fewer than two letters or digits to find the run by, or would change nothing."""
    ink = [c for c in chars if not c.space]
    if loose:
        exact = [c for c in ink if unicodedata.normalize("NFKC", c.text).isascii() and c.text.isalnum()]
        if len(exact) < 2 or all(c in exact for c in ink[1:-1]):
            return None
    parts = []
    for c in ink:
        if loose and c is not ink[0] and c is not ink[-1] and not (
                unicodedata.normalize("NFKC", c.text).isascii() and c.text.isalnum()):
            parts.append((c.role, r"\S?"))
            continue
        alternatives = {c.text, unicodedata.normalize("NFKC", c.text)}
        if ord(c.text) > 0xFFFF:  # docling-parse writes a character outside the BMP by its glyph name: "u1D44E"
            alternatives |= {f"u{ord(c.text):04X}", f"uni{ord(c.text):04X}"}
        if _is_prime(c):
            alternatives |= {"′", "'", "0"}
        symbol = _symbol(c)
        alternatives |= {u for u, latex in SYMBOLS.items() if latex == symbol}
        if symbol and len(symbol) == 1:
            alternatives.add(symbol)  # the minus as a hyphen
        scripts = SUPERSCRIPTS if c.role > 0 else SUBSCRIPTS if c.role < 0 else {}
        alternatives |= {scripts[a] for a in list(alternatives) if a in scripts}  # docling-parse writes x² for x^2
        part = "(?:" + "|".join(map(re.escape, sorted(alternatives, key=len, reverse=True))) + ")"
        if c.accent:  # docling-parse has the accent before or after its letter
            forms = {c.accent, unicodedata.normalize("NFKC", c.accent).strip()} - {""}
            accent = "(?:" + "|".join(map(re.escape, forms)) + ")"
            part = rf"(?:{accent}\s*{part}|{part}\s*{accent})"
        parts.append((c.role, part))
    runs: list[tuple[int, str]] = []  # characters of one role, joined
    for role, part in parts:
        if runs and runs[-1][0] == role:
            runs[-1] = (role, runs[-1][1] + r"\s*" + part)
        else:
            runs.append((role, part))
    joined, k = [], 0
    while k < len(runs):
        role, run = runs[k]
        if role and k + 1 < len(runs) and runs[k + 1][0] == -role:  # stacked scripts, in either order
            joined.append(rf"(?:{run}\s*{runs[k + 1][1]}|{runs[k + 1][1]}\s*{run})")
            k += 2
        else:
            joined.append(run)
            k += 1
    body = r"\s*".join(joined)
    head = r"(?<![\w])" if chars[0].text.isalnum() else ""
    tail = r"(?![\w])" if chars[-1].text.isalnum() else ""
    return re.compile(head + body + tail)


def page_spans(page: pdfium.PdfPage) -> list[Span]:
    """The runs of math on a page, in pdfium's order."""
    lines = _page_chars(page)
    math_punctuation = any(c.math_font and c.text in ",." for line in lines for c in line)
    rules = _Rules(page)
    return [span for line in lines for span in line_spans(line, math_punctuation, rules)]


def line_spans(line: list[_Char], math_punctuation: bool, rules: _Rules) -> list[Span]:
    """The runs of math on one line of characters. math_punctuation: the page's math sets commas and periods in a
    math font (_kinds)."""
    spans = []
    line = _scripts(_accented(line))
    kinds = _kinds(line, math_punctuation, rules)
    i = 0
    while i < len(line):
        if kinds[i] == "t":
            i += 1
            continue
        j = i
        while j < len(line) and kinds[j] != "t":
            j += 1
        start, end = _trimmed(line, kinds, i, j)
        i = j
        # Math worth writing has a letter or a script: a bullet, an arrow, "0.91 ± 0.02" read as they are.
        if "a" not in kinds[start:end] or not any(c.role or _letter(c) for c in line[start:end]):
            continue
        chars = line[start:end]
        latex = _latex(chars, rules)
        if not latex:
            continue
        ink = [c for c in chars if not c.space]
        size = max(c.size for c in ink)
        box = (min(c.left for c in ink), min(c.y for c in ink) - 0.3 * size,
               max(c.right for c in ink), max(c.y for c in ink) + 0.8 * size)
        spans.append(Span(chars, box, latex))
    return spans


def splice(text: str, spans: list[Span]) -> tuple[str, list[Span]]:
    """The text with each span found in it written as \\(LaTeX\\); and the spans found. Spans are looked for in
    order, each after the one before (or anywhere not yet taken, when the text has them in another order); those
    not found, again by their loose patterns."""
    taken: list[tuple[int, int, Span]] = []
    for loose in (False, True):
        cursor = 0
        for span in spans:
            pattern = span.loose if loose else span.pattern
            if pattern is None or any(s is span for _, _, s in taken):
                continue
            found = None
            for start in (cursor, 0):
                for m in pattern.finditer(text, start):
                    if not any(m.start() < b and a < m.end() for a, b, _ in taken):
                        found = m
                        break
                if found:
                    break
            if found:
                taken.append((found.start(), found.end(), span))
                cursor = found.end()
    for a, b, span in sorted(taken, key=lambda t: t[0], reverse=True):
        text = text[:a] + rf"\({span.latex}\)" + text[b:]
    return text, [s for _, _, s in taken]


def _centre_in(span: Span, box: BoundingBox) -> bool:
    x, y = (span.box[0] + span.box[2]) / 2, (span.box[1] + span.box[3]) / 2
    return box.l <= x <= box.r and box.b <= y <= box.t


TEXT_LABELS = {DocItemLabel.TEXT, DocItemLabel.PARAGRAPH, DocItemLabel.LIST_ITEM, DocItemLabel.CAPTION,
               DocItemLabel.FOOTNOTE, DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE}


def rewrite(result: ConversionResult, pdf_path: Path) -> int:
    """Inline math in the text of the result's text blocks and table cells written as \\(LaTeX\\). Returns the
    number of runs written."""
    doc = result.document
    targets: dict[int, list[tuple[BoundingBox, TextItem | TableCell, ProvenanceItem | None]]] = {}
    for item, _ in doc.iterate_items():
        if isinstance(item, TextItem) and item.label in TEXT_LABELS and item.prov:
            for prov in item.prov:
                height = doc.pages[prov.page_no].size.height
                targets.setdefault(prov.page_no, []).append((prov.bbox.to_bottom_left_origin(height), item, prov))
        elif isinstance(item, TableItem) and item.prov:
            page = item.prov[0].page_no
            height = doc.pages[page].size.height
            for cell in item.data.table_cells:
                if cell.bbox is not None and cell.text:
                    targets.setdefault(page, []).append((cell.bbox.to_bottom_left_origin(height), cell, None))
    if not targets:
        return 0
    written = 0
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        for page_no, entries in targets.items():
            page = pdf[page_no - 1]
            if page.get_rotation():
                continue
            spans = page_spans(page)
            for box, target, prov in entries:
                inside = [s for s in spans if _centre_in(s, box)]
                if not inside:
                    continue
                regions = target.prov if isinstance(target, TextItem) else ()
                start, end = 0, len(target.text)
                if prov is not None and len(regions) > 1:
                    start, end = prov.charspan
                text = target.text[start:end]
                new, used = splice(text, inside)
                if not used:
                    continue
                target.text = target.text[:start] + new + target.text[end:]
                if prov is not None:
                    # The adapter slices a merged text item by these ranges, one block per region.
                    prov.charspan = (start, start + len(new))
                    delta = len(new) - len(text)
                    for other in regions:
                        a, b = other.charspan
                        if other is not prov and a >= end:
                            other.charspan = (a + delta, b + delta)
                spans = [s for s in spans if s not in used]
                written += len(used)
    finally:
        pdf.close()
    return written
