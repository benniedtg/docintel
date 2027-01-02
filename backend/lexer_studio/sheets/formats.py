"""A spreadsheet's stored values as its cells show them."""

import operator
import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Context, Decimal
from functools import lru_cache


class CellFormat:
    """Shows a value as an Excel number format does: 1200.5 as "$1,200.50", 46082 as "1 March 2026".

    As Excel in English, but for what depends on the reader's own computer: a date in the computer's short form is written
    2026-03-01, which means the same everywhere, and a number in no format keeps its digits however narrow its column is.
    A fraction ("1 1/2") is written as a decimal.
    """

    _TOKEN = re.compile(
        r'"[^"]*"|\\.|_.|\*.|\[[^\]]*\]|General|AM/PM|A/P|E[+-]|y+|m+|d+|h+|s+(?:\.0+)?|.', re.IGNORECASE | re.DOTALL
    )
    _CONDITION = re.compile(r"\[(<=|>=|<>|<|>|=)(-?[0-9.]+)\]")
    _COMPARE = {
        "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "=": operator.eq, "<>": operator.ne,
    }
    _CURRENCY = re.compile(r"\[\$([^\]-]*)(?:-[^\]]*)?\]")
    _MOMENT = re.compile(r"y+|m+|d+|h+|s+(?:\.0+)?|am/pm|a/p|\[(?:h+|m+|s+)\]", re.IGNORECASE)
    _PLACES = frozenset("0#?")
    _MONTHS = (
        "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
        "December",
    )
    _DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    _LOCAL = {"mm-dd-yy": "yyyy-mm-dd", "m/d/yy h:mm": "yyyy-mm-dd h:mm"}  # built-in ones that Excel shows as the computer does
    _EXACT = Context(prec=15)  # the digits that Excel keeps
    _ROUNDING = Context(prec=300, rounding=ROUND_HALF_UP)
    _LENGTH = 255  # of the longest code that Excel takes
    _LONGEST = Decimal(10) ** 15  # a number from here on is written with an exponent
    _DAYS_IN_ALL = 2957000  # up to the end of the year 9995: Excel stops four years later

    def __init__(self, code: str, from_1904: bool = False):
        """`from_1904`: the workbook counts its days from 1904, as old Macs did."""
        self._from_1904 = from_1904
        self._sections: list[list[str]] = [[]]  # for numbers above zero, below zero, zero, and text
        for token in self._TOKEN.findall(self._LOCAL.get(code, code if len(code) <= self._LENGTH else "General")):
            if token == ";":
                self._sections.append([])
            else:
                self._sections[-1].append(token)

    @classmethod
    @lru_cache(maxsize=1024)
    def of(cls, code: str, from_1904: bool = False) -> "CellFormat":
        return cls(code, from_1904)

    def show(self, value: str | bool | Decimal) -> str:
        if isinstance(value, bool):
            return str(value).upper()
        if isinstance(value, str):
            return self._text(value)
        value = self._EXACT.plus(value)
        tokens, signed = self._section(value)
        moments = [t for t in tokens if self._MOMENT.fullmatch(t)]
        if not tokens:  # an empty section hides the number
            return ""
        if "@" in tokens or any(t.lower() == "general" for t in tokens):
            shown = "".join(
                self._general(abs(value)) if t == "@" or t.lower() == "general" else self._literal(t) for t in tokens
            )
        elif moments and not self._PLACES.intersection(tokens):
            return self._date(tokens, value)
        else:
            shown = self._number(tokens, abs(value))
        minus = "-" if signed and value < 0 and re.search("[1-9]", shown) else ""
        return minus + " ".join(shown.split())

    def _text(self, value: str) -> str:
        tokens = self._sections[-1]
        if "@" not in tokens:
            return value.strip()
        return "".join(value if t == "@" else self._literal(t) for t in tokens).strip()

    def _section(self, value: Decimal) -> tuple[list[str], bool]:
        """The section that shows the number, and whether a minus goes before it: the one for negative numbers brings its own."""
        sections = self._sections[:3]
        if len(sections) > 1 and "@" in sections[-1]:
            sections = sections[:-1]
        if len(sections) == 1:
            return sections[0], True
        conditions = [next(filter(None, map(self._CONDITION.fullmatch, tokens)), None) for tokens in sections]
        for n, (tokens, condition) in enumerate(zip(sections, conditions, strict=True)):
            if condition is not None:
                if self._COMPARE[condition[1]](value, Decimal(condition[2])):
                    return tokens, True
            elif n == 0 and (value > 0 or (value == 0 and len(sections) == 2)):
                return tokens, True
            elif n == 1 and value < 0:
                return tokens, False
        return sections[-1], True

    def _number(self, tokens: Sequence[str], size: Decimal) -> str:
        places = [i for i, t in enumerate(tokens) if t in self._PLACES]
        if not places:
            return "".join(map(self._literal, tokens))
        if size >= self._LONGEST or "/" in tokens:  # a fraction
            return self._general(size)
        point = next((i for i, t in enumerate(tokens) if t == "."), len(tokens))
        power = next((i for i, t in enumerate(tokens) if t[0] in "Ee" and t[1:] in ("+", "-")), len(tokens))
        whole = [i for i in places if i < min(point, power)]
        decimals = [i for i in places if point < i < power]
        size = size.scaleb(2 * tokens.count("%"))
        for end in {part[-1] for part in (whole, whole + decimals) if part}:  # a comma right after the digits divides by 1,000
            while end + 1 < len(tokens) and tokens[end + 1] == ",":
                size, end = size.scaleb(-3), end + 1
        exponent = 0
        if power < len(tokens) and size:
            step = max(len(whole), 1)
            exponent = size.adjusted() // step * step
            if self._rounded(size.scaleb(-exponent), len(decimals)) >= 10 ** step:
                exponent += step
            size = size.scaleb(-exponent)
        digits, _, fraction = f"{self._rounded(size, len(decimals)):f}".partition(".")
        grouped = any(t == "," and whole[0] < i < whole[-1] for i, t in enumerate(tokens)) if whole else False
        shown = self._filled(tokens, whole, digits.lstrip("0"), grouped)
        for n, i in enumerate(decimals):
            shown[i] = fraction[n] if tokens[i] == "0" or fraction[n:].strip("0") else ""
        if power < len(tokens):
            shown[power] = "E" + ("-" if exponent < 0 else "+" if tokens[power][1] == "+" else "")
            shown |= self._filled(tokens, [i for i in places if i > power], str(abs(exponent)).lstrip("0"), False)
        if point < len(tokens):
            shown[point] = "." if any(shown[i] for i in decimals) else ""
        return "".join(shown.get(i, "" if t == "," else self._literal(t)) for i, t in enumerate(tokens))

    @classmethod
    def _rounded(cls, size: Decimal, decimals: int) -> Decimal:
        return size.quantize(Decimal(1).scaleb(-decimals), context=cls._ROUNDING)

    @staticmethod
    def _filled(tokens: Sequence[str], places: list[int], digits: str, grouped: bool) -> dict[int, str]:
        """The digits put in their places from the right: the first place takes all that are left."""
        shown, count = {}, 0
        for i in reversed(places):
            take = len(digits) if i == places[0] else 1
            here, digits = digits[max(len(digits) - take, 0):], digits[:max(len(digits) - take, 0)]
            shown[i] = ""
            for digit in reversed(here or ("0" if tokens[i] == "0" else "")):
                shown[i] = digit + ("," if grouped and count and count % 3 == 0 else "") + shown[i]
                count += 1
        return shown

    @classmethod
    def _general(cls, size: Decimal) -> str:
        if size and not Decimal("0.0001") <= size < cls._LONGEST:
            mantissa, _, power = f"{size:.5E}".partition("E")
            return f"{mantissa.rstrip('0').rstrip('.')}E{int(power):+03d}"
        shown = f"{cls._rounded(size, max(10 - len(str(int(size))), 2)):f}"
        return shown.rstrip("0").rstrip(".")

    def _date(self, tokens: Sequence[str], value: Decimal) -> str:
        if not 0 <= value < self._DAYS_IN_ALL:
            return ("-" if value < 0 else "") + self._general(abs(value))
        finest = max((len(t.partition(".")[2]) for t in tokens if t[0] in "sS"), default=0)
        seconds = self._rounded(value * 86400, min(finest, 3))
        whole = int(seconds)
        # Excel counts a 29 February 1900 that never was: the days before it are one further from the start.
        start = datetime(1904, 1, 1) if self._from_1904 else datetime(1899, 12, 31 if value < 60 else 30)
        at = start + timedelta(seconds=whole)
        half_day = any(t.lower() in ("am/pm", "a/p") for t in tokens)
        kinds = [t.lower().strip("[]")[0] if self._MOMENT.fullmatch(t) else "" for t in tokens]
        shown = []
        for i, (token, kind) in enumerate(zip(tokens, kinds, strict=True)):
            n, text = len(token.partition(".")[0]), token.lower()
            if not kind:
                shown.append(self._literal(token))
            elif token[0] == "[":  # time past a day: [h]:mm shows 30:00
                shown.append(f"{whole // {'h': 3600, 'm': 60, 's': 1}[kind]:0{n - 2}d}")
            elif kind == "y":
                shown.append(f"{at.year % 100:02d}" if n < 3 else f"{at.year}")
            elif kind == "m" and n < 3 and self._minutes(kinds, i):
                shown.append(f"{at.minute:0{n}d}")
            elif kind == "m":
                name = self._MONTHS[at.month - 1]
                shown.append(f"{at.month:0{n}d}" if n < 3 else name[:3] if n == 3 else name[:1] if n == 5 else name)
            elif kind == "d":
                name = self._DAYS[at.weekday()]
                shown.append(f"{at.day:0{n}d}" if n < 3 else name[:3] if n == 3 else name)
            elif kind == "h":
                shown.append(f"{(at.hour % 12 or 12) if half_day else at.hour:0{min(n, 2)}d}")
            elif kind == "s":
                part = f"{seconds % 1:.{finest}f}"[1:] if "." in token else ""
                shown.append(f"{at.second:0{min(n, 2)}d}{part}")
            else:
                shown.append(("am" if at.hour < 12 else "pm")[:1 if text == "a/p" else 2].upper())
        return " ".join("".join(shown).split())

    @staticmethod
    def _minutes(kinds: list[str], i: int) -> bool:
        """An m is the minutes after the hours or before the seconds, and a month anywhere else."""
        before = next((k for k in reversed(kinds[:i]) if k), "")
        after = next((k for k in kinds[i + 1:] if k), "")
        return before == "h" or after == "s"

    @classmethod
    def _literal(cls, token: str) -> str:
        if token[0] == '"':
            return token.strip('"')
        if token[0] == "\\":
            return token[1:]
        if token[0] == "_":  # the width of the next character
            return " "
        if token[0] == "*" and len(token) > 1:  # fills the column with the next character
            return ""
        if token[0] == "[" and len(token) > 1:  # a currency, or a colour, condition or language
            found = cls._CURRENCY.fullmatch(token)
            return found[1] if found else ""
        return token
