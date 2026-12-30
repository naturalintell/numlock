"""Typed quantities: a value with its rounding interval, unit, scale and period.

Everything is an exact Fraction. A reported figure such as 4,213 (in millions)
is the interval [4,212.5m, 4,213.5m], because that is all the filing tells us.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

SCALES = {"": 1, "thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
SCALE_WORD = {v: k for k, v in SCALES.items()}
CURRENCY_SYMBOL = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}
CODES = "USD EUR GBP JPY INR CAD AUD CHF CNY RMB NIS ILS SEK NOK DKK SGD HKD KRW MXN BRL ZAR NZD TWD".split()
CURRENCIES = set(CODES)
SYMBOL_CURRENCY = {v: k for k, v in CURRENCY_SYMBOL.items()}


class TypeProblem(ValueError):
    """The calculation mixes things that cannot be mixed."""


Unit = Optional[Tuple[Tuple[str, int], ...]]  # None: unknown. (): a pure number.
PURE: Unit = ()


def unit(**dims: int) -> Unit:
    return tuple(sorted((k, v) for k, v in dims.items() if v))


def unit_text(u: Unit) -> str:
    if u is None:
        return "unit not stated"
    if not u:
        return "pure number"
    top = "*".join(k for k, p in u for _ in range(p) if p > 0)
    bottom = "*".join(k for k, p in u for _ in range(-p) if p < 0)
    return (top or "1") + ("/" + bottom if bottom else "")


def _combine(a: Unit, b: Unit, sign: int) -> Unit:
    if a is None or b is None:
        return None
    dims: Dict[str, int] = dict(a)
    for k, p in b:
        dims[k] = dims.get(k, 0) + sign * p
    return unit(**dims)


@dataclass(frozen=True)
class Quantity:
    value: Fraction
    lo: Fraction
    hi: Fraction
    unit: Unit = None
    percent: bool = False        # a pure number that is read as a percentage
    scale: int = 1               # the scale the source prints it in
    scale_known: bool = False
    places: int = 0              # decimals printed at that scale
    period: Optional[str] = None
    const: bool = False          # a bare constant such as 2 in (a + b) / 2
    delta: bool = False          # a change between two values, so its sign is a direction

    @staticmethod
    def exact(v) -> "Quantity":
        f = Fraction(v)
        return Quantity(f, f, f, PURE, const=True)


def _join_unit(a: Quantity, b: Quantity, verb: str) -> Unit:
    if a.unit is None or b.unit is None:
        return a.unit if b.unit is None else b.unit
    if a.unit != b.unit:
        raise TypeProblem(f"cannot {verb} {unit_text(a.unit)} and {unit_text(b.unit)}")
    return a.unit


def _join_scale(a: Quantity, b: Quantity) -> Tuple[int, bool]:
    if a.scale_known and b.scale_known:
        return max(a.scale, b.scale), True
    if a.scale_known:
        return a.scale, True
    if b.scale_known:
        return b.scale, True
    return max(a.scale, b.scale), False


def add(a: Quantity, b: Quantity, sign: int = 1) -> Quantity:
    verb = "add" if sign > 0 else "subtract"
    if a.const and b.const:
        raise TypeProblem(f"cannot {verb} two bare constants: a number must come from a source")
    if a.const or b.const:
        c, x = (a, b) if a.const else (b, a)
        if c.value == 0:                       # a dash in a table, read as nothing
            return x if sign > 0 or b.const else negate(x)
        if c.value != 1 or x.unit not in (PURE, None) or x.scale != 1:
            raise TypeProblem(f"cannot {verb} the bare constant {c.value} and a sourced value")
    u = _join_unit(a, b, verb)
    if a.percent != b.percent and u is not None and not (a.const or b.const):
        raise TypeProblem(f"cannot {verb} a percentage and a plain number")
    if not (a.const or b.const or a.percent) and a.scale_known != b.scale_known:
        raise TypeProblem(f"cannot {verb} a value in stated units and one whose scale is not stated")
    scale, known = _join_scale(a, b)
    lo, hi = (a.lo + b.lo, a.hi + b.hi) if sign > 0 else (a.lo - b.hi, a.hi - b.lo)
    return Quantity(a.value + sign * b.value, lo, hi, u, a.percent and b.percent, scale, known,
                    max(a.places, b.places),
                    a.period if a.period == b.period else None, delta=sign < 0)


def _corners(xs):
    xs = list(xs)
    return min(xs), max(xs)


def mul(a: Quantity, b: Quantity) -> Quantity:
    if a.const and b.const:
        raise TypeProblem("cannot multiply two bare constants: a number must come from a source")
    lo, hi = _corners(x * y for x in (a.lo, a.hi) for y in (b.lo, b.hi))
    u = _combine(a.unit, b.unit, 1)
    pure = lambda q: q.const or q.percent or q.unit == PURE
    bare = lambda q: q.unit is None and q.scale == 1 and not q.scale_known      # a plain number: a count, a ratio, a price
    keep = b if pure(a) else a if pure(b) else b if bare(a) and b.scale > 1 else a if bare(b) and a.scale > 1 else None
    if keep is not None:
        u = keep.unit if pure(a) or pure(b) else u
    scale = keep.scale if keep else max(a.scale, b.scale)
    known = keep.scale_known if keep else a.scale_known and b.scale_known
    if scale > 1:                             # a scale only comes from a source that states it, so it is shown
        known = True
    return Quantity(a.value * b.value, lo, hi, u,
                    (a.percent and (b.percent or b.const)) or (b.percent and a.const),
                    scale, known, keep.places if keep else 0)


def div(a: Quantity, b: Quantity) -> Quantity:
    if a.const and b.const:
        raise TypeProblem("cannot divide two bare constants: a number must come from a source")
    if b.value == 0:
        raise TypeProblem("division by zero")
    if b.lo <= 0 <= b.hi:  # the denominator rounds to something that could be zero
        lo, hi = _corners([a.lo / b.value, a.hi / b.value])
    else:
        lo, hi = _corners(x / y for x in (a.lo, a.hi) for y in (b.lo, b.hi))
    if b.const:
        return Quantity(a.value / b.value, lo, hi, a.unit, a.percent, a.scale, a.scale_known,
                        max(a.places, 1), a.period, delta=a.delta)
    u = _combine(a.unit, b.unit, -1)
    pure = lambda q: q.percent or q.unit == PURE
    if pure(b) and not pure(a):               # "$1.4 billion / 16%" is still in billions
        return Quantity(a.value / b.value, lo, hi, a.unit, False, a.scale, a.scale_known, max(a.places, 1), a.period)
    if a.scale_known != b.scale_known and (u == PURE or u is None) and not pure(a) and not pure(b):
        raise TypeProblem("cannot divide a value of known scale by one whose scale is not stated")
    if a.scale > 1 and b.scale == 1:          # "$170 million / $1.14 a share" is in millions
        return Quantity(a.value / b.value, lo, hi, u, False, a.scale, a.scale_known, 2)
    same = a.unit == b.unit or u is None
    return Quantity(a.value / b.value, lo, hi, u if u is not None else (PURE if same and a.scale == b.scale else None),
                    False, 1, False, 2)


def negate(a: Quantity) -> Quantity:
    return replace(a, value=-a.value, lo=-a.hi, hi=-a.lo)


# ---------------------------------------------------------------- reading numbers

NUMBER = re.compile(
    r"(?P<open>\()?\s*(?P<sign>[-−–](?=\s?[$€£¥]?\s?[\d.]))?\s*(?P<cur>US\$|[$€£¥]|(?-i:\b(?:" + "|".join(CODES) + r")(?=\s?\d)))?\s*(?P<sign2>[-−](?=\s?[\d.]))?\s*(?P<open2>\()?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"\s*(?P<close>\))?\s*(?P<pct>%|percent\b|per cent\b)?"
    r"\s*(?P<scale>(?:thousand|million|billion|trillion|bn|mn)\b)?", re.I)
_SHORT = {"bn": "billion", "mn": "million"}


@dataclass(frozen=True)
class Printed:
    """A number as printed: what it says, and how precisely it says it."""
    value: Fraction
    half: Fraction          # half a unit in the last printed place
    currency: Optional[str]
    percent: bool
    scale: Optional[int]    # None when no scale word is attached
    places: int


def read_match(m: "re.Match", default_scale: int = 1) -> Printed:
    raw = m.group("num").replace(",", "")
    places = len(raw.split(".")[1]) if "." in raw else 0
    v = Fraction(raw)
    parens = (m.group("open") or m.group("open2")) and m.group("close")
    if m.group("sign") or m.group("sign2") or parens:
        v = -v
    pct = bool(m.group("pct"))
    word = (m.group("scale") or "").lower()
    word = _SHORT.get(word, word)
    scale = SCALES[word] if word else None
    k = Fraction(1, 100) if pct else Fraction(scale if scale else default_scale)
    cur = m.group("cur")
    if cur:
        cur = "USD" if cur.upper() == "US$" else SYMBOL_CURRENCY.get(cur, cur)
    return Printed(v * k, Fraction(1, 2) * Fraction(1, 10**places) * k, cur, pct, scale, places)


def read_number(text: str, default_scale: int = 1) -> Optional[Printed]:
    m = NUMBER.search(text)
    return read_match(m, default_scale) if m else None


def to_quantity(p: Printed, default_scale: int = 1, scale_known: bool = False,
                u: Unit = None, period: Optional[str] = None) -> Quantity:
    if p.percent:
        return Quantity(p.value, p.value - p.half, p.value + p.half, PURE, True, 1, True, p.places, period)
    if p.currency and (u is None or not any(d == p.currency for d, _ in u)):
        u = unit(**{p.currency: 1})
    known = p.scale is not None or scale_known
    return Quantity(p.value, p.value - p.half, p.value + p.half, u, False,
                    p.scale or default_scale, known, p.places, period)


def claim_matches(claim: str, q: Quantity) -> bool:
    """Is a printed claim consistent with a value, given how both were rounded?

    "about $4.2 billion" matches 4,213 (in millions); "$4.3 billion" does not.
    """
    p = read_number(claim)
    if p is None:
        return False
    if p.currency and q.unit is not None and unit(**{p.currency: 1}) != q.unit:
        return False
    if p.percent and not (q.percent or q.unit in (PURE, None)):
        return False
    return p.value - p.half <= q.hi and q.lo <= p.value + p.half


# ---------------------------------------------------------------- the ledger

@dataclass
class Cell:
    id: str
    q: Quantity
    raw: str                      # exactly as printed
    where: Dict                   # {"doc": 0, "row": 3, "col": 1} or {"doc": 1, "start": 10, "end": 14}
    label: str = ""
    shown: str = ""               # how the model sees it, when that is not `raw` ("$4,213 million" for 4213000000)


@dataclass
class Ledger:
    """The named source values a model may cite, and the labels it may quote."""
    docs: List[Dict] = field(default_factory=list)
    cells: Dict[str, Cell] = field(default_factory=dict)
    labels: Dict[str, Dict] = field(default_factory=dict)   # "2025", "10-K", "Q3" -> where
    after: Dict[str, Dict] = field(default_factory=dict)    # "5" -> {"note": where}: quotable only there
    words: Dict[str, Dict] = field(default_factory=dict)    # "three" -> where

    def add(self, cell: Cell) -> str:
        base, n = cell.id, 2
        while cell.id in self.cells:
            cell.id = f"{base}_{n}"
            n += 1
        self.cells[cell.id] = cell
        return cell.id
