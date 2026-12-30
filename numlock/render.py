"""Turn a value into the digits the decoder forces, and nothing else."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import List, Optional, Tuple

from .values import CURRENCIES, CURRENCY_SYMBOL, PURE, Quantity, SCALE_WORD, SYMBOL_CURRENCY, TypeProblem

DOWN = r"(?:decreas|declin|fell|fall|drop|down|lower|reduc|shr[aiu]nk|contract|loss|lost|less)\w*"
_NEGATIVE = re.compile(r"\b(?:loss|losses|deficit|decreas\w*|declin\w*|outflow|negative|used|charge|expense|reduc\w*)\b", re.I)
UP = r"(?:increas|grew|grow|rose|ris|up|higher|gain|climb|improv|expand)\w*"
_BRIDGE = r"(?:\s+(?:by|of|from|about|approximately|around|roughly|nearly|a|an|to|was|is))*[\s:]*[$€£¥]?\s*\Z"
_AFTER_DOWN = re.compile(rf"\b{DOWN}{_BRIDGE}", re.I)
_AFTER_UP = re.compile(rf"\b{UP}{_BRIDGE}", re.I)


def round_half_up(v: Fraction, places: int) -> int:
    """|v| in units of the last place, rounding halves away from zero as filings do."""
    x = abs(v) * 10**places
    return (2 * x.numerator + x.denominator) // (2 * x.denominator)


def digits(v: Fraction, places: int) -> Tuple[str, bool]:
    n = round_half_up(v, places)
    s = f"{n // 10**places:,}"
    if places:
        s += "." + str(n % 10**places).zfill(places)
    return s, n != 0


def direction(before: str) -> int:
    """+1 after "increased by", -1 after "decreased by", otherwise 0."""
    tail = before[-80:]
    if re.search(r"\bto\s*[$€£¥]?\s*\Z", tail):
        return 0            # "fell to 4.2" states a level, not a change
    down, up = _AFTER_DOWN.search(tail), _AFTER_UP.search(tail)
    if down and up:
        return -1 if down.start() > up.start() else 1
    return -1 if down else 1 if up else 0


@dataclass
class Rendered:
    text: str
    format: str
    notes: List[str] = field(default_factory=list)
    magnitude: bool = False      # the sign is carried by a word such as "decreased"


_FMT = re.compile(r"(pct|bps|x|n|th|mn|bn|tn|full)(\d?)$")
_FMT_SCALE = {"th": 10**3, "mn": 10**6, "bn": 10**9, "tn": 10**12, "full": 1}


def render(q: Quantity, fmt: str, before: str, copy_of: Optional[str] = None, signed: bool = False) -> Rendered:
    """`before` is the visible text so far; it decides the sign and the currency sign."""
    before = before.rstrip("*_") if before.endswith(("*", "_")) else before
    notes: List[str] = []
    symbol_before = before.rstrip()[-1:] if before.rstrip()[-1:] in SYMBOL_CURRENCY else ""
    money = next((d for d, p in (q.unit or ()) if d in CURRENCIES and p > 0), None)

    if fmt:
        kind, n = _FMT.match(fmt).groups()
        places = int(n or 0)
    elif q.percent:
        kind, places = "pct", max(q.places, 0 if copy_of else 1)
    elif q.scale_known and q.scale > 1:
        kind = {10**3: "th", 10**6: "mn", 10**9: "bn", 10**12: "tn"}[q.scale]
        places = q.places
    elif q.unit == PURE and not copy_of and q.value.denominator != 1 and q.places:
        kind, places = "n", max(2 if abs(q.value) >= 1 else 4, q.places)
    else:
        kind = "n"
        places = q.places if (copy_of or q.value.denominator == 1 or q.places) else 2 if abs(q.value) >= 1 else 4

    if kind in ("pct", "bps", "x") and q.unit not in (PURE, None):
        raise TypeProblem("a money amount cannot be shown as a percentage or a multiple")
    if kind in ("pct", "bps") and q.unit is None and copy_of:
        raise TypeProblem("the source does not print this value as a percentage")
    if kind in _FMT_SCALE:
        if q.percent:
            raise TypeProblem("a percentage has no thousands or millions")
        if kind != "full" and not q.scale_known and money is None:
            raise TypeProblem("the source does not state a scale for this value")
        if kind != "full" and not q.scale_known:
            notes.append("scale not stated in the source: read as printed")
    if symbol_before:
        if kind in ("pct", "bps", "x") or q.percent:
            raise TypeProblem("a percentage cannot follow a currency sign")
        if money in CURRENCY_SYMBOL and SYMBOL_CURRENCY[symbol_before] != money:
            raise TypeProblem(f"the source value is in {money}")
        if q.unit is None:
            notes.append("currency comes from the text; the source value has no currency sign")
        elif money is None:
            raise TypeProblem("this value is not an amount of money")

    if kind == "pct" or (kind == "n" and q.percent):
        shown, suffix = q.value * 100, "%"
    elif kind == "bps":
        shown, suffix = q.value * 10000, " bps"
    elif kind == "x":
        shown, suffix = q.value, "x"
    elif kind == "n":
        shown = q.value / q.scale
        suffix = f" {SCALE_WORD[q.scale]}" if q.scale_known and q.scale > 1 else ""
    else:
        k = _FMT_SCALE[kind]
        shown, suffix = q.value / k, "" if k == 1 else f" {SCALE_WORD[k]}"

    if not fmt and not copy_of:           # a result under 1 keeps two digits that matter as a percentage, otherwise three
        want = 2 if suffix == "%" else 3
        while places < 6 and shown and abs(shown) * 10**places < 10**(want - 1) and (shown * 10**places).denominator != 1:
            places += 1
    body, nonzero = digits(shown, places)
    if not nonzero and q.value != 0:     # never print 0 for something that is not 0
        while not nonzero and places < 6:
            places += 1
            body, nonzero = digits(shown, places)
    neg = shown < 0 and nonzero
    minus = bool(re.search(r"(?:^|[\s($€£¥])[-−](?:(?:[$€£¥]|[A-Z]{3}) ?)?\Z", before))      # the text already has a minus sign
    way = direction(before) if q.delta else 0
    if copy_of and neg and not signed and not minus and _NEGATIVE.search(before[-160:]):
        way = -1                             # "a net loss of $120 million", printed as (120)
    magnitude = False
    if neg and minus:
        neg = False
    elif neg and way < 0:
        neg, magnitude = False, True
    elif neg and way > 0 and q.delta:
        notes.append("direction: the text says it rose, the value fell")
    elif not neg and nonzero and way < 0:
        notes.append("direction: the text says it fell, the value rose")
    if minus and before.rstrip("-−").rstrip()[-1:] in SYMBOL_CURRENCY:
        symbol_before = "$"
    symbol = CURRENCY_SYMBOL.get(money, f"{money} ") if money and not symbol_before else ""
    if symbol.strip() == money and before.rstrip().endswith(money):
        symbol = ""
    text = ("-" if neg else "") + symbol + body + suffix
    if minus and shown > 0 and nonzero and not re.search(r"[-−]\Z", before):
        raise TypeProblem("the value is positive, but there is a minus sign before the currency")
    if minus and shown > 0 and nonzero:
        text = " " + text                    # a dash must not turn into a minus sign
    return Rendered(text, f"{kind}{places}", notes, magnitude)
