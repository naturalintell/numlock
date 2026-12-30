"""Scoring, applied identically to every system: it sees only the visible text."""
from __future__ import annotations

import re
from fractions import Fraction
from itertools import permutations
from typing import Dict, List, Optional, Tuple

from numlock.render import direction
from numlock.values import NUMBER, SCALES, read_match
from numlock.verify import numeric_spans

from .data import Item


def final(text: str) -> str:
    i = text.lower().rfind("answer:")
    ans = (text[i + 7:] if i >= 0 else text.strip().split("\n")[-1]).strip().replace("*", "")
    return ans.split("=")[-1].strip() if "=" in ans else ans          # "a - b = c" answers c


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"[^\w.%\s-]", " ", s)
    return " ".join(w.strip(".") for w in s.split() if w not in ("a", "an", "the"))


def number_ok(ans: str, gold: float, scale: str = "") -> bool:
    """The first number in the answer equals the gold value, to the precision it is shown with.

    A percentage may be given as 5.7% or 0.057. A scale word is optional; if the answer
    and the gold both have one, they must agree. Precision must be 5% of the value or finer.
    """
    ms = [m for m in NUMBER.finditer(ans) if not (re.fullmatch(r"(?:19|20)\d\d", m.group("num")) and not m.group("cur"))] \
        or list(NUMBER.finditer(ans))
    if not ms:
        return False
    m = ms[0]
    p = read_match(m)
    shown = Fraction(m.group("num").replace(",", ""))
    neg = p.value < 0 or direction(ans[: m.start("num")]) < 0
    half = Fraction(1, 2) / 10**p.places
    g = Fraction(gold).limit_denominator(10**9)
    want = [g, g * 100] if scale != "percent" else [g, g / 100]
    if p.scale and scale in SCALES and scale and p.scale != SCALES[scale]:
        shown, half = shown * p.scale / SCALES[scale], half * p.scale / SCALES[scale]
    elif p.scale and not scale:
        want += [g / p.scale]
    for w in want:
        tol = max(half, abs(w) * Fraction(5, 1000)) + Fraction(1, 10**6)
        if shown == abs(w) and (w == 0 or neg == (w < 0)):
            return True
        if half <= max(abs(w) / 20, Fraction(1, 200)) and abs(shown - abs(w)) <= tol and (w == 0 or neg == (w < 0)):
            return True
    return False


def text_ok(ans: str, gold: List[str]) -> bool:
    """Every gold span appears in the answer."""
    a = _norm(ans)
    for g in gold:
        n = _norm(g)
        if n in ("yes", "no"):
            if not re.match(rf"{n}\b", a):
                return False
        elif n not in a:
            nums = re.findall(r"\d[\d.]*", n)
            if not nums or re.sub(r"[\d.%\s$-]|million|thousand|billion", "", n) or any(
                    not re.search(rf"(?<![\d.]){re.escape(x)}(?![\d])", a) for x in nums):
                return False
    return True


def correct(it: Item, text: str) -> bool:
    """`it.gold` against the answer line."""
    ans = final(text)
    return number_ok(ans, it.gold, it.scale) if it.kind == "number" else text_ok(ans, it.gold)


# ------------------------------------------------------------ provenance of a system that keeps no record

def audit(text: str, sources: str, tool_results: List[str] = ()) -> List[Tuple[str, str]]:
    """Give every number the benefit of the doubt.

    source      the same digits appear in the context, or a rounding of them does
    tool        a rounding of something the calculator returned
    derivable   one operation on two context numbers gives it
    none        nothing in the context leads to it
    """
    def vals(t):
        out = set()
        for a, b in numeric_spans(t):
            try:
                out.add(Fraction(t[a:b].replace(",", "")))
            except ValueError:
                pass
        return out
    src = vals(sources)
    tools = set()
    for r in tool_results:
        try:
            tools.add(abs(Fraction(r)))
        except ValueError:
            pass
    base = [float(v) for v in src]
    out = []
    ks = (1, 100, 1e-3, 1e3, 1e-6, 1e6)
    for a, b in numeric_spans(text):
        s = text[a:b].replace(",", "")
        if re.fullmatch(r"\d{1,2}", s) and re.search(r"(?:^|\n)[\s*#]*$", text[:a]) and text[b:b + 1] in (".", ")"):
            continue                                             # list marker
        try:
            v = Fraction(s)
        except ValueError:
            out.append((s, "none"))
            continue
        half = float(Fraction(1, 2) / 10 ** (len(s.split(".")[1]) if "." in s else 0)) * 1.0000001
        near = lambda xs: any(abs(abs(float(x)) * k - float(v)) <= half and (half < 0.1 * float(v) or v == 0) for x in xs for k in ks)
        if v in src or near(src):
            out.append((s, "source"))
        elif near(tools):
            out.append((s, "tool"))
        elif _one_step(float(v), half, base):
            out.append((s, "derivable"))
        else:
            out.append((s, "none"))
    return out


def _one_step(v: float, half: float, xs: List[float]) -> bool:
    import numpy as np
    x = np.array(xs[:400], dtype=float)
    if not len(x):
        return False
    a, b = x[:, None], x[None, :]
    with np.errstate(all="ignore"):
        for r in (a + b, a - b, a / b, 100 * a / b, 100 * (a - b) / b, (a + b) / 2):
            if (np.abs(np.abs(r) - v) <= half).any():
                return True
    return False
