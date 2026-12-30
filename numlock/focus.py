"""A second, shorter look at the sources: only the rows and sentences that bear on the question.

A model that answers without reasoning has read the sources before it knows the question. Showing
them again after the question fixes that (arXiv 2512.14982), and most of the gain needs only the
relevant part, which costs a fraction of the reading time.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Sequence

_STOP = set("the a an of in for to and or is was were are be been by on at as from with that this it its what how "
            "much many did do does than then between during which respectively".split())


def _words(t: str) -> List[str]:
    t = re.sub(r"(?<=\d),(?=\d)", "", t.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z]+|\d[\d.]*", t) if w not in _STOP]


def focus(table: Sequence[Sequence[str]], text: str, question: str, history: Sequence[str] = (), budget: int = 900,
          header: int = 2) -> str:
    """The parts of the sources closest to the question, in their own order, up to `budget` characters."""
    rows = [" | ".join(c.strip() for c in r) for r in table]
    parts = re.split(r"(?<=[a-z\d)%] [.;]) +|(?<=[a-z\d)%][.;]) +(?=[A-Z])|\n+", text)
    sents = [s.strip() for s in parts if re.search(r"\d", s) and len(s) > 20]
    units = [("row", i, r) for i, r in enumerate(rows)] + [("text", i, s) for i, s in enumerate(sents)]
    bags = [Counter(_words(u[2])) for u in units]
    df = Counter(w for b in bags for w in b)
    want = Counter(_words(question))
    for h in list(history)[-3:]:
        for w in _words(h):
            want[w] += 0.4

    def score(b: Counter) -> float:
        return sum(q * math.log(1 + len(units) / df[w]) for w, q in want.items() if w in b) / (3 + sum(b.values())) ** 0.35

    # a row carries only its label's words, so rows and sentences are ranked together after this length correction
    order = sorted(range(len(units)), key=lambda i: -score(bags[i]))
    keep, used = set(), 0
    for i in order:
        n = len(units[i][2])
        if score(bags[i]) <= 0 or used + n > budget and keep:
            continue
        keep.add(i)
        used += n
    if any(units[i][0] == "row" for i in keep):
        keep |= set(range(min(header, len(rows))))
    lines = [f"| {units[i][2]} |" if units[i][0] == "row" else units[i][2] for i in sorted(keep)]
    return "\n".join(lines)


def second_look(table: Sequence[Sequence[str]], text: str, question: str, history: Sequence[str] = (),
                budget: int = 600, largest: int = 4000) -> str:
    """The table and the sentences closest to the question. Of a table over `largest` characters, the closest rows."""
    rows = [[c.replace("|", "/") for c in r] for r in table]
    shown = ""
    if rows:
        lines = ["| " + " | ".join(r) + " |" for r in rows]
        shown = "\n".join([lines[0], "|" + "---|" * len(rows[0])] + lines[1:])
        if len(shown) > largest:
            shown = focus(rows, "", question, history, largest)
    said = "Earlier in this conversation\n" + "\n".join(history) if history else ""
    return "\n\n".join(p for p in (shown, focus([], text, question, history, budget), said) if p)
