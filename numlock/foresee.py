"""Guess the next stretch of a text: words, the number that belongs there, the calculation, and the words after it.

A guess costs little and decides nothing. The engine reads it in one pass and keeps a token only if the model would
have chosen it under the session's constraint, so the text is the same with or without this file, only sooner.

Words are guessed from what the answer has already said, with its numbers blanked out, and from a short book of
phrases that reports use. Numbers are guessed from their row and period in the ledger.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

COPY, CALC, LABEL = "\x01", "\x02", "\x03"
MARK = {"copy": COPY, "calc": CALC, "label": LABEL}
YEAR = re.compile(r"(?:19|20)\d\d")
# subject, word when it rose, word when it fell
SUBJECTS = (("Revenue", "increased", "decreased"), ("Operating margin", "improved", "declined"), ("Net income", "rose", "declined"),
            ("Cash flow from operations", "increased", "decreased"), ("Total assets", "grew", "decreased"),
            ("Stockholders' equity", "rose", "declined"))
PHRASES = Path(__file__).with_name("phrases.txt")      # one sentence a line: # a copied number, @ a calculated one, ~ a year
BOOK = "\n" + PHRASES.read_text().replace("#", COPY).replace("@", CALC).replace("~", LABEL)
SWAP = {"an increase": "a decrease", "a growth": "a decrease", "a decrease": "an increase", "a decline": "an increase",
        "a reduction": "an increase", "a drop": "an increase"}
FELL = ("a decrease", "a decline", "a reduction", "a drop")


def blank(text: str, numbers: List[Dict]) -> str:
    out, at = [], 0
    for n in numbers:
        if n["start"] >= at:
            out += [text[at:n["start"]], MARK.get(n["kind"], "")]
            at = n["start"] + len(n["text"])
    return "".join(out) + text[at:]


def printed(cell) -> str:
    m = re.search(r"\d[\d,]*(?:\.\d+)?", cell.shown or cell.raw)
    return m.group() if m else ""


def _label(cell) -> str:
    return YEAR.sub("", cell.label).strip(" ,FY").lower()


def _cited(s) -> List:
    """The cells cited so far, those of a calculation included, with where the citing number starts."""
    from .expr import cells_in
    return [(n["start"], n["kind"], [s.ledger.cells[c] for c in cells_in(n["tree"]) if c in s.ledger.cells])
            for n in s.numbers if n["kind"] in ("copy", "calc")]


def sibling(s, cell, period: Optional[str] = None):
    """The same line of the report in another period."""
    for c in s.ledger.cells.values():
        if c.id != cell.id and c.q.period and c.q.period != cell.q.period and period in (None, c.q.period) and _label(c) == _label(cell):
            return c
    return None


def about(s, words: str, period: Optional[str] = None):
    """The cell whose label is closest to these words; the latest period unless one is given."""
    said = {w[:5] for w in re.findall(r"[a-z]{3,}", words.lower())}
    best, top = None, (0.0, "")
    for c in s.ledger.cells.values():
        own = {w[:5] for w in re.findall(r"[a-z]{3,}", _label(c))}
        if own and c.q.period and period in (None, c.q.period):
            k = (len(own & said) / len(own | said), c.q.period)
            if k[0] >= 0.25 and k > top:
                best, top = c, k
    return best


def _sentence(s) -> int:
    return max((m.end() for m in re.finditer(r"[.;]\s+|\n|, while |, and (?=[a-z' ]+ (?:rose|fell|grew|increased|declined))", s.visible)), default=0)


def _subject(s) -> str:
    words = re.split(r"[$\d]", s.visible[_sentence(s):])[0]
    return re.split(r"\b(?:from|to|of|was|were|is|rose|fell|grew|by|at)\b(?!\s+(?:oper|cont))", words)[0]


def copy_next(s):
    """The next value to quote: the other period of the last one, or the one the sentence is about."""
    begun = _sentence(s)
    said = [cells for at, kind, cells in _cited(s) if at >= begun and kind == "copy"]
    if said:
        return sibling(s, said[-1][0])
    cell = about(s, _subject(s))
    if cell and re.search(r"\bfrom (?:a loss of )?-?\$?\Z", s.visible):
        cell = sibling(s, cell) or cell
    return cell


def year_next(s) -> str:
    said = _cited(s)
    periods = {c.q.period for c in said[-1][2]} if said else set()
    if len(periods) == 1:
        m = YEAR.search(periods.pop() or "")
        return m.group() if m else ""
    return ""


def calculation(s) -> str:
    """A margin when the sentence is about one, otherwise the change between the values just quoted."""
    begun = _sentence(s)
    said = [(kind, cells) for at, kind, cells in _cited(s) if at >= begun]
    if "margin" not in s.visible[begun:]:
        return _change(s, [cells[0] for kind, cells in said if kind == "copy"][-2:], bool(said) and said[-1][0] == "calc")
    last = next((cells for kind, cells in reversed(said) if kind == "calc" and len(cells) == 2), None)
    if last:
        top, base = (sibling(s, c) for c in last)
    else:
        words = re.search(r"([\w' ]+?)\s*margin", s.visible[begun:])
        top = about(s, re.sub(r"\bnet( profit)?\Z", "net income", re.sub(r"\boperating\Z", "operating income", re.sub(r"\bgross\Z", "gross profit", words[1].strip().lower())))) if words else None
        if top and s.visible.endswith(("from", "from ")):
            top = sibling(s, top) or top
        base = about(s, "revenue", top.q.period) if top else None
    if not top or not base:
        return ""
    shape = "=({} / {}) * 100>>" if s.hidden.startswith("=(") else "={} / {} * 100>>"
    if not s.hidden and re.search(r"<<=\([\d.,]+ / [\d.,]+\)\s?\*", s.raw):
        shape = "=({} / {}) * 100>>"
    if ")*100" in s.raw:
        shape = shape.replace(" * ", "*")
    return shape.format(printed(top), printed(base))


def _change(s, two: List, again: bool) -> str:
    """"264 - 202" or, once that is said, "(264 - 202) / 202 * 100". Of a fall, the size of it."""
    if len(two) < 2 or two[0].id == two[1].id:
        return ""
    if all(c.q.period for c in two) and two[0].q.period != two[1].q.period:
        old, new = sorted(two, key=lambda c: c.q.period)
    else:
        new, old = two
    high, low = (new, old) if new.q.value >= old.q.value else (old, new)
    a, b, base = printed(high), printed(low), printed(old)
    return f"=({a} - {b}) / {base} * 100>>" if again or s.hidden.startswith("=(") else f"={a} - {b}>>"


def _fell(s) -> Optional[bool]:
    begun = _sentence(s)
    said = [cells[0] for at, kind, cells in _cited(s) if at >= begun and kind == "copy"][-2:]
    if len(said) < 2 or not all(c.q.period for c in said):
        return None
    old, new = sorted(said, key=lambda c: c.q.period)
    return new.q.value < old.q.value


def words_next(s, seen: str) -> Tuple[str, str, bool]:
    """The words that come next, what kind of number follows them, and whether the match was long."""
    if not seen or re.search(r"\.\s*\Z", seen) and s.last_end != len(s.visible):
        done = s.visible.lower()
        for name, up, down in SUBJECTS:
            if name.lower() in done or name.split()[-1].lower() in done and len(name.split()) > 2:
                continue
            gap = re.findall(r"\.(\s+)[A-Z]", s.visible)
            lead = (gap[-1] if gap else " ") if seen.endswith(".") else ""
            cell = about(s, "operating income" if "margin" in name else name)
            old = sibling(s, cell) if cell else None
            verb = down if old and cell.q.value < old.q.value else up
            return f"{lead}{name} {verb}" + (" to $" if "margin" not in name else " to "), "", True
        return "", "", False
    past = BOOK + "\n" + seen
    for k in (48, 32, 24, 16, 11, 8, 6, 4):
        tail = seen[-k:]
        if len(tail) < k:
            continue
        spots, at = [], past.rfind(tail, 0, len(past) - 1)
        while at >= 0 and len(spots) < 40:
            spots.append(at + k)
            at = past.rfind(tail, 0, at + k - 1)
        if not spots:
            continue
        begins = Counter(past[x: x + 9] for x in spots)               # what usually follows; its latest example
        top = max(begins.values())
        rest = next(past[x: x + 160] for x in spots if begins[past[x: x + 9]] == top)
        m = re.search("[\x01\x02\x03\n]", rest)
        text, kind = (rest[: m.start()], rest[m.start()].strip()) if m else (rest, "")
        stop = re.search(r"\.(?=\s|\Z)", text)
        if stop and stop.end() < len(text):                     # what the next sentence is about is another question
            text, kind = text[: stop.end()], ""
        for a, b in SWAP.items():
            if a in text and _fell(s) is not None and (a in FELL) != _fell(s):
                text = text.replace(a, b)
                break
        return text, kind, k >= 11
    return "", "", False


def _piece(s) -> Tuple[List[int], bool]:
    """Tokens for one step ahead, and whether to look further after them."""
    v = s.vocab
    if s.state is not None:
        text = s._guess()
        near = re.search(r"\* ?(1?0?)\Z", s.hidden)
        if near and not text:                                   # what else would a ratio be multiplied by
            text = ("" if near[0][1:] else " ") + "100"[len(near[1]):] + ">>"
        elif re.search(r"\)\s?\* ?100\Z", s.hidden) or not text and s.hidden.endswith("* 100"):
            text = ">>"
        return (v.encode(text), True) if text else ([], False)
    seen = blank(s.visible, s.numbers)
    if s.num and not s.visible.endswith("$"):
        year = year_next(s)
        if year.startswith(s.num) and year != s.num:
            return v.encode(year[len(s.num):]), True
    if s.num:
        if s._ending is None or isinstance(s._ending[2], str):
            cell = copy_next(s)
            whole = printed(cell) if cell else ""
            if whole.startswith(s.num) and whole != s.num:
                return v.encode(whole[len(s.num):]), True
            left = {x for f in s.forms for x in f.all(s.num)}
            text = left.pop()[len(s.num):] if len(left) == 1 else ""
            return (v.encode(text), True) if text else ([], False)
        cell = copy_next(s) if s._ending[1]["kind"] == "copy" else None
        whole = printed(cell) if cell else ""
        if whole.startswith(s.num) and whole != s.num:         # 4,965 when "4" could already be all of it
            return v.encode(whole[len(s.num):]), True
        if s._ending[3]:
            return v.encode(s._ending[3])[:1], True
        seen += s.num[: 0] + MARK.get(s._ending[1]["kind"], "")
    text, kind, sure = words_next(s, seen)
    if kind == CALC and text.endswith(" "):
        text = text[:-1]                                        # the opening tag brings its own space
    if text:
        t = v.encode(text)
        return (t, True) if sure else (t[:5], False)
    if s.num:
        return [], False
    if kind == CALC:
        shape = calculation(s)
        head = " <<=" if s.visible[-1:] not in (" ", "$") and shape and not shape.startswith("=(") else " <<"
        ids = [i for i in v.opener_ids if v.text[i] == head]
        return (ids[:1] or [v.opener]) + v.encode(shape[1:] if head.endswith("=") else shape), True
    if kind == LABEL:
        text = year_next(s)
    elif kind == COPY or not kind and s.visible.endswith("$"):
        cell = copy_next(s)
        text = printed(cell) if cell else ""
    return (v.encode(text), True) if text else ([], False)


def foresee(s, limit: int = 20) -> Tuple[List[int], List]:
    """Up to `limit` tokens that may come next, and the session's constraint before each of them."""
    f, out, rules = s.fork(), [], []
    while len(out) < limit:
        rule = f.constraint()
        tokens, more = ([f.pending[0]], True) if f.pending else _piece(f)
        if not tokens:
            break
        try:
            for i, t in enumerate(tokens[: limit - len(out)]):
                rule = f.constraint() if i else rule
                if not rule.permits(t):
                    return out, rules
                f.observe(t)
                out.append(t)
                rules.append(rule)
                if f.pending and i + 1 < len(tokens) and f.pending[0] != tokens[i + 1]:
                    break
        except (ValueError, KeyError, TypeError, IndexError):
            break
        if not more:
            break
    return out, rules
