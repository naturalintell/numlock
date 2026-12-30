"""Turn tables, text and XBRL facts into a ledger, and into the context a model reads.

Every number in the sources becomes either a named cell or a quotable label, so
the decoder never has to exclude a right answer. Table cells are named
`<row>_<column>`, text amounts `t1`, `t2`, ... in reading order.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .render import digits
from .values import (CURRENCIES, CURRENCY_SYMBOL, Cell, Ledger, NUMBER, PURE, SCALES, Quantity, read_match, to_quantity, unit)
from .vocab import NUMBER_WORDS

_STOP = {"the", "of", "and", "in", "for", "to", "a", "an", "at", "on", "by", "from", "with", "or", "our", "its", "as",
         "than", "that", "per", "s", "amount", "amounts"}
_YEAR = re.compile(r"(?<![\d.,$€£])(?:19|20)\d\d(?![\d%]|,\d|\.\d)")
_SCALE_IN = re.compile(r"\b(thousand|million|billion|trillion)s?\b|\bin\s+(mm|000s?)\b|[$€£]\s?(m|bn|k)\b|\((000)[’']?s?\)", re.I)
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_LABEL_BEFORE = re.compile(rf"(?:\b{_MONTH}|\b(?:notes?|items?|parts?|sections?|topics?|level|tier|phase|class|series|"
                           r"form|rule|asu|asc|no\.?|number|fiscal|fy|q|quarter|exhibit|chapter|step|table|page|ifrs|ias|sfas|fas|fin)(?:\s+no\.?)?)\s*$", re.I)
_LABEL_AFTER = re.compile(rf"^\s*(?:{_MONTH}\b|(?:st|nd|rd|th)\b)", re.I)


def slug(text: str, words: int = 5) -> str:
    text = re.sub(r"\(\s*[\da-z]\s*\)", " ", text.lower())      # footnote marks
    parts = re.findall(r"[a-z]+|\d+", text.replace("’", "").replace("'", "").replace("2019s", ""))
    kept = [p for p in parts if p not in _STOP] or parts
    out = "_".join(kept[:words])
    return out[:44].rstrip("_")


def scale_in(text: str) -> Optional[int]:
    m = _SCALE_IN.search(text)
    if not m:
        return None
    if m.group(1):
        return SCALES[m.group(1).lower()]
    if m.group(2):
        return 10**6 if m.group(2).lower() == "mm" else 10**3
    if m.group(3):
        return {"m": 10**6, "bn": 10**9, "k": 10**3}[m.group(3).lower()]
    return 10**3


def stated_scale(text: str) -> Optional[int]:
    """The scale a passage states for its tables: "(in millions, except per share data)"."""
    m = re.search(r"\b(?:in|of)\s+(thousand|million|billion)s\b(?!\s+of)", text, re.I)
    return SCALES[m.group(1).lower()] if m else None


def currency_in(text: str) -> Optional[str]:
    for s, c in (("€", "EUR"), ("£", "GBP"), ("$", "USD"), ("dollar", "USD")):
        if s in text.lower():
            return c
    return None


def is_label(text: str, m: "re.Match") -> bool:
    """Years, dates, note and form numbers name things; they are quoted, not calculated with."""
    if m.group("cur") or m.group("pct") or m.group("scale"):
        return False
    s, e, num = m.start("num"), m.end("num"), m.group("num")
    before, after = text[max(0, s - 24):s], text[e:e + 12]
    if m.group("num").isdigit() and len(num) <= 2 and re.search(r"\(\s*$", before) and re.match(r"\s*\)", after):
        return True          # a footnote mark: ( 3 )
    if re.search(r"[A-Za-z][-–/]?$", before) or re.match(r"[-–/]?[A-Za-z]", after) and not after.startswith((" ", "-")):
        return True
    if re.fullmatch(r"(?:19|20)\d\d", num):
        return True
    if re.match(r"-[A-Za-z]\b", after) or re.search(r"\d[/]$", before) or re.match(r"[/]\d", after):
        return True
    return bool(_LABEL_BEFORE.search(before) or _LABEL_AFTER.match(after)) and "," not in num and "." not in num


def _add_words(led: Ledger, text: str, where: Dict) -> None:
    for m in re.finditer(r"[^\W\d_]+", text):
        w = m.group().lower()
        if w in NUMBER_WORDS and w not in led.words:
            led.words[w] = where if "row" in where else {**where, "start": m.start(), "end": m.end()}


def _scan(led: Ledger, text: str, where: Dict, prefix: str, note: bool = True) -> str:
    """Register every number in a passage as a named amount or a quotable label."""
    in_table = "row" in where
    _add_words(led, text, where)
    out, last, last_cell = [], 0, None
    n = sum(1 for c in led.cells if re.fullmatch(prefix + r"\d+", c))
    for m in NUMBER.finditer(text):
        s, e = m.start("num"), m.end("num")
        if is_label(text, m):
            a, b = s, e
            while a and not text[a - 1].isspace() and text[a - 1] not in "()[]{}\"“”|$€£<>":
                a -= 1
            while b < len(text) and not text[b].isspace() and text[b] not in "()[]{}\"“”|%<>":
                b += 1
            w = text[a:b].strip(".,;:'’*")
            d = re.match(rf"\d{{1,2}} {_MONTH[:-3]}(?:,? (?:19|20)\d\d)?(?![\w])", text[s:s + 24], re.I)       # "23 February 2018"
            if d:
                led.labels.setdefault(d.group(), dict(where) if in_table else {**where, "start": s, "end": s + d.end()})
            for w in {w, m.group("num")} if _YEAR.fullmatch(num := m.group("num")) or w == num else {w}:
                if not w or len(w) > 24:
                    continue
                at = text.find(w, a)
                place = dict(where) if in_table else {**where, "start": at, "end": at + len(w)}
                if w.isdigit() and not _YEAR.fullmatch(w):       # "5" means nothing without "Note"
                    word = re.search(r"([A-Za-z]+)\.?\W*\Z", text[max(0, at - 24):at])
                    if word:
                        led.after.setdefault(w, {}).setdefault(word.group(1).lower(), place)
                else:
                    led.labels.setdefault(w, place)
            continue
        p = read_match(m)
        # "4.5% ( 4.5% )" prints one figure twice
        if last_cell and abs(p.value) == abs(last_cell.q.value) and re.fullmatch(r"\s*\(?\s*[$€£]?\s*", text[last:s]) \
                and "(" in text[last:s]:
            continue
        n += 1
        tail = m.end()
        while tail > e and text[tail - 1].isspace():
            tail -= 1
        start = m.start()
        while text[start].isspace():
            start += 1
        if m.group("open") and not m.group("close"):
            start = m.end("open")
        raw = text[start:tail].strip()
        start = text.index(raw, start)
        q = to_quantity(p, period=_last_year(text[max(0, s - 60):s]))
        if p.currency and p.scale is None and q.unit and re.match(r"\s*(?:per|a|each)\s+(?:\w+\s+)?(?:share|unit|adr)\b", text[tail:tail + 40], re.I):
            q = replace(q, unit=unit(**{q.unit[0][0]: 1, "share": -1}), scale_known=True)      # "$1.14 per share"
        cell = Cell(f"{prefix}{n}", q, raw,
                    where if in_table else {**where, "start": start, "end": tail},
                    re.sub(r"\s+", " ", text[max(0, s - 40):tail]).strip())
        led.cells[cell.id] = cell
        out.append(text[last:tail] + (f"{{{cell.id}}}" if note else ""))
        last, last_cell = tail, cell
    out.append(text[last:])
    return "".join(out)


def add_text(led: Ledger, text: str, prefix: str = "t", note: bool = True) -> str:
    """Register a passage. Returns it with each amount followed by its name in braces."""
    led.docs.append({"text": text})
    return _scan(led, text, {"doc": len(led.docs) - 1}, prefix, note)


def _last_year(text: str) -> Optional[str]:
    ys = _YEAR.findall(text)
    return ys[-1] if ys else None


def _numeric(cell: str) -> bool:
    return bool(re.fullmatch(r"[\s$€£¥()\-−–+%.,\d]*(?:million|billion|thousand|percent|bps|x)?[\s()%\d.\-]*[)*]?", cell)) \
        and any(c.isdigit() for c in cell)


_PRICE = re.compile(r"per (?:\w+ )?(?:share|unit|adr)|(?:average|exercise|grant).{0,24}(?:price|fair ?value)|price ?paid", re.I)
_SCALE_NOTE = re.compile(r"\(?\b(?:dollars?|amounts?|usd|rmb|\$|in|shares|and|except|per|share|data|of|thousands?|millions?|billions?|\W)+\)?", re.I)


def add_table(led: Ledger, table: Sequence[Sequence[str]], caption: str = "", scale: Optional[int] = None,
              currency: Optional[str] = None, prefix: str = "") -> str:
    """Register a table. Returns it as markdown with row and column names shown."""
    table = [[str(c) for c in row] for row in table]
    doc = len(led.docs)
    led.docs.append({"table": table})
    width = max(len(r) for r in table)
    rows = [r + [""] * (width - len(r)) for r in table]

    def heads(r):   # a header row: no amounts, only words, dates and years
        body = [c for c in r[1:] if c.strip()]
        return all(not _numeric(c) or re.fullmatch(r"\s*(?:19|20)\d\d\s*", c) for c in body)

    h = 0
    while h < len(rows) and heads(rows[h]) and (h == 0 or not rows[h][0].strip() or any(c.strip() for c in rows[h][1:])):
        h += 1
    h = max(1, min(h, len(rows) - 1)) if len(rows) > 1 else 0
    if h > 1 and all(_SCALE_NOTE.sub("", rows[i][0]).strip() for i in range(1, h)) and all(re.fullmatch(r"\s*(?:19|20)\d\d\s*", c) or not c.strip() for r in rows[1:h] for c in r[1:]):
        h = 1

    everything = " ".join([caption] + [" ".join(r) for r in rows[:h]] + [r[0] for r in rows[:3]])
    table_scale = scale_in(everything) or scale
    table_cur = currency or currency_in(everything)

    is_pct = lambda t: "%" in t or "percent" in t.lower()
    own = [next((r[c].strip() for r in reversed(rows[:h]) if r[c].strip()), "") for c in range(1, width)]
    plain_years = any(_YEAR.search(t) and not is_pct(t) and not any(is_pct(r[c + 1]) for r in rows[:h]) and
                      not any(is_pct(x) for r in rows[:h] for x in r[1:c + 1]) for c, t in enumerate(own))
    cols, periods, spans = [], [], []
    for c in range(1, width):
        parts = []
        for r in rows[:h]:
            t = r[c].strip()
            if not t and len(rows[:h]) > 1:      # a spanning header applies to the columns after it
                left = [x.strip() for x in r[1:c] if x.strip()]
                t = left[-1] if left and r is not rows[h - 1] else ""
            if t:
                parts.append(t)
        text = " ".join(parts)
        years = _YEAR.findall(text)
        periods.append(years[-1] if years else None)
        rest = re.sub(r"\([^)]*\)", " ", _YEAR.sub(" ", text))
        rest = re.sub(rf"\b{_MONTH}\s*\d*\b|\b(?:years?|months?|fiscal|ended|ending|as|december|period|twelve|quarter)\b|[$€£]\s?(?:m|bn|k)?\b", " ", rest, flags=re.I)
        rest = re.sub(r"\b(?:in|thousands?|millions?|billions?|dollars?)\b|\d+", " ", rest, flags=re.I)
        cols.append([slug(rest, 3), years[-1] if years else ""])
        spans.append(text)
    names = ["_".join(x for x in c if x) for c in cols]
    if all(not c[0] for c in cols) or len({n for n in names}) == len(names) and len({c[1] for c in cols if c[1]}) == len(names):
        names = [c[1] for c in cols]                    # the year alone tells the columns apart
    names = [n or (f"c{i + 1}" if width > 2 else "") for i, n in enumerate(names)]
    seen: Dict[str, int] = {}
    for i, n in enumerate(names):
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[i] = f"{n}_c{i + 1}".strip("_")

    lines = []
    show = lambda t: t.replace("|", "/").strip()
    scanned = lambda c, y, x: show(_scan(led, c, {"doc": doc, "row": y, "col": x}, prefix + "h")) if c.strip() else ""
    for y, r in enumerate(rows[:h]):
        lines.append("| " + " | ".join(scanned(c, y, x) for x, c in enumerate(r)) + " | |")
    lines.insert(1, "|" + "---|" * (width + 1))
    section, used = "", set()
    for y, r in enumerate(rows):
        if y < h:
            continue
        amounts = [c.strip() for c in r[1:] if _numeric(c)]
        if amounts and all(_YEAR.fullmatch(c) for c in amounts) and not re.search(r"[a-z]", _SCALE_NOTE.sub("", r[0]), re.I):
            lines.append("| " + " | ".join(scanned(c, y, x) for x, c in enumerate(r)) + " | |")
            continue                 # a second header row of years
        shown = [c if x and _numeric(c) else scanned(c, y, x) for x, c in enumerate(r)]
        if not any(c.strip() for c in r[1:]):
            section = r[0].strip()
            table_scale = scale_in(section) or table_scale
            lines.append("| **" + shown[0] + "** |" + " |" * width)
            continue
        base = slug(r[0]) or slug(section) or "row"
        row_year = _YEAR.findall(r[0])
        row_scale = scale_in(r[0])
        per_share = bool(_PRICE.search(r[0]))
        name = base
        if name in used and section:
            name = f"{slug(section, 2)}_{base}"[:52]
        if name in used:
            name = f"{base}_r{y}"
        used.add(name)
        in_order = not name[0].isdigit()
        any_cell = False
        for x in range(1, width):
            c = re.sub(r"(\d%?)\s*\(\s*[\d.,]+\s*%?\s*\)", r"\1", r[x])
            if not _numeric(r[x]):
                continue
            m = NUMBER.search(c)
            if not m:
                continue
            p = read_match(m)
            if re.match(r"\s*[-−–]?\s*[$€£]?\s*\(", c) and ")" in c and p.value > 0:
                p = replace(p, value=-p.value)
            col_pct = is_pct(spans[x - 1])
            if col_pct and plain_years and _YEAR.search(own[x - 1]) and not any(is_pct(q[x]) for q in rows[:h]):
                col_pct = False          # a "% change" heading to the left does not reach the next year's amounts
            col_pct = col_pct or "%" in re.sub(r"[\d.]+\s*%", "", r[0])       # not "6.25% notes due 2017"
            if col_pct and not p.percent and not p.currency and abs(p.value) < 1000:
                p = replace(p, value=p.value / 100, half=p.half / 100, percent=True)
            col_scale = scale_in(spans[x - 1])
            s = 1 if per_share or not col_scale and _PRICE.search(spans[x - 1]) else row_scale or col_scale or table_scale
            if s and p.scale is None and not p.percent:
                p = replace(p, value=p.value * s, half=p.half * s)
            u = None
            q = to_quantity(p, s or 1, bool(s), u, periods[x - 1] or (row_year[-1] if row_year else None))
            if per_share and q.unit is not None and not q.percent:
                q = replace(q, unit=unit(**{q.unit[0][0]: 1, "share": -1}))
            parts = [name, names[x - 1]] if in_order else [names[x - 1] or "row", name]
            cid = prefix + "_".join(z for z in parts if z)
            if cid[0].isdigit():
                cid = "r_" + cid
            led.add(Cell(cid, q, r[x].strip(), {"doc": doc, "row": y, "col": x},
                         f"{show(r[0])}, {spans[x - 1]}".strip(", ")))
            any_cell = True
        lines.append("| " + " | ".join(show(c) for c in shown) + " | " + (name if any_cell else "") + " |")
    pattern = f"{prefix}<row>_<column>"
    colnames = ", ".join(n for n in names if n)
    head = f"Names: {pattern}" if colnames else f"Names: {prefix}<row>"
    if used and all(n[0].isdigit() for n in used):
        head = f"Names: {prefix}<column>_<row>" if colnames else f"Names: r_<row>"
    if colnames:
        head += f", columns {colnames}"
    first = next((c for c in led.cells.values() if c.where.get("doc") == doc), None)
    if first:
        head += f". Example: {first.id} = {first.raw}"
    if table_scale and table_scale > 1:
        head += f". Amounts in {next(k for k, v in SCALES.items() if v == table_scale)}s"
    return (caption + "\n" if caption else "") + head + "\n" + "\n".join(lines)


def add_facts(led: Ledger, facts: Iterable[Dict], entity: str = "") -> str:
    """Register XBRL-style facts: {name, label, period, value, unit, decimals}."""
    doc = len(led.docs)
    facts = list(facts)
    led.docs.append({"table": [["name", "label", "period", "value", "unit"]] +
                     [[f["name"], f["label"], f["period"], str(f["value"]), f["unit"]] for f in facts]})
    from fractions import Fraction
    lines = [f"{entity} reported facts. Each line: name = value (what it is)"] if entity else []
    money = [abs(Fraction(str(f["value"]))) for f in facts if "/" not in f["unit"] and f["unit"].lower() != "shares"]
    common = 10**6 if money and max(money) >= 10**6 else 1        # one report, one scale: $0.577 million beside $6.4 million
    for i, f in enumerate(facts):
        v = Fraction(str(f["value"]))
        dec = f.get("decimals")
        pershare = "/" in f["unit"]
        if pershare:
            u, scale, places = unit(**{f["unit"].split("/")[0].upper(): 1, "share": -1}), 1, 2
        else:
            u = unit(share=1) if f["unit"].lower() == "shares" else unit(**{f["unit"].upper(): 1})
            scale = 10**6 if abs(v) >= 10**6 else 10**3 if abs(v) >= 10**4 else 1
            dec = -6 if dec is None and v % 10**6 == 0 else -3 if dec is None and v % 1000 == 0 else dec or 0
            if common > scale > 1 and u != unit(share=1):
                scale = common
            places = 0 if abs(v) >= 10**8 or scale == 1 else 3 if abs(v) < scale else 1
        half = Fraction(1, 200) if pershare else Fraction(10) ** (-int(dec)) / 2
        q = Quantity(v, v - half, v + half, u, False, scale, True, places, f["period"])
        cur = next((d for d, p in u if p > 0 and d in CURRENCIES), "")
        sign = CURRENCY_SYMBOL.get(cur, f"{cur} " if cur else "")
        body, _ = digits(v / scale, places)
        shown = ("-" if v < 0 else "") + sign + body + \
            (" per share" if pershare else {1: "", 10**3: " thousand", 10**6: " million"}[scale]) + \
            (" shares" if f["unit"].lower() == "shares" else "")
        cid = led.add(Cell(f["name"] if re.fullmatch(r"[a-z][a-z0-9_]*", f["name"]) else slug(f["name"], 9), q, str(f["value"]), {"doc": doc, "row": i + 1, "col": 3},
                           f"{f['label']}, {f['period']}", shown))
        lines.append(f"{cid} = {shown} ({f['label']}, {f['period']})")
        _scan(led, f["label"], {"doc": doc, "row": i + 1, "col": 1}, "h", False)
        _scan(led, f["period"], {"doc": doc, "row": i + 1, "col": 2}, "h", False)
    return "\n".join(lines)
