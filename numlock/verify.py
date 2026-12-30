"""Check a receipt without trusting the decoder.

This file imports nothing from the rest of the package: it has its own number
scanner, its own arithmetic and its own reading of the sources. Given the answer,
the receipt and the source documents it answers one question per number: does
what the reader sees follow from what the source prints?

    python -m numlock.verify receipt.json sources.json
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from fractions import Fraction
from typing import Dict, List, Optional

WORDS = ("two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
         "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion "
         "trillion hundreds thousands millions billions trillions dozen dozens").split()
WORD_RE = re.compile(r"(?<![^\W\d_])(" + "|".join(sorted(WORDS, key=len, reverse=True)) + r")(?![^\W\d_])", re.I)
SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
SHOWN = re.compile(r"^(-)?([$€£¥]|[A-Z]{3} ?)?(\d{1,3}(?:,\d{3})*|\d+)(\.\d+)?(%| bps|x| thousand| million| billion| trillion)?$")
PRINTED = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+")


def numeric_spans(text: str) -> List[tuple]:
    """Every maximal run containing a digit character of any script, joined across , and . as a reader would."""
    spans, i = [], 0
    isnum = lambda c: unicodedata.numeric(c, None) is not None and c != "一"
    while i < len(text):
        if not isnum(text[i]):
            i += 1
            continue
        j = i + 1
        while j < len(text) and (isnum(text[j]) or (text[j] in ".," and j + 1 < len(text) and isnum(text[j + 1]))):
            j += 1
        spans.append((i, j))
        i = j
    return spans


def replay(tree: List, cells: Dict[str, Fraction], periods: Dict[str, Optional[str]]) -> Fraction:
    op = tree[0]
    if op == "cell":
        return cells[tree[1]]
    if op == "const":
        return Fraction(tree[1])
    a = [replay(t, cells, periods) for t in tree[1:]]
    if op == "in":               # a value read in a scale the source does not state next to it
        return a[0] * a[1]
    if op == "points":           # a percentage printed without its sign
        return a[0] / 100
    if op == "show_in":          # the same value in another scale
        return a[0]
    if op in (">", "<", ">=", "<="):       # 1 when it holds, so that a sum of these counts
        x, y = a
        return Fraction(int({">": x > y, "<": x < y, ">=": x >= y, "<=": x <= y}[op]))
    if op == "+":
        return a[0] + a[1]
    if op in ("-", "change"):
        return a[0] - a[1]
    if op == "*":
        return a[0] * a[1]
    if op in ("/", "pct_of"):
        return a[0] / a[1]
    if op == "pct_change":
        return (a[0] - a[1]) / abs(a[1])
    if op == "sum":
        return sum(a, Fraction(0))
    if op == "avg":
        return sum(a, Fraction(0)) / len(a)
    if op == "min":
        return min(a)
    if op == "max":
        return max(a)
    if op == "abs":
        return abs(a[0])
    if op == "percent":          # "x * 100" written as a percentage: the value is unchanged
        return a[0]
    if op == "count":
        return Fraction(len(a))
    if op == "cagr":
        y = [int(re.search(r"(?:19|20)\d\d", periods[t[1]]).group()) for t in tree[1:]]
        return Fraction(float(a[0] / a[1]) ** (1.0 / (y[0] - y[1]))) - 1
    raise ValueError(f"unknown operation {op}")


def leaves(tree: List) -> List[str]:
    if tree[0] == "cell":
        return [tree[1]]
    return [] if tree[0] == "const" else [c for t in tree[1:] for c in leaves(t)]


def at(where: Dict, docs: List[Dict]) -> str:
    d = docs[where["doc"]]
    if "row" in where:
        return str(d["table"][where["row"]][where["col"]])
    return d["text"][where["start"]:where["end"]]


def read_cell(cell: Dict, docs: Optional[List[Dict]]) -> Optional[str]:
    """None when the cell says what the source prints, otherwise what is wrong."""
    m = PRINTED.search(cell["printed"])
    if not m:
        return "the cell has no number"
    v = Fraction(m.group().replace(",", ""))
    v = v / 100 if cell["unit"] == "percent" else v * cell["scale"]
    if abs(Fraction(cell["value"])) != v:
        return f"the cell's value is not what it prints ({cell['printed']})"
    if docs is not None and cell["printed"] not in at(cell["where"], docs):
        return "the source does not print this at the cited place"
    if Fraction(cell["value"]) < 0 and not re.search(r"[-−–(]", cell["printed"]):
        return "the source does not print a negative"
    return None


def shown_matches(text: str, value: Fraction, magnitude: bool) -> Optional[str]:
    """Is `value`, rounded to the places shown, what the text says?"""
    m = SHOWN.match(text)
    if not m:
        return "cannot read the number as shown"
    neg, _, whole, dec, suffix = m.groups()
    places = len(dec) - 1 if dec else 0
    v = Fraction(whole.replace(",", "") + (dec or ""))
    k = Fraction(1, 100) if suffix == "%" else Fraction(1, 10000) if suffix == " bps" else \
        Fraction(SCALE.get((suffix or "").strip(), 1))
    if neg:
        v = -v
    if magnitude:
        if neg or value >= 0:
            return "marked as a fall, but the value did not fall"
        value = -value
    return None if abs(v * k - value) * 2 <= k / 10**places else f"shows {text}, computes to {float(value):.6g}"


def verify(cert: Dict, docs: Optional[List[Dict]] = None, text: Optional[str] = None) -> Dict:
    text = cert["text"] if text is None else text
    errors: List[Dict] = []
    bad = lambda what, n=None: errors.append({"problem": what, **({"number": n["text"], "at": n["start"]} if n else {})})
    if text != cert["text"]:
        bad("the text is not the text that was certified")
    if docs is not None and hashlib.sha256(
            json.dumps(docs, sort_keys=True, ensure_ascii=False).encode()).hexdigest() != cert["sources"]:
        bad("the sources are not the sources that were cited")
    cells = {}
    for cid, c in cert["cells"].items():
        why = read_cell(c, docs)
        if why:
            bad(f"{cid}: {why}")
        cells[cid] = Fraction(c["value"])
    periods = {cid: c.get("period") for cid, c in cert["cells"].items()}

    covered, count = [], 0
    for n in cert["numbers"]:
        if text[n["start"]:n["end"]] != n["text"]:
            bad("the receipt points at different text", n)
            continue
        covered.append((n["start"], n["end"]))
        if n["kind"] == "flagged":
            continue
        if n["kind"] == "ordinal":
            line = text[text.rfind("\n", 0, n["start"]) + 1:n["start"]]
            if line.strip(" \t*#>") or text[n["end"]:n["end"] + 1] not in (".", ""):
                bad("marked as a list number, but it is not one", n)
        elif n["kind"] == "constant":
            if n["text"] != "100" or not re.search(r"(?:[*×]|multipl\w+ by|\btimes)\s*\Z", text[:n["start"]]):
                bad("only the 100 in 'x 100' may stand without a source", n)
        elif n["kind"] == "count":
            listed = {m["text"] for m in cert["numbers"] if m["start"] in n["of"] and m["start"] < n["start"]
                      and m["kind"] in ("copy", "label")}
            if n["text"] != str(len(listed)) or not re.search(r"(?:\bdivid\w+ (?:the \w+ )?by|[/÷])\s*\Z", text[:n["start"]]):
                bad("not the count of the values listed before it", n)
        elif n["kind"] == "label":
            where = n.get("where")
            if not where or not n["label"].endswith(n["text"]):
                bad("a label with no source", n)
            elif docs is not None and n["label"] not in at(where, docs):
                bad("the source does not contain this label", n)
            before, after = text[:n["start"]].rstrip()[-1:], text[n["end"]:]
            word = n.get("after")
            if word and not re.search(re.escape(word) + r"\W*\Z", text[:n["start"]], re.I):
                bad(f"this label belongs after {word!r}", n)
            if before in list("$€£¥") or re.match(r"\s*(%|percent|thousand|million|billion|trillion)", after):
                bad("a label is used as an amount", n)
        elif n["kind"] in ("copy", "calc"):
            if not leaves(n["tree"]):
                bad("cites no source value", n)
                continue
            try:
                v = replay(n["tree"], cells, periods)
            except (KeyError, ZeroDivisionError, AttributeError, ValueError) as e:
                bad(f"cannot be replayed: {e!r}", n)
                continue
            stated = Fraction(n["value"])
            if v != stated and not (_has(n["tree"], "cagr") and abs(v - stated) < Fraction(1, 10**7)):
                bad("the arithmetic does not give the stated value", n)
            shown = n["text"]
            if re.search(r"(?:^|[\s($€£¥])[-−](?:(?:[$€£¥]|[A-Z]{3}) ?)?\Z", text[:n["start"]]):
                shown = "-" + shown.lstrip("-")          # the reader sees a minus sign just before it
            why = shown_matches(shown, v, "sign" in n)
            if why:
                bad(why, n)
            count += 1
        else:
            bad(f"unknown kind {n['kind']}", n)
    for s, e in numeric_spans(text):
        if not any(a <= s and e <= b for a, b in covered):
            bad(f"number without provenance: {text[max(0, s - 20):e + 10]!r}")
    for m in WORD_RE.finditer(text):
        if not any(a <= m.start() and m.end() <= b for a, b in covered) and m.group().lower() not in cert["words"]:
            bad(f"number in words without provenance: {m.group()!r}")
    if docs is not None:
        for w, where in cert["words"].items():
            if w not in at(where, docs).lower():
                bad(f"the source does not contain the word {w!r}")
    flagged = [{"number": n["text"], "at": n["start"]} for n in cert["numbers"] if n["kind"] == "flagged"]
    return {"ok": not errors, "flagged": flagged, "numbers": len(cert["numbers"]), "replayed": count, "errors": errors,
            "notes": [{"number": n["text"], "notes": n["notes"]} for n in cert["numbers"] if n.get("notes")]}


def _has(tree, op) -> bool:
    return isinstance(tree, list) and (tree[0] == op or any(_has(t, op) for t in tree[1:]))


def main(argv: List[str]) -> int:
    cert = json.load(open(argv[0]))
    docs = json.load(open(argv[1])) if len(argv) > 1 else None
    r = verify(cert, docs["docs"] if isinstance(docs, dict) else docs)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r["ok"] else 1


def cli() -> None:
    sys.exit(main(sys.argv[1:]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
