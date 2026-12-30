"""The hidden expression language: grammar, incremental prefix check, evaluator.

    <<4213>>                               a copy of a number the sources print
    <<=(4213 - 3987) / 3987 * 100>>        a calculation over printed numbers
    <<=revenue_2025 - revenue_2024|mn1>>   the same with names, and a display format
    <<=sum(segment_*_2025)>>               a wildcard over names, inside an aggregate
    <<2025>>                               a label quoted from the source (year, form, note)
    <<?>>                                  the sources do not contain it

`step` advances the grammar one character at a time and returns None as soon as
the text can no longer become a valid expression. The decoder walks the
vocabulary with it, so a model cannot write a number the sources do not print, an
unknown name or an unclosed bracket. States are plain tuples, so the walk is cached.
"""
from __future__ import annotations

import bisect
import itertools
import re
from dataclasses import replace
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from .values import Ledger, PURE, Quantity, SCALE_WORD, TypeProblem, add, div, mul, negate, unit_text

AGGREGATES = ("sum", "avg", "min", "max", "count")
FUNCTIONS: Dict[str, Tuple[int, int]] = {   # name -> (fewest, most arguments)
    "sum": (1, 24), "avg": (1, 24), "min": (1, 24), "max": (1, 24), "count": (1, 24),
    "change": (2, 2), "pct_change": (2, 2), "pct_of": (2, 2), "cagr": (2, 2), "abs": (1, 1),
}
CONSTANTS = ("-1", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "100", "365")   # 100 only turns a ratio into a percentage
CONVERSIONS = {"1000": 10**3, "1000000": 10**6, "1000000000": 10**9}      # "/ 1000000" shows a value in millions
COMPARE = (">", "<", ">=", "<=")
FORMATS = ("pct0", "pct1", "pct2", "bps", "x1", "x2", "n0", "n1", "n2", "n3",
           "th0", "th1", "mn0", "mn1", "mn2", "bn0", "bn1", "bn2", "tn1", "tn2", "full0", "full2")
MAX_DEPTH = 5
MAX_OPERANDS = 24


def printed_forms(cell) -> List[str]:
    """How a model may write this source number: with commas or without, with its own sign or without."""
    m = re.search(r"\d[\d,]*(?:\.\d+)?|\.\d+", cell.shown or cell.raw)
    d = m.group().rstrip(",")
    ds = [d, "0" + d] if d.startswith(".") else [d, d.replace(",", "")] if "," in d else [d]
    whole, dot, rest = d.partition(".")
    if whole.isdigit() and len(whole) > 3:
        ds.append(f"{int(whole):,}{dot}{rest}")
    ds = list(dict.fromkeys(ds))
    out = ds + (["-" + x for x in ds] if cell.q.value < 0 else [])
    return out + ([x + "%" for x in out] if cell.q.percent else [])


def restated_forms(cell) -> List[Tuple[str, int]]:
    """"$1.1 billion" as 1100 (millions): the same value in a smaller scale, with that scale. And 16% as 0.16."""
    q, out = cell.q, []
    if q.percent and q.value:
        s = f"{float(abs(q.value)):.10f}".rstrip("0")
        return [(s, 0)] if 0 < abs(q.value) < 1 else []
    if not q.scale_known or q.scale < 10**3 or not q.value:
        return []
    k = q.scale // 1000
    while k >= 1:
        v = abs(q.value) / k
        if v.denominator == 1:
            out += [(f, k) for f in dict.fromkeys((str(v), f"{int(v):,}"))]
        k //= 1000
    return out


class Prefixes:
    """Prefix queries over a fixed set of strings."""

    def __init__(self, items: Sequence[str]):
        self.items = sorted(set(items))
        self.full = set(self.items)

    def any(self, p: str) -> bool:
        i = bisect.bisect_left(self.items, p)
        return i < len(self.items) and self.items[i].startswith(p)

    def all(self, p: str) -> List[str]:
        i = bisect.bisect_left(self.items, p)
        out = []
        while i < len(self.items) and self.items[i].startswith(p):
            out.append(self.items[i])
            i += 1
        return out


# A state is (mode, partial, stack, operands). `stack` holds one (function, args
# so far) pair per open bracket; "" is a plain bracket.
State = Tuple
SLOT: State = ("slot", "", (), 0)
DONE = "done"


class Grammar:
    def __init__(self, ledger: Ledger, labels: Sequence[str] = (), names: bool = True, restate: bool = False):
        """`restate`: the wider language of calculator calls. A source value may also be given in a smaller scale,
        results may be converted with 1000 and its powers, and if(a > b, 1, 0) counts."""
        self.wide = restate
        self.ledger = ledger
        self.names = Prefixes(list(ledger.cells) if names else [])
        self.funcs = Prefixes(list(FUNCTIONS) + ["if"] * restate)
        self.consts = Prefixes(CONSTANTS + (("0",) + tuple(CONVERSIONS) if restate else ()))
        self.formats = Prefixes(FORMATS)
        self.labels = Prefixes(labels)
        self._ends: Dict[str, Prefixes] = {}
        self.printed: Dict[str, List[str]] = {}       # "4213" -> the cells that print it
        for cid, c in ledger.cells.items():
            for form in printed_forms(c):
                self.printed.setdefault(form, []).append(cid)
        self.restated: Dict[str, int] = {}
        if restate:
            own = set(self.printed)
            for cid, c in ledger.cells.items():
                for form, k in restated_forms(c):
                    if form not in own:
                        self.printed.setdefault(form, []).append(cid)
                        self.restated[form] = k
        self.values = Prefixes(list(self.printed))

    def _endings(self, prefix: str) -> Prefixes:
        """Endings such as "_2025" that at least two names starting with `prefix` share."""
        hit = self._ends.get(prefix)
        if hit is None:
            count: Dict[str, int] = {}
            for n in self.names.all(prefix):
                rest = n[len(prefix):]
                for i in range(1, len(rest)):
                    if rest[i] == "_":
                        count[rest[i:]] = count.get(rest[i:], 0) + 1
            hit = self._ends[prefix] = Prefixes([k for k, v in count.items() if v >= 2])
        return hit

    def glob(self, pattern: str) -> List[str]:
        prefix, suffix = pattern.split("*")
        return [n for n in self.names.all(prefix) if n.endswith(suffix) and len(n) > len(prefix) + len(suffix)]

    def _operand_end(self, c: str, stack, ops) -> Optional[State]:
        """Characters that may follow a complete operand."""
        full = ops >= MAX_OPERANDS
        if c == " ":
            return ("after", " ", stack, ops)
        if self.wide and c in "<>|":
            if c == "|" or full or stack and stack[-1] != ("if", 0):
                return None
            return ("operand", c, stack[:-1] + (("if=", 0),) if stack else (("cmp", 0),), ops)
        if stack and (stack[-1][0] == "if" or stack[-1][0] == "cmp" and c in "),"):
            return None if c in ")," else ("operand", c, stack, ops) if c in "+-*/" and not full else None
        if stack and stack[-1][0] == "if=":
            fn, n = stack[-1]
            if c == ")":
                return ("after", "", stack[:-1], ops) if n == 2 else None
            if c == ",":
                return ("operand", ",", stack[:-1] + ((fn, n + 1),), ops) if n < 2 and not full else None
        if c in "+-*/":
            return None if full else ("operand", c, stack, ops)
        if c == ")" and stack:
            fn, n = stack[-1]
            if fn and n + 1 < FUNCTIONS[fn][0]:
                return None
            return ("after", "", stack[:-1], ops)
        if c == "," and stack and stack[-1][0]:
            fn, n = stack[-1]
            fewest, most = FUNCTIONS[fn]
            if n + 2 > most or (full and n + 1 >= fewest):
                return None
            return ("operand", ",", stack[:-1] + ((fn, n + 1),), ops)
        if not stack and c == "|":
            return ("format", "", (), ops)
        if not stack and c == ">":
            return ("close", ">", (), ops)
        return None

    def complete(self, s: State) -> bool:
        """The expression could end here. For the wide language, which has no closing characters of its own."""
        mode, part, stack, ops = s
        if stack and stack != (("cmp", 0),):
            return False
        return mode == "after" or mode == "value" and (part in self.values.full or part in self.consts.full and ops > 1)

    def step(self, s: State, c: str) -> Optional[State]:
        mode, part, stack, ops = s
        if mode == "slot":
            if c == "=":
                return ("operand", "", (), 0)
            if c == "?":
                return ("closing", "", (), 0)
            return ("label", c, (), 0) if self.labels.any(c) or self.values.any(c) else None
        if mode == "label":
            if c == ">" and (part in self.labels.full or part in self.values.full):
                return ("close", ">", (), 0)
            return ("label", part + c, (), 0) if self.labels.any(part + c) or self.values.any(part + c) else None
        if mode == "closing":
            return ("close", ">", (), ops) if c == ">" else None
        if mode == "close":
            return (DONE, "", (), ops) if c == ">" else None
        if mode == "operand":
            if c == "?" and not ops and not stack:
                return ("closing", "", (), 0)
            if c == "=" and part in ("<", ">"):
                return ("operand", part + "=", stack, ops)
            if c == " " and (part not in ("", " ") or self.wide and not part):
                return ("operand", " ", stack, ops)
            if c == "(":
                return ("operand", "", stack + (("", 0),), ops) if len(stack) < MAX_DEPTH else None
            if c.isdigit() or c in ".-":
                ok = self.values.any(c) or self.consts.any(c)
                return ("value", c, stack, ops + 1) if ok else None
            if self.names.any(c) or (self.funcs.any(c) and len(stack) < MAX_DEPTH):
                return ("ident", c, stack, ops + 1)
            return None
        if mode == "value":
            if part[-1] == "," and not self.values.any(part + c) and (part[:-1] in self.values.full or part[:-1] in self.consts.full):
                nx = self._operand_end(",", stack, ops)        # the comma was a separator after all
                return self.step(nx, c) if nx else None
            if c.isdigit() or c in ".%" or (c == "," and self.values.any(part + ",")):
                ok = self.values.any(part + c) or self.consts.any(part + c)
                return ("value", part + c, stack, ops) if ok else None
            if part in self.values.full:
                return self._operand_end(c, stack, ops)
            if ops == 1 and not stack and c in ">|":
                return None                     # a bare constant is not a figure
            return self._operand_end(c, stack, ops) if part in self.consts.full else None
        if mode == "ident":
            if c == "(":
                if (part in FUNCTIONS or part == "if" and self.wide) and len(stack) < MAX_DEPTH:
                    return ("operand", "", stack + ((part, 0),), ops - 1)
                return None
            if c == "*" and stack and stack[-1][0] in AGGREGATES and part.endswith("_") \
                    and part not in self.names.full and len(self.names.all(part)) >= 2:
                return ("glob", part + "*", stack, ops)
            if c.isalnum() or c == "_":
                p = part + c
                ok = self.names.any(p) or (self.funcs.any(p) and len(stack) < MAX_DEPTH)
                return ("ident", p, stack, ops) if ok else None
            return self._operand_end(c, stack, ops) if part in self.names.full else None
        if mode == "glob":
            if c.isalnum() or c == "_":
                prefix, suffix = (part + c).split("*")
                return ("glob", part + c, stack, ops) if self._endings(prefix).any(suffix) else None
            return self._operand_end(c, stack, ops) if len(self.glob(part)) >= 2 else None
        if mode == "after":
            if c == " " and part == " ":
                return None
            return self._operand_end(c, stack, ops)
        if mode == "format":
            if c == ">" and part in self.formats.full:
                return ("close", ">", (), ops)
            return ("format", part + c, (), ops) if self.formats.any(part + c) else None
        return None

    def run(self, s: Optional[State], text: str) -> Optional[State]:
        for c in text:
            if s is None:
                return None
            s = self.step(s, c)
        return s


# ---------------------------------------------------------------- parsing and evaluating
# Trees are JSON: ["cell", id], ["const", "2"], ["+", a, b], ["sum", a, b, ...]

def parse(text: str, grammar: Grammar) -> List:
    """Printed numbers become ["value", "4213"] and are resolved to cells afterwards."""
    pos = 0

    def skip():
        nonlocal pos
        while pos < len(text) and text[pos] == " ":
            pos += 1
        return text[pos] if pos < len(text) else ""

    def take(c):
        nonlocal pos
        if skip() != c:
            raise ValueError(f"expected {c!r} at {text[pos:]!r}")
        pos += 1

    def level(ops, below):
        nonlocal pos
        node = below()
        while skip() and text[pos] in ops:
            op = text[pos]
            pos += 1
            node = [op, node, below()]
        return node

    def atom():
        nonlocal pos
        c = skip()
        if c == "(":
            pos += 1
            node = sum_()
            take(")")
            return node
        m = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?").match(text, pos)
        while m and m.group() not in grammar.printed:         # "4,213, 5": as much of it as the sources print
            cut = m.group().rpartition(",")[0]
            m = re.compile(re.escape(cut)).match(text, pos) if "," in cut else None
        m = m or re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)%?").match(text, pos)
        if m:
            pos = m.end()
            return ["value", m.group()]
        m = re.compile(r"[a-z_][a-z0-9_]*").match(text, pos)
        if not m:
            raise ValueError(f"cannot read {text[pos:]!r}")
        pos = m.end()
        t = m.group()
        if skip() == "(" and t == "if":
            pos += 1
            node = compare()
            if node[0] not in COMPARE:
                raise ValueError("if() needs a comparison")
            args = []
            for _ in range(2):
                take(",")
                args.append(sum_())
            take(")")
            if args != [["value", "1"], ["value", "0"]]:
                raise ValueError("if() counts: it needs 1 and 0")
            return node
        if skip() == "(" and t in FUNCTIONS:
            pos += 1
            args = args_()
            take(")")
            return [t] + args
        if t in grammar.names.full:
            return ["cell", t]
        raise ValueError(f"unknown name {t!r}")

    def args_():
        nonlocal pos
        out = []
        while True:
            skip()
            m = re.compile(r"([a-z][a-z0-9_]*_)\*([a-z0-9_]*)").match(text, pos)
            if m and m.group(1) not in grammar.names.full:
                pos = m.end()
                out += [["cell", n] for n in grammar.glob(m.group())]
            else:
                out.append(sum_())
            if skip() != ",":
                return out
            pos += 1

    def product():
        return level("*/", atom)

    def sum_():
        return level("+-", product)

    def compare():
        nonlocal pos
        a = sum_()
        op = skip()
        if op not in ("<", ">"):
            return a
        pos += 1
        if text[pos : pos + 1] == "=":
            op, pos = op + "=", pos + 1
        return [op, a, sum_()]

    tree = compare()
    if skip():
        raise ValueError(f"unexpected {text[pos:]!r}")
    return tree


def _words(t: str) -> set:
    return {w for w in re.findall(r"[a-z]{3,}|(?:19|20)\d\d", t.lower())}


def _resolve(tree: List, grammar: Grammar, context: str, use: Dict[str, str]) -> Tuple[List, Dict[str, List[str]]]:
    """Decide which cell each printed number is. `context` is the text just before it.

    Several cells can print the same digits. The one whose row, column and period
    the text mentions wins; the others are recorded, so a reader sees the choice.
    """
    cells = grammar.ledger.cells
    said = _words(context)
    also: Dict[str, List[str]] = {}
    taken: List[str] = []
    chosen: Dict[str, str] = {}

    def pick(form: str, base: bool) -> str:
        if base and form in chosen:             # (a - b) / b: the base is the b above it, not another cell with its digits
            return chosen[form]

        def fit(cid):
            c = cells[cid]
            mine = _words(c.label) | ({c.q.period} if c.q.period else set())
            alike = not taken or any(cells[t].q.scale == c.q.scale for t in taken)
            return (cid not in taken, alike, len(mine & said) - 0.1 * len(mine - said), "row" in c.where)
        ids = grammar.printed[form]
        best = use.get(form) or max(ids, key=fit)
        if len(ids) > 1:
            also[best] = [i for i in ids if i != best][:8]
        taken.append(best)
        chosen[form] = best
        return best

    amounts = _amounts(tree)

    def go(t, op="", side=0, ratio=False, base=False):
        if t[0] == "value":
            form = t[1]
            # 8 in (17 - 8) / 8 is the source's 8, and so is the 8 in 17 / 8 * 100; 2 in (17 + 8) / 2 is a plain 2
            divisor = op == "/" and side == 2 and not (form in amounts or ratio)
            constant = form in CONSTANTS and (form not in grammar.printed or divisor or op == "*")
            if constant or grammar.wide and form == "0":
                return ["const", form]
            if form not in grammar.printed:
                raise ValueError(f"{form} is not in the sources")
            cid = pick(form, base)
            negative = cells[cid].q.value < 0
            return ["abs", ["cell", cid]] if negative and not form.startswith("-") else ["cell", cid]
        if t[0] in ("cell", "const"):
            return t
        if t[0] == "/" and t[1] == t[2] and t[1][0] == "value" and t[1][1] not in use:
            same = grammar.printed.get(t[1][1], [])          # two different values that happen to be equal
            top = pick(t[1][1], False) if len(same) > 1 else None
            others = [c for c in same if c != top and cells[c].label != cells[top].label] if top else []
            if others:
                taken.append(others[0])
                return ["/", ["cell", top], ["cell", others[0]]]
        share = t[0] == "*" and ["value", "100"] in t[1:] or ratio and t[0] == "/"
        if grammar.wide and t[0] in "*/" and t[2][0] == "value" and t[2][1] in CONVERSIONS:
            x = go(t[1])
            k = CONVERSIONS[t[2][1]]
            q = evaluate(normalise(x, grammar.ledger), grammar.ledger) if x[0] != "const" else None
            if q and not q.percent and (q.scale_known or t[0] == "/" and q.scale == 1):
                to = Fraction(q.scale * k) if t[0] == "/" else Fraction(q.scale, k)
                if to.denominator == 1 and to <= 10**12:
                    return ["show_in", x, ["const", str(to)]]
            return [t[0], x, ["const", t[2][1]]]
        args = [go(x, t[0], i + 1, base=base or t[0] == "/" and i == 1, ratio=share and not (t[0] == "/" and _averages(x_, t))) for i, x in enumerate(t[1:]) for x_ in [t[1]]]
        if t[0] == "*" and ["const", "100"] in args:        # x * 100 is how people write "as a percentage"
            other = args[0] if args[1] == ["const", "100"] else args[1]
            return ["percent", other]
        if t[0] == "-" and args[0][0] == "percent" and args[1] == ["const", "100"]:      # a / b * 100 - 100
            return ["percent", ["-", args[0][1], ["const", "1"]]]
        if t[0] == "/" and args[0][0] == "percent":          # 100 * a / b is (a / b) * 100
            return ["percent", ["/", args[0][1], args[1]]]
        if t[0] == "/" and args[1] == ["const", "100"]:      # "x * 27 / 100", where the source prints 27%
            f = args[0][1:] if args[0][0] == "*" else [args[0]]
            if sum(_is_percent(x, cells) for x in f) == 1:
                return args[0]
        return [t[0]] + args

    return go(tree), also


def _amounts(t: List, divisor: bool = False) -> set:
    """Printed numbers that stand somewhere a plain constant would not: added, subtracted or divided."""
    if t[0] == "value":
        return set() if divisor else {t[1]}
    if t[0] in ("cell", "const", "*"):
        return set() if t[0] != "*" else set().union(*[_amounts(x, True) for x in t[1:]])
    return set().union(*[_amounts(x, t[0] == "/" and i == 1) for i, x in enumerate(t[1:])])


def _averages(top: List, t: List) -> bool:
    """(a + b) / 2: the divisor is how many values were added."""
    return t[2] == ["value", str(_terms(top))] and _terms(top) > 1


def forms_in(tree: List) -> List[str]:
    if tree[0] == "value":
        return [tree[1]]
    return [] if tree[0] in ("cell", "const") else list(dict.fromkeys(f for t in tree[1:] for f in forms_in(t)))


def _assume_scale(tree: List, ledger: Ledger, scale: int) -> List:
    if tree[0] == "cell":
        q = ledger.cells[tree[1]].q
        bare = not q.scale_known and not q.percent and q.unit != PURE and q.scale == 1
        return ["in", tree, ["const", str(scale)]] if bare else tree
    return tree if tree[0] == "const" else [tree[0]] + [_assume_scale(t, ledger, scale) for t in tree[1:]]


def _points(tree: List, ledger: Ledger) -> List:
    """Plain numbers beside percentages: 28 next to 72% is 28%."""
    if tree[0] == "cell":
        q = ledger.cells[tree[1]].q
        return ["points", tree] if q.unit is None and not q.percent and q.scale == 1 and not q.scale_known else tree
    return tree if tree[0] == "const" else [tree[0]] + [_points(t, ledger) for t in tree[1:]]


def resolve(tree: List, grammar: Grammar, context: str) -> Tuple[List, Dict[str, List[str]], Quantity, List[str]]:
    """The best reading of the printed numbers whose units and scales agree, its value, and notes.

    If one value states its scale and another does not, and no other reading works,
    the second is read in the scale of the first. The receipt says so.
    """
    try:
        t, also, q = _resolve_all(tree, grammar, context)
        k = min((grammar.restated[f] for f in forms_in(tree) if grammar.restated.get(f)), default=0)
        if k and q.scale_known and q.scale > k and t[0] in "+-":
            q = replace(q, scale=k, places=max(q.places, 1))
        return t, also, q, []
    except TypeProblem as e:
        if "a percentage and a plain number" in str(e):
            t, also = _resolve(tree, grammar, context, {})
            t = _points(normalise(t, grammar.ledger), grammar.ledger)
            return t, also, evaluate(t, grammar.ledger), ["assumed: a value with no percent sign is a percentage like the others"]
        if "scale" not in str(e):
            raise
        t, also = _resolve(tree, grammar, context, {})
        k = {grammar.restated[f] for f in forms_in(tree) if grammar.restated.get(f)}
        scales = k or {grammar.ledger.cells[c].q.scale for c in cells_in(t) if grammar.ledger.cells[c].q.scale_known
                  and not grammar.ledger.cells[c].q.percent and grammar.ledger.cells[c].q.scale > 1}
        if len(scales) != 1:
            raise
        k = scales.pop()
        t = _assume_scale(normalise(t, grammar.ledger), grammar.ledger, k)
        return t, also, evaluate(t, grammar.ledger), [f"assumed: a value with no stated scale is read in {SCALE_WORD[k]}s like the others"]


def _resolve_all(tree: List, grammar: Grammar, context: str) -> Tuple[List, Dict[str, List[str]], Quantity]:
    many = [f for f in forms_in(tree) if len(grammar.printed.get(f, ())) > 1]
    first: Optional[Exception] = None
    for i, combo in enumerate(itertools.product(*[[None] + grammar.printed[f][:6] for f in many])):
        if i > 60:
            break
        t, also = _resolve(tree, grammar, context, {f: c for f, c in zip(many, combo) if c})
        try:
            t = normalise(t, grammar.ledger)
            if not cells_in(t):
                raise TypeProblem("a number must come from a source, not from constants alone")
            return t, also, evaluate(t, grammar.ledger)
        except TypeProblem as e:
            first = first or e
    raise first


def cells_in(tree) -> List[str]:
    if tree[0] == "cell":
        return [tree[1]]
    if tree[0] == "const":
        return []
    out: List[str] = []
    for a in tree[1:]:
        for c in cells_in(a):
            if c not in out:
                out.append(c)
    return out


def _year(period: Optional[str]) -> Optional[int]:
    m = re.search(r"(?:19|20)\d\d", period or "")
    return int(m.group()) if m else None


def normalise(tree: List, ledger: Ledger) -> List:
    """Put the two sides of a change in time order: change(new, old) = new - old."""
    if tree[0] in ("cell", "const"):
        return tree
    args = [normalise(a, ledger) for a in tree[1:]]
    if tree[0] in ("change", "pct_change", "cagr") and all(a[0] == "cell" for a in args):
        a, b = (_year(ledger.cells[x[1]].q.period) for x in args)
        if a and b and a < b:
            args.reverse()
    return [tree[0]] + args


def _terms(t: List) -> int:
    return _terms(t[1]) + 1 if t[0] == "+" else 1


def _is_percent(t: List, cells) -> bool:
    return t[0] == "cell" and cells[t[1]].q.percent


def _is_change(t: List) -> bool:
    """(a - b) / b is a change, so its sign is a direction."""
    return t[0] == "/" and t[1][0] == "-" or t[0] == "-" and t[1][0] == "/"


def evaluate(tree: List, ledger: Ledger) -> Quantity:
    op = tree[0]
    if op == "cell":
        return ledger.cells[tree[1]].q
    if op == "const":
        return Quantity.exact(tree[1])
    if op in ("-", "/", "change", "pct_change", "pct_of") and tree[1] == tree[2]:
        raise TypeProblem("both sides are the same value")
    a = [evaluate(x, ledger) for x in tree[1:]]
    if op == "points":
        return replace(a[0], value=a[0].value / 100, lo=a[0].lo / 100, hi=a[0].hi / 100, percent=True, unit=PURE)
    if op == "show_in":
        return replace(a[0], scale=int(tree[2][1]), scale_known=True, places=max(a[0].places, 2))
    if op in COMPARE:
        if a[0].scale_known != a[1].scale_known and max(q.scale for q in a) > 1 and not any(q.const for q in a):
            raise TypeProblem("cannot compare a value of known scale with one whose scale is not stated")
        x, y = (q.value for q in a)
        n = Fraction(int(x > y if op == ">" else x < y if op == "<" else x >= y if op == ">=" else x <= y))
        if all(q.const for q in a):
            raise TypeProblem("a number must come from a source, not from constants alone")
        return Quantity(n, n, n, PURE)
    if op == "count":
        if any(x[0] != "cell" for x in tree[1:]):
            raise TypeProblem("count takes source values")
        n = Fraction(len(a))
        return Quantity(n, n, n, PURE)
    if all(q.const for q in a):
        raise TypeProblem("a number must come from a source, not from constants alone")
    if op == "in":
        k = a[1].value
        return replace(a[0], value=a[0].value * k, lo=a[0].lo * k, hi=a[0].hi * k, scale=int(k), scale_known=True)
    if op == "+":
        last = tree[2]
        if last[0] == "/" and last[2] == ["const", str(_terms(tree))]:       # a + b / 2 is not an average
            raise TypeProblem("only the last value is divided")
        return add(a[0], a[1])
    if op == "-":
        return add(a[0], a[1], -1)
    if op == "*":
        return mul(a[0], a[1])
    if op == "/":
        if a[0].percent and tree[2][0] == "cell" and a[1].unit is None and a[1].scale == 1 and not a[1].scale_known and not a[1].percent:
            raise TypeProblem("cannot divide a percentage and a plain number")
        return div(a[0], a[1])
    if op in ("sum", "avg"):
        out = a[0]
        for q in a[1:]:
            out = add(out, q)
        out = replace(out, delta=False)
        return out if op == "sum" else (div(out, Quantity.exact(len(a))) if len(a) > 1 else out)
    if op in ("min", "max"):
        for q in a[1:]:
            add(a[0], q)       # units must agree
        return (min if op == "min" else max)(a, key=lambda q: q.value)
    if op == "percent":
        if a[0].unit not in (PURE, None):
            raise TypeProblem("only a ratio can be multiplied by 100")
        return a[0] if a[0].percent else replace(a[0], percent=True, unit=PURE, places=1, scale=1, delta=_is_change(tree[1]))
    if op == "abs":
        q = a[0] if a[0].value >= 0 else negate(a[0])
        return replace(q, delta=False)
    new, old = a
    if op == "change":
        return add(new, old, -1)
    if op == "pct_of":
        add(new, old)
        return replace(div(new, old), percent=True, unit=PURE, places=1)
    if old.value == 0:
        raise TypeProblem("percentage change from zero")
    if op == "pct_change":
        d = add(new, old, -1)
        base = old if old.value > 0 else negate(old)
        q = div(d, base)
        if not (old.lo <= 0 <= old.hi):   # new and old each appear once in new/old - 1
            sign = 1 if old.value > 0 else -1
            ends = [sign * (x / y - 1) for x in (new.lo, new.hi) for y in (old.lo, old.hi)]
            q = replace(q, lo=min(ends), hi=max(ends))
        return replace(q, percent=True, unit=PURE, places=1, scale=1, delta=True)
    if op == "cagr":
        ya, yb = (_year(ledger.cells[x[1]].q.period) if x[0] == "cell" else None for x in tree[1:])
        if not ya or not yb or ya == yb:
            raise TypeProblem("cagr needs two source values from different years")
        add(new, old)
        n = ya - yb
        r = new.value / old.value
        if r <= 0:
            raise TypeProblem("cagr needs values of the same sign")
        root = lambda x: Fraction(float(x) ** (1.0 / n)).limit_denominator(10**9) - 1
        ends = [root(x / y) for x in (new.lo, new.hi) for y in (old.lo, old.hi) if y and x / y > 0]
        return Quantity(root(r), min(ends), max(ends), PURE, True, 1, True, 1, delta=True)
    raise ValueError(f"unknown operation {op}")


def describe(q: Quantity) -> str:
    return "percentage" if q.percent else unit_text(q.unit)
