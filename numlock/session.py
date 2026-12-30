"""The decoder's state machine. Engine-neutral: it sees token ids and returns constraints.

    while not done:
        c = session.constraint()          # what the next token may be
        token = pick(c.apply(logits))     # any sampler
        session.observe(token)
    result = session.finish()             # visible text + receipt

In text the model writes freely, except for numbers. Digits must follow a number
that the sources print; once it is complete, the decoder adds its unit and scale.
When the model wants digits that no source prints, that probability moves to the
opener `<<=`: the number has to be calculated. Inside the tag only valid
expressions over source values are possible. At `>>` the value is computed here
and its digits are forced. Nothing between `<<` and `>>` is shown to the reader.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from os.path import commonprefix
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np

from .receipt import build_receipt
from .expr import AGGREGATES, DONE, SLOT, Grammar, Prefixes, _words, evaluate, parse, resolve
from .foresee import calculation
from .render import render
from .values import Ledger, PURE, SYMBOL_CURRENCY, TypeProblem, claim_matches, negate
from .verify import WORD_RE as _WORDS, numeric_spans, shown_matches
from .vocab import NUMBER_WORDS, Vocab

NOT_FOUND = "[not in sources]"
MAX_RETRIES = 2
ESCAPE_MASS = 0.02     # the model wants a number that is not there: stop it and say so, out of sight
_ADJACENT = re.compile(r"(?:\d[.,:]|(?:^|\s)[.,])\Z")
_WORD = re.compile(r"[^\W\d_]*\Z")
_STEM = re.compile(r"[^\s(\[{\"'“‘$€£¥*]*\Z")
_WORD_BEFORE = re.compile(r"([A-Za-z]+)\.?[^\w\n]*\Z")
TIMES = re.compile(r"(?:[*×]|multipl\w+ by|\btimes)\s*\Z")     # "x 100" turns a ratio into a percentage
_CLAIM = re.compile(r"(?:[$€£¥])?\d[\d,]*(?:\.\d+)?(?:%| bps\b|x\b| (?:thousand|million|billion|trillion)\b)?|[^\W\D]+")
DIVIDE = re.compile(r"(?:\bdivid\w+ (?:the \w+ )?by|[/÷])\s*\Z")
_OPERAND = re.compile(r"[A-Za-z_][\w*]*|[\d,.]*\d%?")
_ANSWER = re.compile(r"Answer:\W*\Z")
_LINE_START = re.compile(r"\n[ \t]*(?:[*#>]+[ \t]*)?\Z")


def abs_quantity(q):
    return q if q.value >= 0 else negate(q)


@dataclass
class Constraint:
    force: Optional[int] = None              # exactly this token
    allow: Optional[np.ndarray] = None       # one of these tokens
    ban: Tuple[np.ndarray, ...] = ()         # anything but these
    move_from: Optional[np.ndarray] = None   # the probability of these tokens ...
    move_to: int = -1                        # ... goes to this one
    keep: Optional[np.ndarray] = None        # exempt from ban
    escape: int = -1                         # taken when the allowed tokens hold almost no probability
    rest: int = -1                           # with `allow`: receives the probability of every other token

    def permits(self, token: int) -> bool:
        """Whether a decoder that applied this constraint could have written `token`."""
        if self.force is not None:
            return token == self.force
        if self.allow is not None:
            return token in self.allow or token in {x for x in (self.escape, self.rest) if x >= 0} \
                or (self.move_from is not None and token == self.move_to)
        return not any(token in ids for ids in self.ban) or token == self.move_to \
            or (self.keep is not None and token in self.keep)

    def intent(self, logits: np.ndarray) -> int:
        """1 if `move_to` would be taken for the sake of the moved tokens, -1 if the model chose it itself."""
        if self.move_from is None or not len(self.move_from):
            return -1
        return 1 if _lse(logits[self.move_from]) > logits[self.move_to] else -1

    def apply(self, logits: np.ndarray) -> np.ndarray:
        """Reference implementation on a 1-D array; engines have their own on device."""
        out = np.full_like(logits, -np.inf)
        if self.force is not None:
            out[self.force] = 0.0
            return out
        if self.allow is not None and self.rest >= 0:
            other = logits.copy()
            other[self.allow] = -np.inf
            out[self.allow] = logits[self.allow]
            if self.move_from is not None and len(self.move_from):
                out[self.move_to] = _lse(logits[self.move_from])
                other[self.move_from] = -np.inf
            out[self.rest] = np.logaddexp(out[self.rest], _lse(other))
            return out
        if self.allow is not None:
            top = logits.max()
            if self.escape >= 0 and np.exp(logits[self.allow] - top).sum() < ESCAPE_MASS * np.exp(logits - top).sum():
                out[self.escape] = 0.0
                return out
            out[self.allow] = logits[self.allow]
            return out
        out = logits.copy()
        for ids in self.ban:
            out[ids] = -np.inf
        if self.keep is not None:
            out[self.keep] = logits[self.keep]
        if self.move_from is not None and len(self.move_from):       # after the bans: a banned opener takes only this
            out[self.move_to] = np.logaddexp(out[self.move_to], _lse(logits[self.move_from]))
        return out


def _lse(x: np.ndarray) -> float:
    top = x.max() if len(x) else -np.inf
    return top + np.log(np.exp(x - top).sum()) if np.isfinite(top) else -np.inf


@dataclass
class Result:
    text: str                 # what the reader sees
    raw: str                  # with the hidden expressions
    receipt: Dict
    tokens: int
    forced: int               # tokens the decoder supplied


class Session:
    """mode "block": a number without provenance cannot be written.
    names: the prompt shows the names of the values, so expressions may use them.
    mode "flag": the model writes what it wants; numbers without provenance are marked in the receipt."""

    def __init__(self, ledger: Ledger, vocab: Vocab, *, lists: bool = True, mode: str = "block",
                 names: bool = False, grammar: Optional[Grammar] = None):
        if mode not in ("block", "flag"):
            raise ValueError("mode is 'block' or 'flag'")
        self.ledger, self.vocab, self.lists, self.mode = ledger, vocab, lists, mode
        self.grammar = grammar or Grammar(ledger, names=names)
        self.quoted: FrozenSet[str] = frozenset(w for w in ledger.words if w in NUMBER_WORDS)
        self.visible = ""
        self.raw = ""
        self.numbers: List[Dict] = []
        self.abstained = 0
        self.problems: List[str] = []
        self.pending: List[int] = []
        self.state = None                  # None in text; a grammar state inside an expression
        self.hidden = ""
        self.stem = ""
        self.retries = 0
        self.failed: set = set()           # calculations already refused for this number
        self.last_end = -1                 # where the last number ended in the visible text
        self.last_units: FrozenSet[str] = frozenset()
        self.ordinal = 0
        self.ordinal_ids: Dict[int, int] = {}
        self.tokens = self.forced = 0
        self._allowed: Dict = {}
        self.num: Optional[str] = None          # digits typed so far, when the model is copying a number
        self.forms: List[Prefixes] = []         # what those digits may become
        self._cont: Dict[int, str] = {}         # tokens that carry the number on
        self._ending: Optional[Tuple] = None    # (digits, entry, Rendered or None, what comes after them)
        self._mute = False                      # pending tokens are already in the visible text
        self._calc_next = False                 # a number the sources do not print must be a calculation
        self._closing: Optional[int] = None     # index of the number whose digits are being forced

    # ------------------------------------------------------------ what may come next

    def constraint(self) -> Constraint:
        if self.pending:
            return Constraint(force=self.pending[0])
        if self.state is not None:
            can = self.state[0] in ("label", "value", "ident") and self.retries < MAX_RETRIES
            return Constraint(allow=self._inside(), escape=self.vocab.bang if can else -1)
        if self.num is not None:
            return self._in_number()
        v, after, self._cont = self.vocab, None, {}
        if self.mode == "flag":
            return Constraint(ban=(v.unsafe,))
        tail = self.visible[self.last_end:] if self.last_end >= 0 else None
        if tail is not None and re.fullmatch(r"[\s\-]*[^\W\d_]*", tail):
            after = self.last_units
        # a finished number is a word boundary: "10-K" + " million" starts a new word
        partial = _WORD.search(self.visible[-40:] if tail is None else tail[-40:]).group().lower()
        bans = [v.banned, v.word_bans(partial, self.quoted, after)]
        if len(self.visible) == self.last_end or _ADJACENT.search(self.visible[-4:]):
            return Constraint(ban=tuple(bans + [v.openers]))       # two numbers must not run together
        self.forms = self._forms()
        self._cont = v.carry_on(self.forms, "")
        self.ordinal_ids = {}
        if self.lists and _LINE_START.search(self.visible[-20:]):
            for n in {1, self.ordinal + 1}:
                self.ordinal_ids[v.encode(str(n))[0]] = n
        first, other = v.split_digits(frozenset(self._cont) | frozenset(self.ordinal_ids))
        return Constraint(ban=tuple(bans), move_from=other, move_to=v.opener, keep=first)

    def _forms(self) -> List[Prefixes]:
        self.stem = _STEM.search(self.visible[-40:]).group()
        key = ("labels", *sorted(self._labels()))
        hit = self._allowed.get(key)
        if hit is None:
            hit = self._allowed[key] = Prefixes(key[1:])
        return [hit, self.grammar.values]

    def _in_number(self) -> Constraint:
        """Some digits are written. Go on with a number the sources print, end it, or give it up."""
        v, part = self.vocab, self.num
        self._cont = v.carry_on(self.forms, part)
        go_on, other = v.split_digits(frozenset(self._cont))
        self._ending = end = self._end_of(part)
        if end is None:
            return Constraint(allow=go_on, escape=v.opener) if len(go_on) else Constraint(force=v.opener)
        _, entry, r, unit = end
        if isinstance(r, str):                     # complete, but it cannot stand here ("$" before a percentage)
            return Constraint(allow=go_on, rest=v.opener) if len(go_on) else Constraint(force=v.opener)
        if unit:
            if part.isdigit() and len(part) <= 3:      # "5" and then "." is on its way to 5.8, which no source prints
                other = np.union1d(other, [t for m in ".," for t in v.encode(m)[:1] if t not in self._cont]).astype(other.dtype)
            return Constraint(allow=go_on, rest=v.encode(unit)[0], move_from=other, move_to=v.opener)
        bans = (v.banned, v.word_bans("", self.quoted, self._units(entry)), v.openers)
        if part[-1] == "," and sum(c.isdigit() for c in part) > 3:
            return Constraint(ban=bans, keep=go_on)           # "2023,2024" is two numbers
        return Constraint(ban=bans, keep=go_on, move_from=other, move_to=v.opener)

    def _end_of(self, part: str) -> Optional[Tuple]:
        """What the digits written so far are, if the number ended here."""
        for body in (part, part[:-1] if part[-1:] in (",", ".") else ""):
            if body and any(body in f.full for f in self.forms):
                break
        else:
            return None
        entry = self._label(body)
        if entry:
            return body, entry, None, ""
        try:
            entry, r = self._sourced(body, "")
        except (TypeProblem, ValueError) as e:
            return body, None, str(e), ""
        m = re.search(r"\d[\d,]*(?:\.\d+)?|\.\d+", r.text)
        unit = r.text[m.end():]
        return body, entry, r, unit[1:] if body.endswith("%") else unit

    def _end_number(self, unit: str = "") -> None:
        body, entry, r, _ = self._ending
        extra = self.num[len(body):]
        self._add(r.text if r else body, entry)
        self.visible += extra
        self.num = self._ending = None

    def _add(self, text: str, entry: Dict) -> None:
        lead = len(text) - len(text.lstrip(" "))
        self.numbers.append({**entry, "start": len(self.visible) + lead, "text": text.strip(" ")})
        self.visible += text
        self.last_end = len(self.visible)
        self.last_units = self._units(entry)
        self.retries = 0

    def _digits(self, token: int, text: str) -> None:
        """A token while a number is being written."""
        if self._mute or token in self._cont:
            self.num += text
            if self.pending:
                return
            self._mute = False
            options = [x for f in self.forms for x in f.all(self.num)]
            if sum(c.isdigit() for c in self.num) >= 3:       # enough to know which number is meant
                rest = commonprefix(options)[len(self.num):]
                if rest:
                    self.pending, self._mute = self.vocab.encode(rest), True
            return
        end = self._ending
        if token == self.vocab.opener:
            why = end[2] if end and isinstance(end[2], str) else ""
            self.num = self._ending = None
            self._calc_next = True
            self._problem(why or "not printed, calculate")
        elif end[3]:
            rest = self.vocab.encode(end[3])[1:]
            self._end_number()
            self.pending, self._mute = rest, bool(rest)
        elif text in (".", ",") and self.num[-1:] not in (".", ","):
            self.num += text               # "15" + ".": the end of a sentence, or a decimal no source prints
        else:
            self._end_number()
            self.visible += text

    def _labels(self) -> List[str]:
        """What may be quoted here: the rest of a label already begun ("Q" + "3"), or a whole one."""
        if self.visible.rstrip(" \t\n*_")[-1:] in SYMBOL_CURRENCY:
            return []                      # "$" + "2024" would turn a year into an amount
        out = {l for l in self.ledger.labels}
        if self.stem:
            out = {l for l in out if l.isdigit()}
            out |= {l[len(self.stem):] for l in self.ledger.labels
                    if l.startswith(self.stem) and len(l) > len(self.stem)}
        word = _WORD_BEFORE.search(self.visible[-60:])
        if word:
            out |= {l for l, words in self.ledger.after.items() if word.group(1).lower() in words}
        if TIMES.search(self.visible[-40:]):
            out.add("100")
        out |= set(self._counts())
        return [l for l in out if any(c.isdigit() for c in l)]

    def _counts(self) -> Dict[str, List[int]]:
        """After "divided by": how many amounts, or how many years, this line has just listed."""
        if not DIVIDE.search(self.visible[-40:]):
            return {}
        line, out = self.visible.rfind("\n") + 1, {}
        for kind in ("label", "copy"):
            seen = {n["text"]: n["start"] for n in self.numbers if n["kind"] == kind and n["start"] >= line}
            if 2 <= len(seen) <= 12:
                out[str(len(seen))] = sorted(seen.values())
        return out

    def _inside(self) -> np.ndarray:
        key = (self.state, tuple(self.grammar.labels.items)) if self.state[0] in ("slot", "label") else self.state
        hit = self._allowed.get(key)
        if hit is None:
            hit = self._allowed[key] = self.vocab.allowed(self.grammar, self.state)
        return hit

    # ------------------------------------------------------------ what came

    def observe(self, token: int, intent: int = -1) -> None:
        """`intent` is Constraint.intent of the same step; it only matters when `token` is the opener."""
        self.tokens += 1
        if self.pending:
            if token != self.pending[0]:
                raise ValueError(f"token {token} is not the forced token {self.pending[0]}")
            self.pending.pop(0)
            self.forced += 1
        text = self.vocab.text[token] if token < self.vocab.size else None
        if text is None:
            return
        self.raw += text
        if self.num is not None:
            self._digits(token, text)
        elif self._mute:
            self._mute = bool(self.pending)
        elif self.state is not None and self.state[0] == "note":
            if not self.pending:           # the note has been shown to the model; open the slot again
                self.state = None
                self.pending = [self.vocab.opener] + (self.vocab.encode("=") if self._calc_next else [])
                self._calc_next = False
        elif self.state is not None:
            self._read(text)
        elif "<<" in text and self._closing is None:
            head, _, rest = text.partition("<<")
            self.visible += head
            self._open(rest)
            if intent >= 0 and not rest:       # it wanted digits that no source prints
                self.pending = self.vocab.encode("=")
        else:
            if token in self.ordinal_ids and self._closing is None and not self.pending:
                self._ordinal(self.ordinal_ids[token], text)
                return
            if self.mode == "block" and token in self._cont and self._closing is None and not self.pending:
                self.num = ""
                self._digits(token, text)
                return
            self.visible += text
            if self._closing is not None and not self.pending:
                self._closing = None
                self.last_end = len(self.visible)

    def _ordinal(self, n: int, text: str) -> None:
        """A list marker: the decoder counts, the model does not."""
        start, self.ordinal = len(self.visible), n
        self.visible += text
        rest = f"{n}"[len(text):] + "."
        self.numbers.append({"kind": "ordinal", "start": start, "text": str(n)})
        self.pending = self.vocab.encode(rest)
        self.ordinal_ids = {}

    def _open(self, rest: str) -> None:
        self.state, self.hidden = SLOT, ""
        self.forms = self._forms()
        self.grammar = copy.copy(self.grammar)
        self.grammar.labels = self.forms[0]
        if rest:
            self._read(rest)

    def _read(self, text: str) -> None:
        if text == "!":
            self._calc_next = self.state[0] == "label"
            self._problem("not printed" + (", calculate" if self._calc_next else ""))
            return
        nx = self.grammar.run(self.state, text)
        if nx is None:
            raise ValueError(f"{text!r} is not valid after {self.hidden!r}")
        self.state = nx
        self.hidden += text
        if nx[0] == DONE:
            self._close()
        elif not self.pending:
            jump = self._certain()
            if jump:
                self.pending = self.vocab.encode(jump)

    def draft(self) -> List[int]:
        """A guess at the next tokens, for an engine that can check several in one pass.

        The sources limit what a number can be, and most calculations have one of a few shapes, so
        the guess is often right. It is only a guess: the engine must keep a token only if the model
        would have chosen it under `constraint`, so a wrong guess costs time and never changes the answer.
        """
        if self.pending or self.mode == "flag":
            return []
        if self.state is not None:
            text = self._guess()
        elif self.num and not _ANSWER.search(self.visible[-20:]):       # an answer is more often calculated
            options = {x for f in self.forms for x in f.all(self.num)}
            text = options.pop()[len(self.num):] if len(options) == 1 else ""
        else:
            text = ""
        return self.vocab.encode(text) if text else []

    def fork(self) -> "Session":
        """A copy that can run ahead on a guess while this one stays where it is."""
        s = copy.copy(self)
        s.numbers = [dict(n) for n in self.numbers]
        s.problems, s.pending, s.failed = list(self.problems), list(self.pending), set(self.failed)
        s._cont, s.ordinal_ids = dict(self._cont), dict(self.ordinal_ids)
        return s

    def _guess(self) -> str:
        h, part = self.hidden, self.state[1] if self.state[0] == "value" else ""
        if not h.startswith("=") or self.state[0] == "note":
            return ""
        if part:
            options = set(self.grammar.values.all(part))
            if len(options) > 1:           # prefer what the answer has already quoted
                options = {n["expr"] for n in self.numbers if n["kind"] == "copy"} & options
            if len(options) != 1:
                return ""
            whole = options.pop().rstrip("%")
            style = re.findall(r"\d{4,}|\d,\d{3}", self.raw[self.raw.find("<<=") :] if "<<=" in self.raw else "")
            if "," in whole and "," not in part and not (style and "," in style[-1]):
                whole = whole.replace(",", "")         # inside calculations models mostly leave commas out
            if not whole.startswith(part):
                return ""
            h += whole[len(part):]
        n = _OPERAND.findall(h)
        if not n:
            shape = calculation(self)
            return shape[len(h):] if shape.startswith(h) else ""
        if len(n) >= 2:
            a, b = n[:2]
            for shape in (f"=({a} - {b}) / {b} * 100>>", f"={a} / {b} * 100>>", f"={a} - {b}>>"):
                if shape.startswith(h):
                    return shape[len(self.hidden):]
        return h[len(self.hidden):]

    def _certain(self) -> str:
        """Characters with only one possible continuation, so the model need not be asked."""
        mode, part, stack, _ = self.state
        g = self.grammar
        if mode == "closing":
            return ">>"
        if mode == "close":
            return ">"
        if mode == "format" and part in g.formats.full and len(g.formats.all(part)) == 1:
            return ">>"
        if mode == "label":
            c = sorted(set(g.labels.all(part) + g.values.all(part)))
            rest = commonprefix(c)[len(part):]
            return rest + (">>" if len(c) == 1 else "")
        if mode == "value" and sum(c.isdigit() for c in part) >= 3 and part not in g.consts.full:   # 100 may be all of it
            return commonprefix(g.values.all(part))[len(part):]
        if mode == "ident" and not g.funcs.any(part):
            if part.endswith("_") and any(f in AGGREGATES for f, _ in stack):
                return ""
            rest = commonprefix(g.names.all(part))[len(part):]
            return rest if len(rest) > 1 else ""
        return ""

    def _close(self) -> None:
        body = self.hidden[:-2]
        self.state = None
        if body == "?":
            self.abstained += 1
            self._emit(NOT_FOUND, None)
            return
        if body == "100" and TIMES.search(self.visible[-40:]):
            self.retries = 0
            self._emit(body, {"kind": "constant"})
            self.last_units = frozenset()
            return
        entry = None if body.startswith("=") else self._label(body)
        if entry:
            self.retries = 0
            self._emit(body, entry)
            self.last_units = frozenset()
            return
        source, _, fmt = body.lstrip("=").partition("|")
        try:
            entry, r = self._sourced(source, fmt)
        except (TypeProblem, ValueError) as e:
            why = str(e)
            if source in self.failed:
                self.retries = MAX_RETRIES         # the same calculation again: more tries will not help
            elif re.search(r"\S [-+] \S+ ?/", source) and "(" not in source:
                why += ", put brackets around the sum or difference"
            self.failed.add(source)
            self._problem(why)
            return
        self.retries = 0
        self.last_units = self._units(entry)
        self._emit(r.text, entry)

    def _label(self, body: str) -> Optional[Dict]:
        """The entry for a year, form or note number; None if `body` is an amount."""
        if not self.forms or body not in self.forms[0].full:
            return None
        if body == "100" and TIMES.search(self.visible[-40:]):
            return {"kind": "constant"}
        counts = self._counts()
        if body in counts:
            return {"kind": "count", "of": counts[body]}
        whole = self.stem + body
        name = whole if whole in self.ledger.labels else body
        if body in self.grammar.printed and name not in self.ledger.labels:
            return None
        where = self.ledger.labels.get(name)
        if where is not None:
            return {"kind": "label", "label": name, "where": where}
        word = _WORD_BEFORE.search(self.visible[-60:]).group(1).lower()
        return {"kind": "label", "label": name, "where": self.ledger.after[body][word], "after": word}

    def _sourced(self, source: str, fmt: str):
        """The entry and the text of a copied or calculated amount."""
        tree, also, q, notes = resolve(parse(source, self.grammar), self.grammar, self.visible[-300:])
        signed = source.lstrip().startswith("-")
        if tree[0] == "abs" and tree[1][0] == "cell" and "abs" not in source:
            tree = tree[1]            # a plain copy keeps the source's sign; the wording may carry it
            q = evaluate(tree, self.ledger)
        copied = tree[1] if tree[0] == "cell" else None
        r = render(q, fmt, self.visible, copied, signed)
        return {"kind": "copy" if copied else "calc", "expr": source.strip(), "tree": tree, "q": q,
                "format": r.format, "notes": notes + r.notes, "magnitude": r.magnitude, "also": also}, r

    @staticmethod
    def _units(entry: Dict) -> FrozenSet[str]:
        """Unit words that may still follow a finished number."""
        q = entry.get("q")
        if q is None:
            return frozenset()
        if entry["format"][0] == "n" and q.unit == PURE and not q.percent and q.scale == 1:
            return frozenset({"times", "x"})
        return frozenset({"percentage"}) if q.percent and q.delta else frozenset()

    def _problem(self, why: str) -> None:
        """Tell the model what was wrong, out of the reader's sight, and let it try again."""
        self.problems.append(why)
        self.retries += 1
        if self.retries > MAX_RETRIES:
            self.retries = 0
            self.abstained += 1
            self._emit(NOT_FOUND, None)
            return
        bang = "" if self.raw.endswith("!") else "!" if self.raw.endswith("<<") else "<<!"
        self.pending = self.vocab.encode(f"{bang}{re.sub(r'[<>]', '', why)}>>")
        self.state = ("note", "", (), 0)

    def _emit(self, text: str, entry: Optional[Dict]) -> None:
        self.failed = set()
        self.pending = self.vocab.encode(text)
        self._closing = len(self.numbers) if entry else -1
        if entry:
            lead = len(text) - len(text.lstrip(" "))
            self.numbers.append({**entry, "start": len(self.visible) + lead, "text": text.strip(" ")})

    # ------------------------------------------------------------ flag mode

    def _flag(self) -> None:
        """Find the source of every number the model wrote on its own; mark the ones that have none."""
        whole, found = self.visible, []
        spans = [(m.start(), m.end()) for m in _CLAIM.finditer(whole)]
        for m in _WORDS.finditer(whole):
            if m.group().lower() not in self.quoted:
                spans.append((m.start(), m.end()))
        for a, b in sorted(spans):
            if any(a < n["start"] + len(n["text"]) and n["start"] < b for n in self.numbers + found):
                continue
            text = whole[a:b]
            self.visible = whole[:a]
            found.append({"start": a, "text": text, **(self._explain(text, whole[a + len(text):]) or {"kind": "flagged"})})
        self.visible = whole
        held = [(n["start"], n["start"] + len(n["text"])) for n in self.numbers + found]
        rest = numeric_spans(whole) + [m.span() for m in _WORDS.finditer(whole) if m.group().lower() not in self.ledger.words]
        found += [{"start": a, "text": whole[a:b], "kind": "flagged"} for a, b in rest
                  if not any(x <= a and b <= y for x, y in held)]           # other scripts, digits run together
        self.numbers = sorted(self.numbers + found, key=lambda n: n["start"])

    def _explain(self, text: str, after: str) -> Optional[Dict]:
        self.forms = self._forms()
        m = _LINE_START.search(self.visible[-20:])
        if (m or not self.visible.strip()) and text.isdigit() and len(text) < 3 and after.startswith("."):
            return {"kind": "ordinal"}
        unit = re.match(r"\s*(%|percent|thousand|million|billion|trillion)", after)
        entry = None if unit else self._label(text)
        if entry:
            return entry
        digits = re.search(r"[\d.,]*\d%?", text)
        exact = self.grammar.printed.get(digits.group(), []) if digits else []
        tight = digits and sum(c.isdigit() for c in digits.group().lstrip("0.")) >= 2
        said = _words(self.visible[-300:])
        cells = self.ledger.cells
        fits = [c for c in (exact or (cells if tight else []))
                if claim_matches(text, abs_quantity(cells[c].q)) and shown_matches(text, abs(cells[c].q.value), False) is None]
        if not fits:
            return None
        best = max(fits, key=lambda c: (len(_words(cells[c].label) & said), "row" in cells[c].where))
        q, neg = cells[best].q, cells[best].q.value < 0
        rounded = [] if best in exact else ["rounded from the source value"]
        minus = bool(re.search(r"[-−]\s?\Z", self.visible))
        tree = ["cell", best] if not neg or minus else ["abs", ["cell", best]]
        return {"kind": "copy", "expr": text, "tree": tree, "q": q if not neg or minus else abs_quantity(q), "format": "as written",
                "notes": rounded, "magnitude": False, "also": {best: [c for c in fits if c != best][:8]} if len(fits) > 1 else {}}

    # ------------------------------------------------------------ the end

    def finish(self, meta: Optional[Dict] = None) -> Result:
        """Close the answer. A number cut off half way (a token limit) is removed, not shown."""
        if self.num is not None:
            self._ending = self._end_of(self.num) if self.num else None
            if self._ending and not isinstance(self._ending[2], str):
                self._end_number()
        if self.mode == "flag":
            self._flag()
        if self.pending and self.numbers and self.state is None and self._closing not in (None, -1):
            self.visible = self.visible[: self.numbers.pop()["start"]]
        elif self.pending and self.numbers and self.numbers[-1]["kind"] == "ordinal" and self.state is None \
                and self.visible.endswith(self.numbers[-1]["text"]) is False \
                and len(self.visible) < self.numbers[-1]["start"] + len(self.numbers[-1]["text"]):
            self.visible = self.visible[: self.numbers.pop()["start"]]
        cert = build_receipt(self.visible, self.numbers, self.ledger, self.abstained, self.problems, meta)
        return Result(self.visible, self.raw, cert, self.tokens, self.forced)
