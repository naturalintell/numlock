"""Questions answered in the model's own calculator format, without the calculator.

A model trained to call tools writes its best expressions inside a tool call. So when it decides to call,
the decoder writes the wrapper itself, holds the expression to numbers the sources print, works out the
value from the ledger, and writes the reply the tool would have sent. The model then states the answer, and may
only write that value or a number from the sources. Nothing leaves the decoding loop.
"""
from __future__ import annotations

import copy
import re
from typing import Dict, List, Optional

from .expr import COMPARE, Grammar, evaluate
from .ingest import add_text
from .prompt import TOOL
from .render import digits
from .session import Session
from .values import PURE, Ledger, Quantity
from .vocab import Vocab

SHORT = "Reply with only one line: \"Answer: \" followed by the answer."
AGAIN = "Again, the parts of the sources closest to the question, and the same task."


class CallFormat:
    """How a model family writes a calculator call. These are the Hermes / Qwen markers."""
    start = "<tool_call>"
    before = '<tool_call>\n{"name": "calculator", "arguments": {"expression":'
    quote = ' "'
    end = '"}}'
    reply = ('"}}}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n{value}\n</tool_response><|im_end|>\n'
             '<|im_start|>assistant\nAnswer:')


def messages(context: str, question: str, look: str = "") -> List[Dict]:
    task = f"Question: {question}\n\n{SHORT}"
    body = f"Sources\n\n{context}\n\nTask\n\n{task}"
    if look:
        body += f"\n\n{AGAIN}\n\n{look}\n\nTask\n\n{task}"
    return [{"role": "system", "content": TOOL}, {"role": "user", "content": body}]


def restatements(q: Quantity, value: str) -> List[str]:
    """The same result in another form: 0.1519 is 15.2%, 15.2% is 0.152, and 1,320.8 may be rounded to 1,321."""
    out = []
    sign = "-" if q.value < 0 else ""
    if not q.percent and q.unit in (PURE, None) and q.scale == 1 and abs(q.value) < 10 and q.value.denominator != 1:
        out += [f"{sign}{digits(q.value * 100, places)[0]}%" for places in (1, 2)]
    if q.percent and q.value:
        out += [f"{sign}{digits(q.value * 100, 2)[0]}%", sign + digits(q.value, 4)[0]]
    m = re.search(r"\d[\d,]*\.(\d+)", value)
    shown = q.value * 100 if q.percent else q.value / q.scale
    for places in range(len(m[1]) - 1, -1, -1) if m else ():
        if abs(shown) * 10**places >= 10:                 # two digits that matter, or it is no longer the same figure
            out.append(value[:m.start()] + digits(shown, places)[0] + value[m.end():])
    return list(dict.fromkeys(x for x in out if x != value))


class Calculation:
    """The outcome of one expression: a value with its provenance, or the reason there is none."""

    def __init__(self, ledger: Ledger, vocab: Vocab, expr: str, grammar: Optional[Grammar] = None):
        self.expr, self.value, self.told, self.error, self.entry = expr.strip(), "", "", "", None
        s = Session(ledger, vocab, lists=False, grammar=grammar or Grammar(ledger, names=False, restate=True))
        try:
            self.entry, r = s._sourced(self.expr, "")
            self.value = r.text.strip()
            if self.entry["tree"][0] in COMPARE:                    # a bare comparison is a yes or a no, not a figure
                self.value, self.told, self.entry = "", "true" if self.value == "1" else "false", None
        except (ValueError, KeyError, ZeroDivisionError) as e:      # TypeProblem is a ValueError
            self.error = f"error: {e}"[:88]

    @property
    def reply(self) -> str:
        return self.value or self.told or self.error


class Stating(Session):
    """Writes the final answer after a calculation, whose value may be quoted like a source number."""

    def __init__(self, ledger: Ledger, vocab: Vocab, calc: Calculation):
        more = ledger
        self.results = {}
        if calc.value:
            more = copy.copy(ledger)
            for k, v in vars(ledger).items():
                if isinstance(v, (dict, list, set)):
                    setattr(more, k, copy.copy(v))
            for text in [calc.value] + restatements(calc.entry["q"], calc.value):
                add_text(more, "result " + text, "result")
            self.results = {k for k in more.cells if k not in ledger.cells}
        super().__init__(more, vocab, lists=False)
        self.source, self.calc = ledger, calc
        for t in vocab.encode("Answer:"):
            self.constraint()
            self.observe(t)

    def _put(self, tree):
        if tree[0] == "cell":
            return self.calc.entry["tree"] if tree[1] in self.results else tree
        return [tree[0]] + [self._put(t) if isinstance(t, list) else t for t in tree[1:]]

    def finish(self, meta=None):
        """Provenance runs through the calculation to the sources; the stand-in cells disappear."""
        if self.num is not None and self.num:
            self._ending = self._end_of(self.num)
            if self._ending and not isinstance(self._ending[2], str):
                self._end_number()
        started = self.raw.split("<<")[0].replace("Answer:", "", 1)        # what it wrote before the first correction
        astray = self.abstained or self.problems and len(re.findall(r"[^\W\d_]{2,}", started)) < 2
        if self.calc.value and (astray or self.visible.strip() == "Answer:"):
            self.state = self.num = self._closing = None         # the model wandered off: state the value itself
            self.pending, self.numbers, self.problems, self.abstained, self.last_end = [], [], [], 0, -1
            self.visible = "Answer: "
            self._add(self.calc.value, self.calc.entry)
        out = []
        for n in self.numbers:
            tree = n.get("tree")
            if tree and self.results:
                new = self._put(tree)
                if new != tree:
                    q = self.calc.entry["q"] if tree[0] == "cell" else evaluate(new, self.source)
                    n = {**n, "tree": new, "q": q, "kind": self.calc.entry["kind"] if tree[0] == "cell" else "calc",
                         "expr": self.calc.expr if tree[0] == "cell" else n["expr"]}
                also = n.get("also") or {}
                n["also"] = {k: [c for c in v if c not in self.results] for k, v in also.items() if k not in self.results}
            out.append(n)
        self.numbers, self.ledger, self.num = out, self.source, None
        return super().finish(meta)
