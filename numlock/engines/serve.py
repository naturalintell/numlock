"""What the server plugins share: sources as JSON, one session per request, edits to a torch row.

A request carries its sources next to its sampling parameters:

    {"tables": [{"table": [["", "2025"], ["Revenue", "$4,213"]], "caption": "(in millions)"}],
     "texts": ["Revenue rose ..."], "mode": "block"}

The server returns the raw text, hidden calculations included. `finish` turns its
token ids into the visible text and the receipt, on the client or in a proxy.
Forced tokens cost one step each here, because a logits processor cannot skip ahead.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

from ..ingest import add_facts, add_table, add_text
from ..session import Constraint, ESCAPE_MASS, Result, Session
from ..values import Ledger
from ..vocab import Vocab

KEYS = {"tables", "texts", "facts", "mode", "names", "lists"}


class NotConstrained(RuntimeError):
    """The token ids cannot have come from a constrained decoder."""


def check(request: Dict) -> None:
    """Raise ValueError when the request cannot be used."""
    if not isinstance(request, dict):
        raise ValueError("ledger must be an object with tables, texts or facts")
    if set(request) - KEYS:
        raise ValueError(f"unknown ledger keys: {sorted(set(request) - KEYS)}")
    if not any(request.get(k) for k in ("tables", "texts", "facts")):
        raise ValueError("ledger has no sources")
    if request.get("mode", "block") not in ("block", "flag"):
        raise ValueError("ledger mode is 'block' or 'flag'")
    for t in request.get("tables", ()):
        if not isinstance(t, dict) or not isinstance(t.get("table"), list) or not all(isinstance(r, list) for r in t["table"]):
            raise ValueError("each table is {'table': [[cell, ...], ...], 'caption': '...'}")
    if not all(isinstance(t, str) for t in request.get("texts", ())):
        raise ValueError("texts is a list of strings")


def ledger_from(request: Dict) -> tuple:
    """The ledger, and the context to show the model."""
    check(request)
    led, parts = Ledger(), []
    for t in request.get("tables", ()):
        caption = t.get("caption", "")
        md = add_table(led, t["table"], caption, currency=t.get("currency"))
        parts.append(f"{caption}\n{md}" if caption else md)
    if request.get("facts"):
        parts.append(add_facts(led, request["facts"]))
    for i, t in enumerate(request.get("texts", ())):
        parts.append(add_text(led, t, f"t{i or ''}"))
    return led, "\n\n".join(parts)


def session_for(request: Dict, vocab: Vocab) -> Session:
    led, _ = ledger_from(request)
    return Session(led, vocab, mode=request.get("mode", "block"), names=bool(request.get("names")),
                   lists=request.get("lists", True))


def finish(request: Dict, output_ids: Sequence[int], vocab: Vocab, meta: Optional[Dict] = None) -> Result:
    """Visible text and receipt for the token ids a server returned."""
    s = session_for(request, vocab)
    for t in output_ids:
        if t in vocab.eos:
            break
        if not s.constraint().permits(int(t)):
            raise NotConstrained("the server did not apply Numlock to this answer, so it has no receipt. "
                                 "Check that the plugin is enabled (SGLang: --enable-custom-logit-processor, and "
                                 "--mlx-enable-sampling on Apple silicon)")
        s.observe(int(t))
    return s.finish(meta)


def sglang_request(prompt: str, request: Dict, **sampling) -> Dict:
    """The body for SGLang's /generate. Needs no SGLang on this machine."""
    check(request)
    name = b"\x8c\x16numlock.engines.sglang\x94\x8c\x14LedgerLogitProcessor\x94\x93\x94."
    ref = b"\x80\x04\x95" + len(name).to_bytes(8, "little") + name        # a pickled reference to the class, by name
    return {"text": prompt, "custom_logit_processor": json.dumps({"callable": ref.hex()}),
            "sampling_params": {"temperature": 0, **sampling, "custom_params": {"ledger": json.dumps(request)}}}


class Stream:
    """One request inside a server. Feed it the output so far, and it edits the next row of logits."""

    def __init__(self, request: Dict, vocab: Vocab):
        self.request, self.vocab = request, vocab
        self.reset()

    def reset(self) -> None:
        self.session, self.seen = session_for(self.request, self.vocab), []
        self.next: Constraint = self.session.constraint()

    def catch_up(self, output_ids: Sequence[int]) -> None:
        output_ids = list(output_ids)
        if output_ids[: len(self.seen)] != self.seen:       # the server took tokens back
            self.reset()
        for t in output_ids[len(self.seen):]:
            if t not in self.vocab.eos:
                self.session.observe(int(t))
                self.next = self.session.constraint()
            self.seen.append(t)

    def edit(self, output_ids: Sequence[int], row) -> None:
        self.catch_up(output_ids)
        apply_(self.next, row)


_ON_DEVICE: Dict = {}


def _ids(a, device):
    import torch
    key = (id(a), str(device))
    hit = _ON_DEVICE.get(key)
    if hit is None:
        if len(_ON_DEVICE) > 20000:
            _ON_DEVICE.clear()
        hit = _ON_DEVICE[key] = (torch.as_tensor(a, dtype=torch.long, device=device), a)     # `a` keeps its id
    return hit[0]


def apply_(c: Constraint, row) -> None:
    """Constraint.apply for one torch row, in place."""
    import torch
    inf = float("-inf")
    if c.force is not None:
        row.fill_(inf)
        row[c.force] = 0.0
        return
    old = row.clone()
    moved = torch.logsumexp(old[_ids(c.move_from, row.device)], 0) if c.move_from is not None and len(c.move_from) else None
    if c.allow is not None:
        ids = _ids(c.allow, row.device)
        row.fill_(inf)
        if c.rest >= 0:
            other = old.clone()
            other[ids] = inf
            row[ids] = old[ids]
            if moved is not None:
                other[_ids(c.move_from, row.device)] = inf
                row[c.move_to] = moved
            row[c.rest] = torch.logaddexp(row[c.rest], torch.logsumexp(other, 0))
        elif c.escape >= 0 and torch.logsumexp(old[ids], 0) - torch.logsumexp(old, 0) < torch.log(torch.tensor(ESCAPE_MASS)):
            row[c.escape] = 0.0
        else:
            row[ids] = old[ids]
        return
    for ids in c.ban:
        if len(ids):
            row[_ids(ids, row.device)] = inf
    if c.keep is not None and len(c.keep):
        row[_ids(c.keep, row.device)] = old[_ids(c.keep, row.device)]
    if moved is not None:
        row[c.move_to] = torch.logaddexp(row[c.move_to], moved)
