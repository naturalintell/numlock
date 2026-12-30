"""The provenance receipt: one JSON object per answer, enough to replay every number."""
from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional

from .expr import cells_in
from .values import Ledger, Quantity, unit_text

VERSION = "numlock-receipt/1"


def digest(docs: List[Dict]) -> str:
    return hashlib.sha256(json.dumps(docs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def frac(v) -> str:
    return f"{v.numerator}/{v.denominator}"


def cell_json(ledger: Ledger, cid: str) -> Dict:
    c = ledger.cells[cid]
    q: Quantity = c.q
    return {"printed": c.raw, "value": frac(q.value), "low": frac(q.lo), "high": frac(q.hi),
            "unit": "percent" if q.percent else unit_text(q.unit), "scale": 1 if c.shown else q.scale,
            "scale_stated": q.scale_known, "period": q.period, "label": c.label, "where": c.where}


def build_receipt(text: str, numbers: List[Dict], ledger: Ledger, abstained: int,
                      problems: List[str], meta: Optional[Dict] = None) -> Dict:
    out, used = [], []
    for n in numbers:
        e = {"start": n["start"], "end": n["start"] + len(n["text"]), "text": n["text"], "kind": n["kind"]}
        if n["kind"] == "label":
            e["label"] = n["label"]
            e["where"] = n["where"]
            if n.get("after"):
                e["after"] = n["after"]
        elif n["kind"] == "count":
            e["of"] = n["of"]
        elif n["kind"] in ("copy", "calc"):
            q: Quantity = n["q"]
            e.update(expr=n["expr"], tree=n["tree"], value=frac(q.value), low=frac(q.lo), high=frac(q.hi),
                     unit="percent" if q.percent else unit_text(q.unit), format=n["format"])
            if n["magnitude"]:
                e["sign"] = "negative, carried by the wording"
            if n["notes"]:
                e["notes"] = n["notes"]
            if n.get("also"):
                e["also_printed_at"] = n["also"]
            used += [c for c in cells_in(n["tree"]) if c not in used]
        out.append(e)
    return {"version": VERSION, "text": text, "numbers": out,
            "cells": {c: cell_json(ledger, c) for c in used},
            "words": {w: ledger.words[w] for w in sorted(ledger.words)},
            "not_found": abstained, "rejected": problems,
            "sources": digest(ledger.docs), **({"meta": meta} if meta else {})}
