"""Recompute correctness from saved answers: python -m bench.rescore results/file.jsonl ..."""
import json
import sys
from .data import Item
from .run import summary, table
from .score import correct

rows = []
for p in sys.argv[1:]:
    rows += [json.loads(l) for l in open(p)]
for r in rows:
    r["ok"] = correct(Item(r["id"], r["dataset"], [], "", r["question"], r["gold"], r["gold_text"], r["kind"], r["scale"]), r["text"])
table(summary(rows))
