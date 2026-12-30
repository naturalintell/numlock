"""Every published figure, computed from the saved runs.

    python -m bench.report results/questions-<model>.jsonl results/summaries-<model>.jsonl

Writes results/report.md and results/report.json. Intervals are 95%, from 2,000 paired resamples of the questions.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

NAMES = {"plain": "Model alone", "plain+": "Model alone, prompt lookup", "tool": "Calculator tool", "ledger": "Numlock"}
QA = {"plain": "Model alone", "plain+": "Model alone, second look", "tool": "Calculator tool",
      "tool+": "Calculator tool, second look, short reply", "ledger": "Numlock"}
SETS = {"finqa": "FinQA", "convfinqa": "ConvFinQA", "tatqa": "TAT-QA"}


def groups(path, key, size):
    by = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        by[key(r)][r["system"]] = r
    return [g for g in by.values() if len(g) == size]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def paired(gs, f, other="tool"):
    """Ledger minus the other system, with an interval."""
    d, rng = [f(g["ledger"]) - f(g[other]) for g in gs], random.Random(0)
    boot = sorted(mean(rng.choices(d, k=len(d))) for _ in range(2000))
    return {"diff": mean(d), "low": boot[50], "high": boot[1949]}


def tally(gs, s):
    r = [g[s] for g in gs]
    t = sorted(x["seconds"] for x in r)
    out = {"n": len(r), "numbers": sum(x["numbers"] for x in r), "unsourced": sum(x["none"] for x in r),
           "answers_with_unsourced": sum(x["none"] > 0 for x in r), "mean_s": mean(t), "median_s": t[len(t) // 2],
           "p95_s": t[int(len(t) * .95)], "passes": mean(x["passes"] for x in r), "rounds": mean(x["rounds"] for x in r)}
    if "ok" in r[0]:
        out["accuracy"] = mean(x["ok"] for x in r)
    if s == "ledger":
        out["receipts_verified"] = sum(x["verified"] for x in r)
        out["not_found"] = sum(x["not_found"] > 0 for x in r)
    return out


def main(qa, sums):
    q = groups(qa, lambda r: (r["dataset"], r["id"], r["question"]), len(QA))
    m = groups(sums, lambda r: r["id"], len(NAMES))
    ok, sec = (lambda r: r["ok"]), (lambda r: r["seconds"])
    called = [g for g in q if g["tool+"]["rounds"] > 1]
    rep = {"model": Path(qa).stem.split("-", 1)[1],
           "qa": {s: tally(q, s) for s in QA},
           "by_dataset": {d: {s: tally([g for g in q if g["plain"]["dataset"] == d], s) for s in QA} for d in SETS},
           "ledger_minus": {s: {"accuracy": paired(q, ok, s), "seconds": paired(q, sec, s),
                                "only_ledger_right": sum(g["ledger"]["ok"] and not g[s]["ok"] for g in q),
                                "only_other_right": sum(g[s]["ok"] and not g["ledger"]["ok"] for g in q)}
                            for s in QA if s != "ledger"},
           "tool+_called": {s: tally(called, s) for s in ("tool+", "ledger")} if called else {},
           "summaries": {s: tally(m, s) for s in NAMES},
           "summary_seconds_minus": {s: paired(m, sec, s) for s in ("plain", "plain+", "tool")}}
    out = Path(qa).parent
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    row = lambda k, v, acc: (f"| {k} | " + (f"{v['accuracy']:.1%} | " if acc else "") +
                             f"{v['unsourced']} of {v['numbers']:,} | {v['answers_with_unsourced']} of {v['n']} | {v['mean_s']:.2f} s | {v['median_s']:.2f} s |")
    head = lambda acc: ("| | " + ("Accuracy | " if acc else "") + "Unsourced numbers | Answers with one | Mean time | Median time |\n|---|" + "---|" * (5 if acc else 4))
    span = lambda c, k, n: f"{c['diff'] * k:+.{n}f} ({c['low'] * k:+.{n}f} to {c['high'] * k:+.{n}f})"
    L = [f"# Results\n\nModel: {rep['model']}. Written by `python -m bench.report`.\n", f"## {len(q)} test questions\n", head(True)]
    L += [row(QA[s], rep["qa"][s], True) for s in QA]
    L += ["\nNumlock minus each of the others, with 95% intervals. The last column counts the questions only one of the two got right.\n",
          "| Compared with | Accuracy, points | Mean time, seconds | Only ledger / only the other |", "|---|---|---|---|"]
    L += [f"| {QA[s]} | {span(c['accuracy'], 100, 1)} | {span(c['seconds'], 1, 2)} | {c['only_ledger_right']} / {c['only_other_right']} |"
          for s, c in rep["ledger_minus"].items()] + [""]
    for d, name in SETS.items():
        L += [f"### {name}\n", head(True)] + [row(QA[s], rep["by_dataset"][d][s], True) for s in QA] + [""]
    L += [f"## {len(m)} earnings summaries\n", head(False)] + [row(NAMES[s], rep["summaries"][s], False) for s in NAMES]
    c = rep["summary_seconds_minus"]
    L += [f"\nNumlock minus the others, mean seconds: {span(c['plain'], 1, 2)} against the model alone, {span(c['plain+'], 1, 2)} against it with prompt lookup, {span(c['tool'], 1, 2)} against the tool.\n",
          f"Receipts that pass the separate checker: {rep['qa']['ledger']['receipts_verified'] + rep['summaries']['ledger']['receipts_verified']} "
          f"of {len(q) + len(m)}. Answers that say \"[not in sources]\" somewhere: {rep['qa']['ledger']['not_found']} of {len(q)} questions, "
          f"{rep['summaries']['ledger']['not_found']} of {len(m)} summaries.\n"]
    (out / "report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
