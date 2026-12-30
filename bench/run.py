"""Run the systems on the QA benchmarks.

    ledger        the calculator format with the calculation done while decoding (Engine.ask)
    plain, tool   the model alone and with a calculator, reasoning in one sentence first
    plain+, tool+ the same two with what helps the ledger: the second look at the sources and, for the tool, the
                  short reply (the model alone does much worse with a short reply, so it keeps its reasoning)
    tags          the ledger with visible <<=...>> tags, for free text (Engine.generate)

    python -m bench.run --split tune --n 40
    python -m bench.run --split test --n 300 --model mlx-community/Qwen3-4B-Instruct-2507-4bit
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from numlock.ask import AGAIN, SHORT
from numlock.engines.mlx import Engine
from numlock.focus import second_look
from numlock.prompt import ANSWER
from numlock.verify import verify
from . import score
from .data import load
from .systems import ledger_context, plain_context, run_ask, run_ledger, run_plain, run_tool

SYSTEMS = ("plain", "plain+", "tool", "tool+", "tags", "ledger")
RESULTS = Path(__file__).resolve().parent.parent / "results"


def one(eng, it, system):
    task = "Question: {}\n\n" + ANSWER
    t0 = time.perf_counter()
    look = second_look(it.table, it.text, it.question, it.history)
    prepare = time.perf_counter() - t0 if system in ("ledger", "plain+", "tool+") else 0.0      # part of the answer's time
    if system in ("ledger", "tags"):
        t0 = time.perf_counter()
        led, ctx, q = ledger_context(it)
        prepare += time.perf_counter() - t0
        o = run_ask(eng, led, ctx, q, look) if system == "ledger" else run_ledger(eng, led, ctx, task.format(q), lists=False)
        v = verify(o.cert, led.docs)
        tally = {"numbers": len(o.cert["numbers"]), "none": sum("without provenance" in e["problem"] for e in v["errors"]),
                 "verified": v["ok"], "errors": v["errors"], "notes": v["notes"], "rejected": o.cert["rejected"],
                 "not_found": o.cert["not_found"]}
    else:
        ctx = plain_context(it)
        t = f"Question: {it.question}\n\n{SHORT if system == 'tool+' else ANSWER}"
        if system.endswith("+"):
            t = f"{t}\n\n{AGAIN}\n\n{look}\n\nTask\n\n{t}"
        o = (run_plain if system.startswith("plain") else run_tool)(eng, ctx, t)
        kinds = [k for _, k in score.audit(o.text, ctx + "\n" + it.question, [c["result"] for c in o.calls])]
        tally = {"numbers": len(kinds), **{k: kinds.count(k) for k in ("source", "tool", "derivable", "none")}}
    return {"id": it.id, "dataset": it.dataset, "kind": it.kind, "system": system, "ok": score.correct(it, o.text),
            "gold": it.gold, "gold_text": it.gold_text, "scale": it.scale, "question": it.question, "text": o.text,
            "raw": o.raw, "calls": o.calls, "seconds": round(prepare + o.seconds, 4), "first": round(o.first, 4),
            "tokens": o.tokens, "passes": o.passes, "rounds": o.rounds, "truncated": o.truncated, **tally}


def rest(low: int) -> None:
    """Under a heavy load a laptop can drain while plugged in, and it slows down when nearly empty."""
    while low:
        m = re.search(r"(\d+)%", subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout)
        if not m or int(m[1]) >= low:
            return
        time.sleep(60)


def summary(rows):
    out = {}
    for d in ("finqa", "convfinqa", "tatqa", "all"):
        for s in SYSTEMS:
            r = [x for x in rows if x["system"] == s and (d == "all" or x["dataset"] == d)]
            if r:
                lat = sorted(x["seconds"] for x in r)
                out[f"{d}/{s}"] = {
                    "n": len(r), "accuracy": round(sum(x["ok"] for x in r) / len(r), 4),
                    "numbers": sum(x["numbers"] for x in r), "no_provenance": sum(x["none"] for x in r),
                    "median_s": round(lat[len(lat) // 2], 3), "mean_s": round(sum(lat) / len(lat), 3),
                    "decode_s": round(sum(x["seconds"] - x["first"] for x in r) / len(r), 3),
                    "tokens": round(sum(x["tokens"] for x in r) / len(r), 1),
                    "passes": round(sum(x["passes"] for x in r) / len(r), 1),
                    "rounds": round(sum(x["rounds"] for x in r) / len(r), 2)}
    return out


def table(s):
    print(f"{'':20}{'n':>5}{'accuracy':>10}{'numbers':>9}{'no prov.':>9}{'median s':>10}{'mean s':>8}{'tokens':>8}{'passes':>8}{'rounds':>8}")
    for k, v in s.items():
        print(f"{k:20}{v['n']:>5}{v['accuracy']:>10.1%}{v['numbers']:>9}{v['no_provenance']:>9}{v['median_s']:>10.2f}"
              f"{v['mean_s']:>8.2f}{v['tokens']:>8.0f}{v['passes']:>8.0f}{v['rounds']:>8.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--split", default="tune")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--datasets", default="finqa,convfinqa,tatqa")
    ap.add_argument("--systems", default="plain,plain+,tool,tool+,ledger")
    ap.add_argument("--battery", type=int, default=0, help="pause while a laptop's battery is below this percentage")
    ap.add_argument("--out")
    a = ap.parse_args()
    eng = Engine(a.model)
    out = Path(a.out) if a.out else RESULTS / f"{a.split}-{a.model.split('/')[-1]}.jsonl"
    out.parent.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in out.open()] if out.exists() else []
    done = {(r["dataset"], r["id"], r["question"], r["system"]) for r in rows}
    systems = a.systems.split(",")
    parts = [load(d, a.split)[a.skip:a.skip + a.n] for d in a.datasets.split(",")]
    items = [p[i] for i in range(a.n) for p in parts if i < len(p)]
    one(eng, items[0], "plain")                    # warm up
    with out.open("a") as f:
        for i, it in enumerate(items):
            rest(a.battery)
            for k in range(len(systems)):          # rotate the order, so none always runs first
                s = systems[(i + k) % len(systems)]
                if (it.dataset, it.id, it.question, s) in done:
                    continue
                r = one(eng, it, s)
                rows.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
    table(summary(rows))


if __name__ == "__main__":
    main()
