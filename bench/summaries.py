"""Earnings summaries written from XBRL facts.

    python -m bench.summaries fetch            downloads two shards (108 MB) and extracts the facts
    python -m bench.summaries run --n 40

The facts are SEC company facts from huggingface.co/datasets/naturalinc/open-financial-data
(config sec-xbrl-company-facts.facts): the latest 10-K of each company, two years.
There is no gold text. What is measured is whether each number in the summary has a source.
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "data" / "raw" / "facts"
FACTS = {"tune": HERE / "summaries_facts.json", "test": HERE / "summaries_facts_test.json"}
URL = ("https://huggingface.co/datasets/naturalinc/open-financial-data/resolve/main/data/company-filings/"
       "sec-xbrl-company-facts.facts/train-{:05d}-of-00012.parquet")
SHARDS = (2, 7)
CONCEPTS = [(("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"), "revenue", "Revenue"),
            (("GrossProfit",), "gross_profit", "Gross profit"),
            (("OperatingIncomeLoss",), "operating_income", "Operating income"),
            (("NetIncomeLoss",), "net_income", "Net income"),
            (("EarningsPerShareDiluted",), "diluted_eps", "Diluted earnings per share"),
            (("NetCashProvidedByUsedInOperatingActivities",), "operating_cash_flow", "Cash flow from operating activities"),
            (("CashAndCashEquivalentsAtCarryingValue",), "cash", "Cash and cash equivalents"),
            (("Assets",), "total_assets", "Total assets"), (("StockholdersEquity",), "total_equity", "Stockholders' equity")]
TASK = ("Write an earnings summary for investors in five or six sentences of plain prose. Cover revenue and how much it changed, "
        "operating margin in both years, net profit and its change, cash flow, and the balance sheet. "
        "Include at least four calculated figures such as growth rates and margins.")


def fetch(want: int, part: str) -> None:
    import pyarrow.parquet as pq
    RAW.mkdir(parents=True, exist_ok=True)
    tags = [t for c in CONCEPTS for t in c[0]]
    out, used = [], {i for i, _ in items("tune")} if part == "test" else set()
    for n in SHARDS:
        dest = RAW / f"{n}.parquet"
        if not dest.exists():
            part = dest.with_suffix(".part")
            urllib.request.urlretrieve(URL.format(n), part)
            part.rename(dest)
        t = pq.read_table(dest, columns=["cik", "entity_name", "taxonomy", "tag", "unit", "start", "end", "val", "accn", "fy", "fp", "form"],
                          filters=[("tag", "in", tags), ("form", "==", "10-K"), ("fp", "==", "FY"), ("taxonomy", "==", "us-gaap"), ("fy", ">=", 2015)])
        by = {}
        for r in t.to_pylist():
            r["start"], r["end"] = r["start"] and str(r["start"]), str(r["end"])
            by.setdefault(r["cik"], []).append(r)
        good = [f for f in (company(rows) for rows in by.values()) if f and f["id"] not in used]
        out += good[:: max(1, len(good) // (want // len(SHARDS)))][: want // len(SHARDS)]      # spread over the shard
        print("shard", n, len(by), "companies,", len(good), "usable")
    FACTS[part].write_text(json.dumps(out, indent=0) + "\n")
    print("wrote", len(out), "companies to", FACTS[part].name)


def company(rows: list):
    """The two latest years of the latest 10-K, or None when too much is missing."""
    from datetime import date
    days = lambda r: (date.fromisoformat(r["end"]) - date.fromisoformat(r["start"])).days if r["start"] else None
    rows = [r for r in rows if r["start"] is None or 350 <= days(r) <= 380]
    accn = max(rows, key=lambda r: (r["fy"], r["end"]))["accn"] if rows else None
    rows = [r for r in rows if r["accn"] == accn]
    ends = sorted({r["end"] for r in rows if r["start"]}, reverse=True)[:2]
    if len(ends) < 2 or not 350 <= (date.fromisoformat(ends[0]) - date.fromisoformat(ends[1])).days <= 380:
        return None
    facts = []
    for tags, slug, label in CONCEPTS:
        hits = next((h for h in ([{r["end"]: r for r in rows if r["tag"] == t and r["end"] in ends}] for t in tags) if len(h[0]) == 2), None)
        if hits:
            for e in ends:
                r = hits[0][e]
                v = r["val"]
                facts.append({"name": f"{slug}_{e[:4]}", "label": label, "period": f"FY{e[:4]}",
                              "value": int(v) if v == int(v) else v, "unit": r["unit"]})
    have = {f["name"][:-5] for f in facts}
    big = [f["value"] for f in facts if f["name"].startswith("revenue")]
    if not {"revenue", "operating_income", "net_income", "total_assets", "operating_cash_flow"} <= have or len(have) < 7 or min(big) < 5e7:
        return None
    return {"id": accn, "facts": facts}


def items(part: str = "") -> list:
    """The companies of one part, or of both."""
    return [(x["id"], x["facts"]) for p, f in FACTS.items() if part in ("", p) and f.exists() for x in json.loads(f.read_text())]


def run(a) -> None:
    from numlock import Ledger
    from numlock.engines.mlx import Engine
    from numlock.ingest import add_facts
    from numlock.prompt import NAMED, SYSTEM
    from numlock.verify import verify
    from . import score
    from .run import RESULTS
    from .systems import run_ledger, run_plain, run_plain_lookup, run_tool
    eng = Engine(a.model)
    out = Path(a.out) if a.out else RESULTS / f"summaries-{a.model.split('/')[-1]}.jsonl"
    out.parent.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in out.open()] if out.exists() else []
    done = {(r["id"], r["system"]) for r in rows}
    systems = a.systems.split(",")
    with out.open("a") as f:
        for i, (path, facts) in enumerate(items(a.split)[a.skip: a.skip + a.n]):
            for k in range(len(systems)):
                s = systems[(i + k) % len(systems)]
                if (path, s) in done:
                    continue
                led = Ledger()
                ctx = add_facts(led, facts, "The company's")
                plain = re.sub(r"(?m)^\w+ = (.*) \((.*)\)$", r"\2: \1", ctx.split("\n", 1)[1])
                if s == "ledger":
                    o = run_ledger(eng, led, ctx, TASK, 700, SYSTEM + NAMED, names=True)
                    v = verify(o.cert, led.docs)
                    r = {"numbers": len(o.cert["numbers"]), "none": sum("without provenance" in e["problem"] for e in v["errors"]),
                         "verified": v["ok"], "errors": v["errors"], "calc": sum(n["kind"] == "calc" for n in o.cert["numbers"]),
                         "not_found": o.cert["not_found"], "rejected": o.cert["rejected"], "cert": o.cert}
                else:
                    o = {"plain": run_plain, "plain+": run_plain_lookup, "tool": run_tool}[s](eng, plain, TASK, 700)
                    kinds = [x for _, x in score.audit(o.text, plain, [c["result"] for c in o.calls])]
                    r = {"numbers": len(kinds), **{x: kinds.count(x) for x in ("source", "tool", "derivable", "none")}}
                r = {"id": path, "system": s, "text": o.text, "raw": o.raw, "calls": o.calls, "seconds": round(o.seconds, 3),
                     "tokens": o.tokens, "passes": o.passes, "rounds": o.rounds, "truncated": o.truncated, **r}
                rows.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
    print(f"{'':8}{'n':>4}{'numbers':>9}{'no prov.':>9}{'mean s':>8}{'tokens':>8}{'passes':>8}{'rounds':>8}")
    for s in systems:
        r = [x for x in rows if x["system"] == s]
        m = lambda k: sum(x[k] for x in r) / len(r)
        print(f"{s:8}{len(r):>4}{sum(x['numbers'] for x in r):>9}{sum(x['none'] for x in r):>9}{m('seconds'):>8.2f}{m('tokens'):>8.0f}{m('passes'):>8.0f}{m('rounds'):>8.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fetch", "run"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--split", default="test", choices=["tune", "test"])
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--systems", default="plain,plain+,tool,ledger")
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--out")
    a = ap.parse_args()
    fetch(a.n, a.split) if a.what == "fetch" else run(a)
