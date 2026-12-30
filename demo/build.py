"""Everything the demo shows, taken from saved runs and from the decoder itself.

    python -m demo.build

Writes demo/data.json. Nothing in it is typed by hand: the summaries and their receipts come from results/, and
every key of the number pad and every calculation was put to the decoder.
"""
import json
import re
from pathlib import Path

from bench import score
from bench.summaries import items
from numlock import Ledger, Session, Vocab, verify
from numlock.ingest import add_facts

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
MODEL = "Qwen3-4B-Instruct-2507-4bit"
PAD_REPORT = "0001104659-26-027174"
PAD_FACTS = ("revenue", "operating_cash_flow", "diluted_eps")
OPS = {"change": "pct_change({a}, {b})", "minus": "{a} - {b}", "share": "pct_of({a}, {b})", "plus": "{a} + {b}"}


def marks(text, facts, calls):
    """Where a baseline's numbers have no source."""
    ctx = "\n".join(re.sub(r"^\w+ = ", "", line) for line in facts.split("\n"))
    kinds, out, at = score.audit(text, ctx, [c["result"] for c in calls]), [], 0
    for s, k in kinds:
        m = re.search(r"(?<![\d.,])" + r",?".join(map(re.escape, s)) + r"(?![\d])", text[at:])
        if m:
            if k == "none":
                out.append([at + m.start(), at + m.end() + (text[at + m.end():][:1] == "%")])
            at += m.end()
    return out


def cells(led):
    return [{"id": c, "label": x.label, "shown": x.shown} for c, x in led.cells.items()]


def slim(receipt):
    """What the page needs of a receipt."""
    keep = ("start", "end", "text", "kind", "tree", "sign", "notes")
    return {"text": receipt["text"], "numbers": [{k: n[k] for k in keep if k in n} for n in receipt["numbers"]]}


def reports(facts, n=6):
    rows = {}
    for line in open(RESULTS / f"summaries-{MODEL}.jsonl"):
        r = json.loads(line)
        rows.setdefault(r["id"], {})[r["system"]] = r
    out = []
    for i, r in rows.items():
        if len(r) < 3 or r["ledger"]["truncated"] or r["ledger"]["not_found"]:
            continue
        led = Ledger()
        shown = add_facts(led, facts[i])
        assert verify(r["ledger"]["cert"], led.docs)["ok"]
        out.append({"id": i, "facts": cells(led), "numlock": {**slim(r["ledger"]["cert"]), "seconds": r["ledger"]["seconds"]},
                    "plain": {"text": r["plain"]["text"], "bad": marks(r["plain"]["text"], shown, []), "seconds": r["plain"]["seconds"]},
                    "tool": {"text": r["tool"]["text"], "bad": marks(r["tool"]["text"], shown, r["tool"]["calls"]), "seconds": r["tool"]["seconds"]}})
        if len(out) == n:
            return out


def write(vocab, led, text):
    """Feed fixed text through a session, as if the model had written exactly this."""
    s = Session(led, vocab, names=True)
    while text and not s.abstained and not s.problems:
        t = vocab.encode(text)[0]
        assert s.constraint().permits(t) or s.state is not None, (text, vocab.text[t])
        s.observe(t)
        text = text[len(vocab.text[t]):]
        while s.pending:
            ahead, hidden = vocab.text[s.pending[0]], s.state is not None
            s.observe(s.pending[0])
            text = text[len(ahead):] if hidden and text.startswith(ahead) else text
    return s.finish()


def pad(facts):
    """The numbers that can be typed, and the result or the refusal of every calculation on two facts."""
    from transformers import AutoTokenizer
    vocab = Vocab(AutoTokenizer.from_pretrained(f"mlx-community/{MODEL}"))
    led = Ledger()
    add_facts(led, [f for f in facts[PAD_REPORT] if f["name"][:-5] in PAD_FACTS])
    typed, calc = {}, {}
    for form in Session(led, vocab, names=True).grammar.values.items:
        if form[0] == "-":
            continue
        r = write(vocab, led, f"It was <<{form}>>.")
        assert verify(r.receipt, led.docs)["ok"], r.receipt
        n = r.receipt["numbers"][0]
        typed[form] = {"text": r.text[7:-1], "tree": n["tree"]}
    for a in led.cells:
        for b in led.cells:
            for op, shape in OPS.items():
                if a == b:
                    continue
                r = write(vocab, led, f"It was <<={shape.format(a=a, b=b)}>>")
                if r.receipt["numbers"]:
                    assert verify(r.receipt, led.docs)["ok"], r.receipt
                    calc[f"{op} {a} {b}"] = {"text": r.text[7:], "tree": r.receipt["numbers"][0]["tree"]}
                else:
                    calc[f"{op} {a} {b}"] = {"refused": r.receipt["rejected"][0]}
    return {"facts": cells(led), "typed": typed, "calc": calc}


def main():
    facts = dict(items())
    data = {"reports": reports(facts), "pad": pad(facts), "results": json.loads((RESULTS / "report.json").read_text())}
    (HERE / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(len(data["reports"]), "reports,", len(data["pad"]["typed"]), "numbers to type,", len(data["pad"]["calc"]), "calculations")


if __name__ == "__main__":
    main()
