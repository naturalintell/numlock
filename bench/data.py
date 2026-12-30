"""Load the three QA benchmarks. Tune on `tune`, report on `test`; the two never share a document set.

    python -m bench.data        downloads the files into data/raw
"""
from __future__ import annotations

import io
import json
import random
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
FINQA = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/"
URLS = {
    "finqa_tune.json": FINQA + "dev.json", "finqa_test.json": FINQA + "test.json",
    "convfinqa.zip": "https://raw.githubusercontent.com/czyssrs/ConvFinQA/main/data.zip",
    "tatqa_tune.json": "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_dev.json",
    "tatqa_test.json": "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_test_gold.json",
}


@dataclass
class Item:
    id: str
    dataset: str
    table: List[List[str]]
    text: str
    question: str
    gold: object                 # a number, or a list of strings
    gold_text: str = ""
    kind: str = "number"         # number | text
    scale: str = ""
    history: List[str] = field(default_factory=list)


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        if not (RAW / name).exists():
            with urllib.request.urlopen(url) as r:
                (RAW / name).write_bytes(r.read())
    with zipfile.ZipFile(RAW / "convfinqa.zip") as z:
        for src, dst in (("data/train_turn.json", "convfinqa_tune.json"), ("data/dev_turn.json", "convfinqa_test.json")):
            if not (RAW / dst).exists():
                (RAW / dst).write_bytes(z.read(src))


def clean(t: str) -> str:
    """FinQA prints some characters as their hex codes: "company 2019s", "201c", "201d"."""
    t = re.sub(r"(?<=[a-z]) ?2019s\b", "'s", t)
    t = re.sub(r"\b201[cd](?=[a-z(])", '"', t)
    t = re.sub(r"\b201[cd]\b", '"', t)
    return re.sub(r"\b2014(?=[a-z])", "- ", t)


def _fin(e: Dict, name: str) -> Item:
    a = e.get("annotation")
    text = clean(" ".join(e["pre_text"] + e["post_text"]))
    if a:       # one turn of a conversation
        turn = a["turn_ind"]
        qs = a["dialogue_break"]
        gold = a["exe_ans"]
        hist = [f"Q: {clean(q)} A: {_plain(g)}" for q, g in zip(qs[:turn], a["exe_ans_list"][:turn])]
        q, gt = a["cur_dial"][-1], str(gold)
    else:
        q, gold, gt, hist = e["qa"]["question"], e["qa"]["exe_ans"], e["qa"]["answer"], []
    table = [[clean(c) for c in r] for r in e["table"]]
    if isinstance(gold, str):
        return Item(e["id"], name, table, text, clean(q), [gold], gt, "text", history=hist)
    return Item(e["id"], name, table, text, clean(q), float(gold), gt, history=hist)


def _plain(g) -> str:
    return g if isinstance(g, str) else f"{g:.5f}".rstrip("0").rstrip(".")


def load(dataset: str, split: str, n: Optional[int] = None, seed: int = 0) -> List[Item]:
    raw = json.loads((RAW / f"{dataset}_{split}.json").read_text())
    items: List[Item] = []
    if dataset == "tatqa":
        for x in raw:
            text = "\n".join(p["text"] for p in sorted(x["paragraphs"], key=lambda p: p["order"]))
            for q in x["questions"]:
                num = q["answer_type"] in ("arithmetic", "count")
                gold = float(q["answer"]) if num else [str(a) for a in q["answer"]]
                items.append(Item(q["uid"], dataset, x["table"]["table"], text, q["question"], gold, str(q["answer"]),
                                  "number" if num else "text", q["scale"]))
    else:
        items = [_fin(e, dataset) for e in raw]
    random.Random(seed).shuffle(items)
    return items[:n] if n else items


if __name__ == "__main__":
    download()
    for d in ("finqa", "convfinqa", "tatqa"):
        for s in ("tune", "test"):
            it = load(d, s)
            print(d, s, len(it), it[0].question, it[0].gold, it[0].history)
