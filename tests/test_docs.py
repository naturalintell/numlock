"""The pages people read: links land, figures come from the results, and the code in them is code."""
import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / p for p in ("README.md", "CONTRIBUTING.md", "docs/engines.md", "docs/benchmark.md", "docs/receipt.md",
                            "results/README.md", "demo/README.md")]
REPORT = json.loads((ROOT / "results" / "report.json").read_text())


def anchors(text):
    heads = re.findall(r"^#+ (.+)$", text, re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_land(page):
    text = page.read_text()
    for link in re.findall(r"\]\(([^)\s]+)\)|(?:href|src|srcset)=\"([^\"]+)\"", text):
        link = link[0] or link[1]
        if link.startswith("http"):
            continue
        path, _, anchor = link.partition("#")
        target = page if not path else (page.parent / path).resolve()
        assert target.exists(), link
        if anchor:
            assert anchor in anchors(target.read_text()), link


@pytest.mark.parametrize("name", ["README.md", "docs/benchmark.md"])
def test_figures_come_from_the_results(name):
    text = (ROOT / name).read_text().replace("&nbsp;", " ")
    systems = [s for s in REPORT["qa"] if name != "README.md" or s != "plain+"]
    for s in systems:
        r = REPORT["qa"][s]
        for figure in (f"{r['accuracy']:.1%}", f"{r['unsourced']} of {r['numbers']:,}", f"{r['mean_s']:.2f} s"):
            assert figure in text, (s, figure)
    for s, r in REPORT["summaries"].items():
        if name != "README.md" or s != "plain+":
            for figure in (f"{r['unsourced']} of {r['numbers']:,}", f"{r['mean_s']:.2f} s"):
                assert figure in text, (s, figure)
    alone = REPORT["summaries"]["plain"]
    assert f"{alone['answers_with_unsourced']} of {alone['n']}" in text


def test_the_badge_adds_up():
    ours = REPORT["qa"]["ledger"], REPORT["summaries"]["ledger"]
    assert sum(r["unsourced"] for r in ours) == 0
    assert f"0 of {sum(r['numbers'] for r in ours):,}" in (ROOT / "README.md").read_text()


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_python_blocks(page):
    import importlib
    for block in re.findall(r"```python\n(.*?)```", page.read_text(), re.S):
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("numlock") and "mlx" not in node.module:
                module = importlib.import_module(node.module)
                assert all(hasattr(module, a.name) for a in node.names), node.module
