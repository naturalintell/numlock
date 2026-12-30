"""The three systems compared, on the same model, weights and machine.

plain    the model answers from the context, reasoning first
tool     the same, with a calculator in the model's own tool-calling format
ledger   Numlock

The tool loop is given its best case: the KV cache is kept between rounds, the
calculator runs in-process in microseconds, and generation uses mlx-lm's own
pipelined loop. A served tool loop also pays for network and queueing.
"""
from __future__ import annotations

import ast
import json
import operator
import re
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import trim_prompt_cache

from numlock import Ledger, add_table, add_text
from numlock.engines.mlx import repeating
from numlock.ingest import add_facts, stated_scale
from numlock.prompt import ANSWER, CALCULATOR, PLAIN, SYSTEM, TOOL, messages
from .data import Item

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod}
FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sum": lambda *a: sum(a)}


def calculate(expr: str) -> str:
    def go(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, b = go(n.left), go(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 100:
                raise ValueError("exponent too large")
            return OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](go(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCS:
            return FUNCS[n.func.id](*[go(a) for a in n.args])
        raise ValueError("unsupported expression")
    try:
        e = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr.replace("$", "")).replace("^", "**").replace("%", "/100")
        return f"{go(ast.parse(e.strip(), mode='eval').body):.10g}"
    except Exception as err:
        return f"error: {err}"


@dataclass
class Output:
    text: str
    seconds: float
    first: float                         # until the prompt is processed
    tokens: int
    rounds: int = 1                      # requests to the model
    raw: str = ""
    calls: List[Dict] = field(default_factory=list)
    cert: Optional[Dict] = None
    passes: int = 0
    truncated: bool = False


def plain_context(it: Item) -> str:
    rows = ["| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in it.table]
    if rows:
        rows.insert(1, "|" + "---|" * len(it.table[0]))
    parts = ["\n".join(rows), it.text]
    if it.history:
        parts.append("Earlier in this conversation\n" + "\n".join(it.history))
    return "\n\n".join(p for p in parts if p)


def ledger_context(it: Item):
    """The model reads the same context as in the other systems; the ledger is built beside it."""
    led = Ledger()
    if it.table:
        add_table(led, it.table, scale=stated_scale(it.text))
    if it.text:
        add_text(led, it.text)
    if it.history:
        add_text(led, "\n".join(it.history), "a")
    add_text(led, it.question, "q")
    return led, plain_context(it), it.question


def _stream(eng, ids: List[int], cache, max_tokens: int):
    out, first = [], None
    t0 = time.perf_counter()
    for tok, _ in generate_step(mx.array(ids), eng.model, max_tokens=max_tokens, prompt_cache=cache):
        if first is None:
            first = time.perf_counter() - t0
        if int(tok) in eng.eos:
            break
        out.append(int(tok))
        if repeating(out):              # the ledger engine stops here too
            break
    return out, first or 0.0


def run_plain(eng, ctx: str, task: str, max_tokens: int = 400) -> Output:
    t0 = time.perf_counter()
    ids, cache, _ = eng.start(messages(ctx, task, PLAIN))
    out, first = _stream(eng, ids, cache, max_tokens)
    dt = time.perf_counter() - t0
    text = eng.tok.decode(out)
    return Output(text, dt, first, len(out), raw=text, passes=len(out), truncated=len(out) >= max_tokens)


def run_plain_lookup(eng, ctx: str, task: str, max_tokens: int = 400, width: int = 10) -> Output:
    """The model alone, sped up by prompt lookup: what followed the last words before is guessed to follow again."""
    t0 = time.perf_counter()
    ids, cache, k0 = eng.start(messages(ctx, task, PLAIN))
    past = eng.prompt_ids(messages(ctx, task, PLAIN))
    out, passes, end = [], 0, False
    tok = int(mx.argmax(eng.prefill(ids, cache)))
    first = time.perf_counter() - t0
    while not end and tok not in eng.eos and len(out) < max_tokens:
        out.append(tok)
        past.append(tok)
        if repeating(out):
            break
        guess = []
        for n in (3, 2):
            tail = past[-n:]
            at = next((i for i in range(len(past) - n - 1, -1, -1) if past[i:i + n] == tail), -1)
            if at >= 0:
                guess = past[at + n: at + n + width]
                break
        best = mx.argmax(eng._forward([tok] + guess, cache, len(guess) + 1), axis=-1).tolist()
        passes += 1
        n = next((i for i, g in enumerate(guess) if g != best[i]), len(guess))
        trim_prompt_cache(cache, len(guess) - n)
        for g in guess[:n]:
            if g in eng.eos or len(out) >= max_tokens or repeating(out):
                end = True
                break
            out.append(g)
            past.append(g)
        tok = best[n]
    text = eng.tok.decode(out)
    return Output(text, time.perf_counter() - t0, first, len(out), raw=text, passes=passes, truncated=len(out) >= max_tokens)


def run_tool(eng, ctx: str, task: str, max_tokens: int = 400, max_rounds: int = 6) -> Output:
    t0 = time.perf_counter()
    msgs = messages(ctx, task, TOOL)
    rest, cache, k0 = eng.start(msgs, tools=[CALCULATOR])
    seen = eng.prompt_ids(msgs, tools=[CALCULATOR])[:k0]
    first, total, calls, texts, raw = None, 0, [], [], ""
    for rounds in range(1, max_rounds + 1):
        ids = eng.prompt_ids(msgs, tools=[CALCULATOR])
        k = 0
        while k < min(len(ids), len(seen)) and ids[k] == seen[k]:
            k += 1
        k = min(k, len(ids) - 1)
        if len(seen) > k:
            for c in cache:
                c.trim(c.offset - k)
        out, f = _stream(eng, ids[k:], cache, max_tokens - total)
        first = f if first is None else first
        seen = (ids + out)[: cache[0].offset]
        total += len(out)
        text = eng.tok.decode(out)
        raw += text + "\n"
        found = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
        texts.append(re.sub(r"<tool_call>.*?(</tool_call>|$)", "", text, flags=re.S).strip())
        if not found or total >= max_tokens:
            break
        parsed = []
        for f_ in found:
            try:
                c = json.loads(f_)
                e = c["arguments"]["expression"] if isinstance(c["arguments"], dict) else str(c["arguments"])
            except Exception:
                e = f_
            parsed.append({"expression": str(e), "result": calculate(str(e))})
        calls += parsed
        msgs.append({"role": "assistant", "content": texts[-1], "tool_calls": [
            {"type": "function", "function": {"name": "calculator", "arguments": {"expression": p["expression"]}}} for p in parsed]})
        msgs += [{"role": "tool", "name": "calculator", "content": p["result"]} for p in parsed]
    return Output("\n".join(t for t in texts if t), time.perf_counter() - t0, first or 0.0, total, rounds, raw, calls,
                  passes=total, truncated=total >= max_tokens)


def run_ledger(eng, led: Ledger, ctx: str, task: str, max_tokens: int = 400, system: str = SYSTEM, **kw) -> Output:
    t0 = time.perf_counter()
    r, t = eng.generate(led, ctx, task, system=system, max_tokens=max_tokens, **kw)
    return Output(r.text, time.perf_counter() - t0, t.prefill, r.tokens, raw=r.raw, cert=r.receipt,
                  passes=t.passes, truncated=r.tokens >= max_tokens)


def run_ask(eng, led: Ledger, ctx: str, question: str, look: str) -> Output:
    t0 = time.perf_counter()
    r, t = eng.ask(led, ctx, question, look=look)
    dt = time.perf_counter() - t0
    raw = f"[{r.receipt['meta'].get('expression', '')}] {r.raw}"
    return Output(r.text, dt, t.prefill, t.tokens, raw=raw, cert=r.receipt, passes=t.passes)
