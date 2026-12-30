"""The torch edits must match the numpy reference, and the plugins must drive a session correctly.

The vLLM and SGLang base classes are stubbed: this checks our side of the interface, not the servers.
"""
import sys
import types
from types import SimpleNamespace

import numpy as np
import json

import pytest

torch = pytest.importorskip("torch")

from numlock import verify
from numlock.engines import serve
from .test_guarantee import HOT

REQUEST = {"tables": [{"table": [["", "2025", "2024"], ["Revenue", "$4,213", "$3,987"], ["Gross margin", "41.5%", "39.8%"]],
                       "caption": "(in millions)"}], "texts": ["The company bought back 583 stores in 2025."]}


def noise(vocab, rng, base, hot, closing, inside):
    x = np.roll(base, int(rng.integers(vocab.size)))
    x[hot] += rng.uniform(0, 16)
    if inside:
        x[closing] += rng.uniform(0, 24)
    return x


@pytest.fixture(scope="module")
def sets(vocab):
    return ([i for t in HOT for i in vocab.encode(t)], [i for t in (">>", ")", "=", ">") for i in vocab.encode(t)])


@pytest.mark.parametrize("mode", ["block", "flag"])
@pytest.mark.parametrize("seed", range(6))
def test_torch_matches_numpy_and_replay_matches_the_stream(vocab, sets, seed, mode):
    rng = np.random.default_rng(seed)
    base = rng.gumbel(size=vocab.size).astype(np.float32)
    request = {**REQUEST, "mode": mode}
    s, out = serve.Stream(request, vocab), []
    for _ in range(120):
        x = noise(vocab, rng, base, *sets, s.session.state is not None)
        row = torch.tensor(x)
        s.edit(out, row)
        want = s.next.apply(x)
        got = row.numpy()
        assert np.array_equal(np.isfinite(want), np.isfinite(got))
        ok = np.isfinite(want)
        assert np.allclose(want[ok], got[ok], atol=1e-3)
        out.append(int(got.argmax()))
    r = serve.finish(request, out, vocab)
    led, _ = serve.ledger_from(request)
    s.catch_up(out)
    assert r.text == s.session.finish().text
    assert verify(r.receipt, led.docs)["ok"], r.raw


def stub(monkeypatch, name, **attrs):
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        n = ".".join(parts[:i])
        if n not in sys.modules or i == len(parts):
            monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    for k, v in attrs.items():
        setattr(sys.modules[name], k, v)


def test_vllm_plugin(monkeypatch, vocab, sets):
    stub(monkeypatch, "vllm.v1.worker.gpu.sample.logits_processor", LogitsProcessor=object)
    monkeypatch.delitem(sys.modules, "numlock.engines.vllm", raising=False)
    from numlock.engines.vllm import LedgerLogitsProcessor as P
    n, prompt = 4, [11, 12, 13]
    req = SimpleNamespace(all_token_ids=SimpleNamespace(gpu=torch.zeros((n, 400), dtype=torch.long)),
                          prompt_len=SimpleNamespace(np=np.zeros(n, dtype=np.int64)))
    p = P(SimpleNamespace(speculative_config=None), req)
    p.vocab = vocab
    params = SimpleNamespace(extra_args={"ledger": REQUEST})
    P.validate_params(params)
    with pytest.raises(ValueError):
        P.validate_params(SimpleNamespace(extra_args={"ledger": {"texts": []}}))
    assert p.add_request(2, params) and p.add_request(0, params) and not p.add_request(1, SimpleNamespace(extra_args=None))
    for s in (0, 1, 2):
        req.prompt_len.np[s] = 3
        req.all_token_ids.gpu[s, :3] = torch.tensor(prompt)
    outs, rng = {0: [], 1: [], 2: []}, np.random.default_rng(1)
    base = rng.gumbel(size=vocab.size).astype(np.float32)
    for step in range(100):
        order = [2, 0, 1] if step % 2 else [0, 1, 2]          # rows are reordered between steps
        x = np.stack([noise(vocab, rng, base, *sets, True) for _ in order])
        logits = torch.tensor(x)
        p.apply(logits, SimpleNamespace(expanded_idx_mapping=torch.tensor(order), pos=torch.tensor([2 + step] * 3)))
        assert np.array_equal(logits[order.index(1)].numpy(), x[order.index(1)])       # not our request
        for i, s in enumerate(order):
            t = int(logits[i].argmax())
            outs[s].append(t)
            req.all_token_ids.gpu[s, 3 + step] = t
    led, _ = serve.ledger_from(REQUEST)
    for s in (0, 2):
        assert verify(serve.finish(REQUEST, outs[s], vocab).receipt, led.docs)["ok"]


def test_sglang_plugin(monkeypatch, vocab, sets):
    stub(monkeypatch, "sglang.srt.sampling.custom_logit_processor", CustomLogitProcessor=object)
    monkeypatch.delitem(sys.modules, "numlock.engines.sglang", raising=False)
    from numlock.engines.sglang import LedgerLogitProcessor
    p, reqs = LedgerLogitProcessor(), [SimpleNamespace(rid=str(i), output_ids=[], tokenizer=vocab.tokenizer) for i in range(2)]
    rng = np.random.default_rng(2)
    base = rng.gumbel(size=vocab.size).astype(np.float32)
    for _ in range(80):
        logits = torch.tensor(np.stack([noise(vocab, rng, base, *sets, True) for _ in reqs]))
        p(logits, [{"ledger": REQUEST, "__req__": r} for r in reqs])
        for r, row in zip(reqs, logits):
            r.output_ids.append(int(row.argmax()))
    led, _ = serve.ledger_from(REQUEST)
    for r in reqs:
        assert verify(serve.finish(REQUEST, r.output_ids, vocab).receipt, led.docs)["ok"]


def test_an_answer_from_a_server_that_ignored_the_plugin_is_refused(vocab):
    request = {"texts": ["Revenue was $4,213 million."]}
    with pytest.raises(serve.NotConstrained):
        serve.finish(request, vocab.encode("Revenue was $9,999 million."), vocab)


def test_sglang_request_needs_no_sglang():
    body = serve.sglang_request("p", {"tables": [{"table": [["", "2025"], ["Revenue", "$4,213"]]}]}, max_new_tokens=9)
    params = body["sampling_params"]["custom_params"]
    assert all(isinstance(v, str) for v in params.values())          # the server refuses nested values
    assert json.loads(params["ledger"])["tables"]
