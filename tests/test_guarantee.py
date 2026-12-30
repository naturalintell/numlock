"""The guarantee must not depend on the model. Here the model is random noise that wants to write numbers."""
import numpy as np
import pytest

from numlock import Session, verify

HOT = ["2", "4", "9", "$", " ", " million", " billion", "%", " percent", ",", ".", "-", " three", " twelve", " -", "(",
       "²", "½", "٣", "５", " Q", "FY", " <<", " <<=", "<", "\n", "\n\n", "1", "10", " decreased by $", " by", "ten", "x", " times",
       " mill", "ion", "/", ":", " fif", "teen"]


def run(vocab, ledger, seed, steps=220, **kw):
    rng = np.random.default_rng(seed)
    s = Session(ledger, vocab, **kw)
    hot = [i for t in HOT for i in vocab.encode(t)]
    finish = [i for t in (">>", ")", "=", "|", ">") for i in vocab.encode(t)]
    noise = rng.gumbel(size=vocab.size).astype(np.float32)       # drawn once, then rotated: 20x faster
    for _ in range(steps):
        logits = np.roll(noise, int(rng.integers(vocab.size)))
        logits[hot] += rng.uniform(0, 16)
        if s.state is not None:                    # otherwise noise nests brackets for ever
            logits[finish] += rng.uniform(0, 24)
        c = s.constraint()
        s.observe(int(np.argmax(c.apply(logits))), c.intent(logits))
    return s.finish()


@pytest.mark.parametrize("seed", range(150))
def test_noise_cannot_write_an_unsourced_number(vocab, ledger, seed):
    r = run(vocab, ledger, seed)
    v = verify(r.receipt, ledger.docs)
    assert v["ok"], (r.raw, v["errors"])


def test_noise_does_write_numbers(vocab, ledger):
    kinds = [n["kind"] for seed in range(30) for n in run(vocab, ledger, seed).receipt["numbers"]]
    assert {"copy", "calc", "label"} <= set(kinds)
