"""Guessing ahead: often right, always allowed, and without any effect on the answer."""
import re

import pytest

from numlock import Ledger
from numlock.foresee import PHRASES, foresee
from numlock.ingest import add_facts
from numlock.session import Session

FACTS = [{"name": f"{n}_{y}", "label": l, "period": f"FY{y}", "value": v, "unit": "USD"} for n, l, a, b in (
    ("revenue", "Revenue", 4965e6, 4033e6), ("operating_income", "Operating income", 264e6, 202e6),
    ("net_income", "Net income", 202e6, 173e6), ("operating_cash_flow", "Cash flow from operating activities", 61.8e6, 249e6))
    for y, v in ((2026, int(a)), (2025, int(b)))]


def after(vocab, text):
    """A session that has written `text`, forced tokens included."""
    led = Ledger()
    add_facts(led, FACTS)
    s = Session(led, vocab, names=True)
    while len(s.raw) < len(text):
        s.constraint()
        t = s.pending[0] if s.pending else vocab.encode(text[len(s.raw):])[0]
        s.observe(t)
    assert s.raw.startswith(text)
    return s


def ahead(vocab, s, **kw):
    return "".join(vocab.text[t] for t in foresee(s, **kw)[0])


@pytest.mark.parametrize("text, want", [
    ("Revenue increased to $", "4,965 million in FY2026 from $4,033 million in FY2025"),
    ("Revenue increased to $4,965 million in FY2026 from $4,033 million in FY2025, representing a growth of", " <<=4,965 - 4,033>>$932 million"),
    ("Cash flow from operations declined to $61.8 million in FY2026 from $249 million in FY2025, a decrease of", " <<=249 - 61.8>>$187.2 million"),
    ("Operating margin improved to", " <<=264 / 4,965 * 100>>5.3%"),
])
def test_it_guesses_the_number_and_the_calculation(vocab, text, want):
    assert ahead(vocab, after(vocab, text), limit=40).startswith(want)


def test_every_guess_is_allowed_and_the_session_is_untouched(vocab):
    text = "Revenue increased to $4,965 million in FY2026 from $4,033 million in FY2025, representing a growth of <<=4,965 - 4,033>>$932 million, or"
    for n in range(8, len(text), 7):
        s = after(vocab, text[:n])
        before = (s.raw, s.visible, len(s.numbers), s.tokens, list(s.pending), s.state, s.num)
        tokens, rules = foresee(s)
        assert len(tokens) == len(rules) and all(r.permits(t) for r, t in zip(rules, tokens))
        assert before == (s.raw, s.visible, len(s.numbers), s.tokens, list(s.pending), s.state, s.num)


def test_a_source_without_periods_or_a_known_subject_is_no_problem(vocab):
    s = Session(Ledger(), vocab)
    s.constraint()
    foresee(s)


def test_the_phrases_hold_no_figures():
    assert not re.search(r"\d", PHRASES.read_text())
