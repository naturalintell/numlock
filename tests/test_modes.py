"""Flag mode, tampering, and the typing rules a reader would care about."""
import copy

import pytest

from numlock import Session, verify
from numlock.values import claim_matches


def write(vocab, ledger, text, **kw):
    """Feed fixed text through a session, as if the model had written exactly this."""
    s = Session(ledger, vocab, **kw)
    while text:
        t = vocab.encode(text)[0]
        s.constraint()
        s.observe(t)
        text = text[len(vocab.text[t]):]
        while s.pending:                       # the decoder may write some of the text itself
            ahead, hidden = vocab.text[s.pending[0]], s.state is not None
            s.observe(s.pending[0])
            text = text[len(ahead):] if hidden and text.startswith(ahead) else text
    return s.finish()


def kinds(r):
    return [(n["text"], n["kind"]) for n in r.receipt["numbers"]]


def test_flag_mode_marks_only_what_has_no_source(vocab, ledger):
    r = write(vocab, ledger, "In 2025 revenue was $4,213 million, or about $4.2 billion, not $4.4 billion.", mode="flag")
    assert kinds(r) == [("2025", "label"), ("$4,213 million", "copy"), ("$4.2 billion", "copy"), ("$4.4 billion", "flagged")]
    v = verify(r.receipt, ledger.docs)
    assert v["ok"] and [f["number"] for f in v["flagged"]] == ["$4.4 billion"]


def test_a_calculation_is_evaluated_and_typed(vocab, ledger):
    r = write(vocab, ledger, "Revenue grew <<=(4,213 - 3,987) / 3,987 * 100>>")
    assert r.text == "Revenue grew 5.7%"
    r = write(vocab, ledger, "The change was <<=4,213 - 3,987>>")
    assert r.text == "The change was $226 million"
    assert verify(r.receipt, ledger.docs)["ok"]


@pytest.mark.parametrize("expr,shown", [("100 * (4,213 - 3,987) / 3,987", "5.7%"), ("(4,213 - 3,987) / 3,987 * 100", "5.7%"),
                                        ("120 * -1", "-$120 million"), ("4,213 * 41.5 / 100", "$1,748 million"),
                                        ("4,213 * 41.5%", "$1,748 million"), ("sum(2,713, 1,500)", "4,213 million")])
def test_the_ways_people_write_a_calculation(vocab, ledger, expr, shown):
    r = write(vocab, ledger, f"It is <<={expr}>>")
    assert r.text == f"It is {shown}"
    assert verify(r.receipt, ledger.docs)["ok"]


def test_percentages_and_money_do_not_mix(vocab, ledger):
    r = write(vocab, ledger, "It is <<=4,213 + 41.5%>>")
    assert "add" in r.receipt["rejected"][0] and not r.receipt["numbers"]


@pytest.mark.parametrize("claim,ok", [("about $4.2 billion", True), ("$4.3 billion", False), ("$4,213 million", True), ("€4.2 billion", False)])
def test_rounding_is_an_interval(ledger, claim, ok):
    q = next(c.q for c in ledger.cells.values() if c.raw == "$4,213")
    assert claim_matches(claim, q) is ok


def test_the_verifier_catches_tampering(vocab, ledger):
    r = write(vocab, ledger, "The change was <<=4,213 - 3,987>>")
    assert verify(r.receipt, ledger.docs)["ok"]
    for change in (lambda c: c["numbers"][0].update(value="227000000/1"),
                   lambda c: c["numbers"][0].update(tree=["-", c["numbers"][0]["tree"][2], c["numbers"][0]["tree"][1]]),
                   lambda c: c["cells"][next(iter(c["cells"]))].update(value="4214000000/1"),
                   lambda c: c["numbers"].clear(),
                   lambda c: c.update(text=c["text"].replace("226", "228"))):
        c = copy.deepcopy(r.receipt)
        change(c)
        assert not verify(c, ledger.docs)["ok"]
    docs = copy.deepcopy(ledger.docs)
    docs[0]["table"][1][1] = "$4,214"
    assert not verify(r.receipt, docs)["ok"]
    assert not verify(r.receipt, ledger.docs, text=r.text + " In all, 12 stores.")["ok"]


def test_numerals_of_other_scripts_are_numbers(ledger):
    cert = {"version": "x", "text": "5.柒%", "numbers": [], "cells": {}, "words": {}, "sources": ""}
    assert not verify(cert)["ok"]


FACTS = [{"name": "revenue_2025", "label": "Revenue", "period": "FY2025", "value": 4964980000, "unit": "USD"},
         {"name": "revenue_2024", "label": "Revenue", "period": "FY2024", "value": 4033120000, "unit": "USD"},
         {"name": "eps_2025", "label": "Diluted EPS", "period": "FY2025", "value": -1.37, "unit": "USD/shares"},
         {"name": "segment_a_2025", "label": "Segment A", "period": "FY2025", "value": 3000000000, "unit": "USD"},
         {"name": "segment_b_2025", "label": "Segment B", "period": "FY2025", "value": 1964980000, "unit": "USD"}]


def test_xbrl_facts_by_name_and_by_digits(vocab):
    from numlock import Ledger
    from numlock.ingest import add_facts
    led = Ledger()
    assert "revenue_2025 = $4,965 million (Revenue, FY2025)" in add_facts(led, FACTS)
    for text, want in [("Revenue rose <<=(revenue_2025 - revenue_2024) / revenue_2024 * 100>>", "Revenue rose 23.1%"),
                       ("Segments add up to <<=sum(segment_*_2025)|bn2>>", "Segments add up to $4.96 billion"),
                       ("Revenue was <<=4,965 - 4,033|mn1>>", "Revenue was $931.9 million")]:
        r = write(vocab, led, text, names=True)
        assert r.text == want
        assert verify(r.receipt, led.docs)["ok"], verify(r.receipt, led.docs)["errors"]


def test_a_divisor_is_the_count_of_the_values_listed(vocab, ledger):
    r = write(vocab, ledger, "The average is (4,213 + 3,987 + 3,544) divided by 3.")
    n = r.receipt["numbers"][-1]
    assert (n["text"], n["kind"], len(n["of"])) == ("3", "count", 3)
    assert verify(r.receipt, ledger.docs)["ok"]
    n["of"].pop()
    assert not verify(r.receipt, ledger.docs)["ok"]


def test_a_repeated_failure_stops_at_once_and_brackets_are_suggested(vocab, ledger):
    bad = "<<=4,213 - 3,987 / 3,987 * 100>>"
    s = Session(ledger, vocab)
    for text in ("Growth was " + bad, bad[2:]):
        while text:
            t = vocab.encode(text)[0]
            s.constraint()
            s.observe(t)
            text = text[len(vocab.text[t]):]
            while s.pending:
                ahead, hidden = vocab.text[s.pending[0]], s.state is not None and s.state[0] != "note"
                s.observe(s.pending[0])
                text = text[len(ahead):] if hidden and text.startswith(ahead) else text
        if len(s.problems) == 1:
            assert "brackets" in s.problems[0]
    assert len(s.problems) == 2 and s.abstained == 1
    assert "[not in sources]" in s.finish().text


def test_drafts_complete_numbers_and_common_shapes(vocab, ledger):
    s = Session(ledger, vocab)
    text = "Growth was <<=(4,213 - 3,98"
    while text:
        t = vocab.encode(text)[0]
        s.constraint()
        s.observe(t)
        text = text[len(vocab.text[t]):]
        if "3,98" in text and "- 3" in s.hidden:
            break
        while s.pending:
            ahead, hidden = vocab.text[s.pending[0]], s.state is not None
            s.observe(s.pending[0])
            text = text[len(ahead):] if hidden and text.startswith(ahead) else text
    guess = "".join(vocab.text[t] for t in s.draft())
    assert (s.hidden + guess) == "=(4,213 - 3,987) / 3,987 * 100>>"


def test_dividing_only_the_last_of_the_values_is_refused(vocab, ledger):
    from numlock.values import TypeProblem
    with pytest.raises(TypeProblem, match="only the last value"):
        Session(ledger, vocab)._sourced("4,213 + 3,987 / 2", "")
    assert Session(ledger, vocab)._sourced("(4,213 + 3,987) / 2", "")[1].text.strip("$") .startswith("4,100")


def test_small_source_values_are_not_mistaken_for_constants(vocab):
    from numlock import Ledger, add_table
    led = Ledger()
    add_table(led, [["", "2019", "2018"], ["Integration costs", "$ 17", "$ 8"], ["Other", "2", "5"]], caption="(in millions)")
    say = lambda e: Session(led, vocab)._sourced(e, "")[1].text
    assert say("(17 - 8) / 8 * 100") == "112.5%"
    assert say("17 / 8 * 100") == "212.5%"
    assert say("(17 - 8) / 8").strip().startswith("1.1")
    assert say("(17 + 8) / 2") in ("$12.5 million", "$13 million")
    assert say("(17 + 8) / 2 / 5 * 100")


def test_the_base_of_a_change_is_the_same_cell_as_above_it(vocab):
    from numlock import Ledger, add_table, add_text
    led = Ledger()
    add_table(led, [["", "2008", "2007"], ["Average shares", "228.3", "237.5"]], caption="(in units)")
    add_text(led, "It was 228.3 million in 2008 and 237.5 million in 2007.", "a")
    body = Session(led, vocab)._sourced("(228.3 - 237.5) / 237.5 * 100", "")
    assert body[1].text == "-3.9%"


def test_times_100_is_not_completed_to_a_longer_source_number(vocab):
    from numlock import Ledger, add_table
    led = Ledger()
    add_table(led, [["", "2019", "2018"], ["Notes", "750", "10012"], ["Total", "4938", "1000"]])
    for tail in ("1000", "10012"):
        s = Session(led, vocab)
        for t in vocab.encode("Answer: <<=750 / 4938 * 100"):
            s.constraint()
            s.observe(t)
        assert not s.pending, tail
        assert all(s.constraint().permits(t) for t in vocab.encode(">>")[:1])


def test_percent_headings_and_rates_in_names_do_not_make_amounts_percentages():
    from numlock import Ledger, add_table
    q = lambda led, r, c: next(x.q for x in led.cells.values() if x.where.get("row") == r and x.where.get("col") == c)
    led = Ledger()
    add_table(led, [["(in millions)", "carrying value"], ["6.25% notes due 2017", "698"], ["Gross margin %", "41"]])
    assert not q(led, 1, 1).percent and q(led, 2, 1).percent
    led = Ledger()
    add_table(led, [["", "", "Percent Change", "", ""], ["(in millions)", "2019", "Actual", "Constant", "2018"],
                    ["Cloud", "$ 857", "13", "14", "731"]])
    assert [q(led, 2, c).percent for c in (1, 2, 3, 4)] == [False, True, True, False]
    led = Ledger()
    add_table(led, [["", "Percent of revenue", ""], ["", "2019", "2018"], ["Cloud", "13", "14"]])
    assert q(led, 2, 1).percent and q(led, 2, 2).percent


def test_a_short_whole_number_is_not_ended_when_the_model_wants_a_decimal(vocab):
    import numpy as np
    from numlock import Ledger, add_table
    led = Ledger()
    add_table(led, [["(in millions)", "2006"], ["Leases", "144"], ["Other", "5"], ["Total", "2473"]])
    s = Session(led, vocab)
    for t in vocab.encode("Answer: 5"):
        s.constraint()
        s.observe(t)
    logits = np.zeros(vocab.size, dtype=np.float32)
    logits[vocab.encode(".")[0]] = 20
    assert int(s.constraint().apply(logits).argmax()) == vocab.opener
    logits[vocab.encode(" million")[0]] = 40
    assert int(s.constraint().apply(logits).argmax()) == vocab.encode(" million")[0]


def test_the_next_calculation_is_guessed_from_the_numbers_just_quoted(vocab, ledger):
    def guess(text):
        s = Session(ledger, vocab)
        while text or s.pending:
            t = s.pending[0] if s.pending else vocab.encode(text)[0]
            s.constraint()
            s.observe(t)
            text = text[len(vocab.text[t]):] if text.startswith(vocab.text[t]) else text
        return vocab.tokenizer.decode(s.draft())
    said = "Revenue rose to $4,213 million from $3,987 million, an increase of <<="
    assert guess(said) == "4,213 - 3,987>>"
    assert guess(said + "4,213 - 3,987>>$226 million, or <<=") == "(4,213 - 3,987) / 3,987 * 100>>"
