"""The native calculator format: calculation, final statement, receipt, and the second look at the sources."""
import pytest

from numlock import Ledger, add_text, verify
from numlock.ask import Calculation, Stating, messages, restatements
from numlock.focus import focus, second_look


def state(vocab, ledger, expr, text):
    s = Stating(ledger, vocab, Calculation(ledger, vocab, expr))
    while text:
        t = vocab.encode(text)[0]
        s.constraint()
        s.observe(t)
        text = text[len(vocab.text[t]):]
        while s.pending:
            ahead = vocab.text[s.pending[0]]
            s.observe(s.pending[0])
            text = text[len(ahead):] if text.startswith(ahead) else text
    return s.finish()


def only(r):
    (n,) = r.receipt["numbers"]
    return n


def test_the_value_is_quoted_and_traced_to_the_sources(vocab, ledger):
    r = state(vocab, ledger, "(4213 - 3987) / 3987 * 100", " 5.7%")
    assert r.text == "Answer: 5.7%"
    n = only(r)
    assert n["kind"] == "calc" and n["expr"] == "(4213 - 3987) / 3987 * 100"
    assert set(r.receipt["cells"]) <= set(ledger.cells)
    assert verify(r.receipt, ledger.docs)["ok"]


def test_a_ratio_may_be_stated_as_a_percentage(vocab, ledger):
    c = Calculation(ledger, vocab, "1500 / 4213")
    assert c.value == "0.3560" and "35.6%" in restatements(c.entry["q"], c.value)
    r = state(vocab, ledger, "1500 / 4213", " 35.6%")
    assert r.text == "Answer: 35.6%" and verify(r.receipt, ledger.docs)["ok"]


def test_a_source_number_may_be_the_answer_after_all(vocab, ledger):
    r = state(vocab, ledger, "4213 - 3987", " $3,987 million")
    assert r.text == "Answer: $3,987 million" and only(r)["kind"] == "copy"
    assert verify(r.receipt, ledger.docs)["ok"]


def test_a_number_from_nowhere_gives_way_to_the_value(vocab, ledger):
    s = Stating(ledger, vocab, Calculation(ledger, vocab, "4213 - 3987"))
    s.constraint()
    s.observe(vocab.opener, 1)              # it wanted digits that nothing supports
    r = s.finish()
    assert r.text == "Answer: $226 million" and verify(r.receipt, ledger.docs)["ok"]


def test_an_empty_answer_gives_the_value(vocab, ledger):
    r = Stating(ledger, vocab, Calculation(ledger, vocab, "4213 - 3987")).finish()
    assert r.text == "Answer: $226 million" and verify(r.receipt, ledger.docs)["ok"]


def test_a_year_as_the_last_word_is_kept(vocab, ledger):
    r = state(vocab, ledger, "4213", " 2025")
    assert r.text == "Answer: 2025" and only(r)["kind"] == "label"


def test_what_cannot_be_calculated_says_why(vocab, ledger):
    c = Calculation(ledger, vocab, "4213 + 41.5")
    assert not c.value and c.reply.startswith("error: ")


def test_the_ledger_is_not_changed(vocab, ledger):
    cells, docs, labels = set(ledger.cells), len(ledger.docs), dict(ledger.labels)
    state(vocab, ledger, "4213 - 3987", " $226 million")
    assert (set(ledger.cells), len(ledger.docs), dict(ledger.labels)) == (cells, docs, labels)


TABLE = [["", "2024", "2023"], ["Revenue", "4,213", "3,987"], ["Net income", "310", "295"], ["Capital expenditure", "120", "99"]]
TEXT = "Our offices are leased until 2031. Capital expenditure rose because of a new plant costing $18 million."


def test_the_second_look_keeps_the_table_and_the_closest_sentence():
    look = second_look(TABLE, TEXT, "Why did capital expenditure rise?", budget=90)
    assert "| Net income | 310 | 295 |" in look and "new plant" in look and "leased" not in look
    q = messages("ctx", "Why?", look)[1]["content"]
    assert q.count("Question: Why?") == 2 and messages("ctx", "Why?")[1]["content"].count("Question: Why?") == 1


def test_a_large_table_is_cut_to_the_closest_rows():
    rows = [["", "2024"]] + [[f"Item {i} of the register", str(1000 + i)] for i in range(400)] + [["Goodwill impairment", "77"]]
    look = second_look(rows, "", "What was the goodwill impairment?")
    assert "Goodwill impairment | 77" in look and len(look) < 5000


def test_nothing_relevant_is_not_an_error():
    assert focus([], "", "anything") == "" and second_look([], "", "anything") == ""


def test_a_source_value_may_be_restated_in_a_smaller_scale(vocab):
    led = Ledger()
    add_text(led, "Commitments due in 2007 are $254 million. All commitments come to $1.1 billion.")
    r = state(vocab, led, "254 / 1100 * 100", " 23.1%")
    assert r.text == "Answer: 23.1%" and verify(r.receipt, led.docs)["ok"]
    assert Calculation(led, vocab, "254 / 1,100 * 100").value == "23.1%"


def test_a_restated_value_sets_the_scale_of_one_without(vocab):
    led = Ledger()
    add_text(led, "Debt was $6.6 billion. The plan costs $ 660 in all.")
    assert Calculation(led, vocab, "660 / 6600 * 100").value == "10.0%"


def test_two_equal_values_may_be_compared(vocab, ledger):
    led = Ledger()
    from numlock import add_table
    add_table(led, [["", "Total", "Level 2"], ["Swaps", "442,262", "442,262"]])
    assert Calculation(led, vocab, "442262 / 442262 * 100").value == "100.0%"
    assert Calculation(ledger, vocab, "4213 / 4213").error


def value(vocab, led, expr):
    c = Calculation(led, vocab, expr)
    return c.value or c.told or c.error


@pytest.fixture
def report():
    from numlock import add_table
    led = Ledger()
    add_table(led, [["(in millions)", "2020", "2019", "2018"], ["Net income", "5,303", "407", "(515)"], ["Total cost", "$ 8,304", "$ 8,002", "$ 7,990"],
                    ["Tax rate", "33.2%", "16%", "21.5%"]])
    add_text(led, "Equity was 72% of the plan and debt 28. The price index stood at 161.43 against 150.27. "
                  "Shares were issued on 23 February 2018 and April 26, 2019. The company sold 2,590,898 units at 22.08 each.")
    add_text(led, "In how many years did net income exceed $400 million?", "q")
    return led


@pytest.mark.parametrize("expr, want", [
    ("8304 / 33.2%", "$25,012.0 million"),                        # the scale survives a percentage
    ("8304 / 0.332", "$25,012.0 million"),                        # which may be written as a decimal
    ("8304 / 1000", "$8.30 billion"),                             # a conversion changes the scale, not the value
    ("8304 * 1000000", "$8,304,000,000.00"),
    ("2590898 * 22.08 / 1000000", "57.21 million"),
    ("161.43 / 150.27 * 100 - 100", "7.4%"),
    ("161.43 / 150.27 - 1", "0.0743"),
    ("72 / 28", "2.57"),                                          # 28 beside 72% is a percentage
    ("(5303 + 407 + (-515)) / 3", "1,731.7 million"),
    ("if(5303 > 400, 1, 0) + if(407 > 400, 1, 0) + if(-515 > 400, 1, 0)", "2"),
    ("(5303 + 0 + 407) / 2", "2,855.0 million"),                  # a dash read as 0
    ("5303 > 407", "true"), ("5303 <= 407", "false"),
    ("(8002 - 7990) / 7990 * 100", "0.15%"),                      # not 0.2%
])
def test_what_models_write_in_calculator_calls(vocab, report, expr, want):
    from numlock.expr import Grammar
    g = Grammar(report, names=False, restate=True)
    assert g.complete(g.run(("operand", "", (), 0), expr)), "the grammar must allow it"
    assert value(vocab, report, expr) == want
    if want[0] not in "tf":
        r = Stating(report, vocab, Calculation(report, vocab, expr)).finish()
        assert r.text == f"Answer: {want}" and verify(r.receipt, report.docs)["ok"], verify(r.receipt, report.docs)


@pytest.mark.parametrize("expr", ["if(5303 > 400, 1, 1)", "1000 * 1000", "5303 * 7777", "if(5303, 1, 0)", "5303 > 400 > 407", "8304 / 0.333"])
def test_what_stays_refused(vocab, report, expr):
    assert Calculation(report, vocab, expr).error


def test_a_result_may_be_rounded_or_restated_but_not_changed(vocab, report):
    for expr, said, ok in [("8304 / 33.2%", " $25,012 million", True), ("72 / 28", " 257.1%", True), ("161.43 / 150.27 * 100 - 100", " 0.0743", True)]:
        r = state(vocab, report, expr, said)
        assert r.text == "Answer:" + said and verify(r.receipt, report.docs)["ok"], (r.text, verify(r.receipt, report.docs))


def test_dates_are_quoted_whole(vocab, report):
    r = state(vocab, report, "5303", " 23 February 2018")
    assert r.text == "Answer: 23 February 2018" and verify(r.receipt, report.docs)["ok"]
    r = state(vocab, report, "5303", " April 26, 2019")
    assert r.text == "Answer: April 26, 2019" and verify(r.receipt, report.docs)["ok"]


def test_a_price_does_not_take_the_scale_of_the_shares(vocab):
    from numlock import add_table
    led = Ledger()
    add_table(led, [["", "shares ( in thousands )", "weighted-average grant-date fair value"], ["Unvested", "1226", "78.29"]])
    assert value(vocab, led, "1226 * 78.29") == "95,984 thousand"


def test_an_amount_over_a_price_keeps_its_scale(vocab):
    led = Ledger()
    add_text(led, "The purchase price was $170 million, or $1.14 per share.")
    assert value(vocab, led, "170 / 1.14") == "149.12 million"
    r = state(vocab, led, "170 / 1.14", " 149 million")
    assert r.text == "Answer: 149 million" and verify(r.receipt, led.docs)["ok"]


def test_a_product_shows_the_scale_it_took(vocab):
    from numlock import add_table
    led = Ledger()
    add_table(led, [["(thousands of barrels per day)", "2006"], ["Refined product sales volumes", "1425"]])
    add_text(led, "The average sales price was $77.76.")
    c = Calculation(led, vocab, "1425 * 77.76")
    r = Stating(led, vocab, c).finish()
    assert "110,808" in c.value and "thousand" in c.value and verify(r.receipt, led.docs)["ok"], (c.value, verify(r.receipt, led.docs))


def test_a_percentage_may_keep_two_decimals(vocab):
    led = Ledger()
    add_text(led, "Interest income was $22.8 million, against $27.4 million a year earlier.")
    for expr in ("(27.4 - 22.8) / 27.4", "(27.4 - 22.8) / 27.4 * 100"):
        r = state(vocab, led, expr, " 16.79%")
        assert r.text == "Answer: 16.79%" and verify(r.receipt, led.docs)["ok"]


def test_a_loss_keeps_its_sign_even_when_typed_without_it(vocab):
    from numlock import add_table
    led = Ledger()
    add_table(led, [["", "2008"], ["Net income", "(515)"], ["Revenue", "900"]])
    assert value(vocab, led, "515") == "-515"
    assert value(vocab, led, "(-515)") == "-515"


@pytest.mark.parametrize("said", [" -RMB 1,559 million", " -1,559 million", " RMB -1,559 million"])
def test_a_minus_before_the_currency_counts(vocab, said):
    from numlock import add_table
    led = Ledger()
    add_table(led, [["(RMB in millions)", "2019", "2018"], ["Net cash", "9,241", "10,800"]])
    r = state(vocab, led, "9241 - 10800", said)
    assert "1,559" in r.text and "-" in r.text and verify(r.receipt, led.docs)["ok"], (r.text, verify(r.receipt, led.docs))


def test_the_checker_still_refuses_a_missing_or_added_minus():
    from numlock.verify import shown_matches
    from fractions import Fraction
    assert shown_matches("1,559 million", Fraction(-1559 * 10**6), False)
    assert shown_matches("-1,559 million", Fraction(1559 * 10**6), False)


def test_no_minus_in_front_of_a_positive_value(vocab):
    from numlock.render import render
    from numlock.values import TypeProblem
    led = Ledger()
    add_text(led, "Net income was $6.38 million.")
    q = next(iter(led.cells.values())).q
    with pytest.raises(TypeProblem):
        render(q, "", "a change of -$", None, False)
    assert render(q, "", "a change of $", None, False).text == "6.38 million"


def test_one_report_is_shown_in_one_scale():
    from numlock import add_facts
    fact = lambda n, v: {"name": n, "label": n, "period": "FY2025", "value": v, "unit": "USD"}
    text = add_facts(Ledger(), [fact("revenue", 86400000), fact("net_income", -577000)])
    assert "$86.4 million" in text and "-$0.577 million" in text
