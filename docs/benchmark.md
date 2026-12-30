# The benchmark

**The question:** how often does an AI write a number that has no source, and what does it cost to stop that?

- **1,200 questions** about company reports: 400 each from the test sets of FinQA, ConvFinQA and TAT-QA.
- **120 earnings summaries**, each about another company, written from figures it reported to the SEC.
- **One model on one machine:** Qwen3-4B, 4-bit, on an Apple silicon laptop. Expect other numbers for other models.
- **One run**, on questions and companies never used before, with the code frozen first.

All tables, with each dataset apart: [results/report.md](../results/report.md).

## 1,200 questions

| | Right answers | Numbers with no source | Mean time | Numlock’s lead, points (95% interval) |
|---|---|---|---|---|
| Model alone | 62.7% | 244 of 8,156 | 0.66 s | +10.6 (+8.2 to +13.3) |
| Model alone, Numlock’s prompt | 67.8% | 200 of 7,222 | 0.72 s | +5.6 (+3.2 to +7.9) |
| Calculator | 63.9% | 231 of 9,064 | 0.72 s | +9.4 (+6.9 to +11.9) |
| Calculator, Numlock’s prompt | 74.3% | 8 of 1,363 | 0.56 s | −1.0 (−2.1 to +0.1) |
| **Numlock** | 73.3% | **0 of 1,339** | **0.43 s** | |

## 120 summaries

| | Numbers with no source | Summaries with at least one | Mean time | Numlock’s difference, seconds (95% interval) |
|---|---|---|---|---|
| Model alone | 158 of 3,433 | 81 of 120 | 1.73 s | −0.31 (−0.38 to −0.23) |
| Model alone, prompt lookup | 159 of 3,486 | 82 of 120 | 1.73 s | −0.31 (−0.38 to −0.23) |
| Calculator | 140 of 2,690 | 84 of 120 | 2.68 s | −1.26 (−1.33 to −1.19) |
| **Numlock** | **0 of 3,704** | **0 of 120** | **1.42 s** | |

## How to read this

- **Right answers.** Much of the lead comes from the prompt, not the lock. The parts of the source nearest the question are shown a second time (after [Prompt Repetition](https://arxiv.org/abs/2512.14982)), and the model answers in one line. A calculator with the same prompt is about as accurate, perhaps slightly more so.
- **Speed on questions.** 35% less time than the model alone, 40% less than the calculator, and 23% less than the calculator with Numlock’s prompt.
- **Speed on summaries.** 18% less than the model alone and 47% less than the calculator. Numlock guesses the next phrase, number and calculation together, and the model checks them in one pass ([foresee.py](../numlock/foresee.py)). A guess is kept only where the model agrees, so it does not steer the text. The phrases come from summaries of 60 other companies, written for the same task, so expect less speed on other kinds of text. To use your own, edit [phrases.txt](../numlock/phrases.txt).
- **Two ways of judging.** Numlock’s numbers are judged by its receipts. The others have none, so they are checked afterwards, and generously: a number counts as sourced if one step of arithmetic on the source can give it. These are not the same test.
- **Receipts.** 1,319 of 1,320 pass the separate checker. In the one that failed, “-RMB 1,559 million”, the answer was right, and the checker missed a minus before a currency written in letters. That is fixed since, and has a test.
- **Gaps.** 7 of the 1,200 answers and 15 of the 120 summaries say “[not in sources]” somewhere, where the model could not form a valid calculation.
- **Length.** 8 of Numlock’s 120 summaries reached the limit of 700 tokens and stop early. None of the others did.
- **Earlier tests.** In [an earlier test](../results/earlier/report-2.md) on 1,200 other questions, Numlock was 2.8 points behind the calculator with the same prompt, and three receipts failed. Its errors were used to fix Numlock, so only the later test counts as evidence for this version. The questions were tested before phrases were guessed ahead. That code is not used for questions, and 180 answers checked afterwards were identical.

## Repeat it

You need a Mac with Apple silicon. This downloads the questions:

```bash
pip install -e ".[mlx,test]" && python -m bench.data
```

These run both tests:

```bash
python -m bench.run --split test --skip 600 --n 400 --out results/questions-Qwen3-4B-Instruct-2507-4bit.jsonl
```

```bash
python -m bench.summaries run --n 120 --out results/summaries-Qwen3-4B-Instruct-2507-4bit.jsonl
```

This rebuilds the report from the saved runs. It needs no model:

```bash
python -m bench.report results/questions-Qwen3-4B-Instruct-2507-4bit.jsonl results/summaries-Qwen3-4B-Instruct-2507-4bit.jsonl
```

And this rebuilds the data behind the demo:

```bash
python -m demo.build
```
