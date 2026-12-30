# Results

Every figure in the README, on the website and in the [benchmark page](../docs/benchmark.md) comes from these files. The runs are saved exactly as the models wrote them.

| File | What it holds |
|---|---|
| [report.md](report.md), [report.json](report.json) | The tables, written by `python -m bench.report` from the two files below |
| `questions-<model>.jsonl` | 1,200 questions, each answered by five systems |
| `summaries-<model>.jsonl` | 120 earnings summaries, each written by four systems |
| `earlier/` | Tests of older versions. They were used to find mistakes, so they do not count as evidence for this one |

Numlock’s former name was Ledger decoding, so it is called `ledger` in the data.

Questions and answers are from FinQA and ConvFinQA (MIT license) and TAT-QA ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), selected and reformatted. Company figures are from SEC filings.
