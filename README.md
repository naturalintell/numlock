<p align="center"><a href="https://natural.inc/numlock/"><img src="assets/mark.svg" width="88" alt="Numlock: a yellow keyboard key with a padlock on it"></a></p>
<h1 align="center">Numlock</h1>

<p align="center">
  <a href="https://natural.inc/numlock/#try"><img src="https://img.shields.io/badge/Try_it-in_your_browser-ffd21f?style=flat&labelColor=14151a" alt="Try it in your browser"></a>
  <a href="https://huggingface.co/spaces/naturalinc/numlock"><img src="https://img.shields.io/badge/Hugging_Face-Space-ff9d00?style=flat&labelColor=14151a&logo=huggingface&logoColor=ffd21e" alt="Numlock on Hugging Face Spaces"></a>
  <a href="#results"><img src="https://img.shields.io/badge/made--up_numbers-0_of_5%2C043-12913f?style=flat&labelColor=14151a" alt="Numbers without a source: 0 of 5,043"></a>
  <a href="https://x.com/naturalintelinc"><img src="https://img.shields.io/badge/Follow-%40naturalintelinc-1d9bf0?style=flat&labelColor=14151a&logo=x&logoColor=white" alt="Follow @naturalintelinc on X"></a><br>
  <a href="docs/engines.md#mlx"><img src="https://img.shields.io/badge/MLX-Apple_silicon-7048e8?style=flat&labelColor=14151a&logo=apple&logoColor=white" alt="Works with MLX on Apple silicon"></a>
  <a href="docs/engines.md#sglang"><img src="https://img.shields.io/badge/SGLang-plugin-e8590c?style=flat&labelColor=14151a" alt="SGLang plugin"></a>
  <a href="docs/engines.md#vllm"><img src="https://img.shields.io/badge/vLLM-plugin-1c7ed6?style=flat&labelColor=14151a" alt="vLLM plugin"></a>
  <a href="docs/engines.md#transformers"><img src="https://img.shields.io/badge/Transformers-any_model-0c8599?style=flat&labelColor=14151a&logo=huggingface&logoColor=white" alt="Works with Hugging Face Transformers"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.9%2B-3776ab?style=flat&labelColor=14151a&logo=python&logoColor=white" alt="Python 3.9 or newer"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2b8a3e?style=flat&labelColor=14151a" alt="MIT license"></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/PRs-welcome-c2255c?style=flat&labelColor=14151a&logo=github&logoColor=white" alt="Pull requests welcome"></a>
</p>

<h2 align="center">AI that can’t make up numbers.</h2>

<p align="center">Numlock is an open-source add-on for language models that stops AI hallucinations in numbers.<br>Every number the model writes is copied from your documents or calculated from them, and comes with a receipt.</p>

<p align="center"><a href="https://natural.inc/numlock/#try"><b>Try to cheat it</b></a> &nbsp;·&nbsp; <a href="#get-started"><b>Get started</b></a> &nbsp;·&nbsp; <a href="#results"><b>Results</b></a> &nbsp;·&nbsp; <a href="#how-it-works"><b>How it works</b></a> &nbsp;·&nbsp; <a href="https://natural.inc/numlock/"><b>Website</b></a></p>

<p align="center"><a href="https://natural.inc/numlock/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/hero.png"><img src="assets/hero.gif" width="100%" alt="The same AI summarizes the same annual report twice. Alone, it writes that cash flow grew by 22.3%, a number that no source has. With Numlock, it writes 23.1%, and shows the calculation: 81.1 million minus 65.9 million, divided by 65.9 million."></picture></a></p>

Ask an AI to summarize a company’s results and it will often explain the math correctly, then write a number that does not follow. In our tests, 81 of 120 summaries had at least one such number. With Numlock, none did.

## Features

<table>
<tr>
<td width="42%" valign="top"><h3>Made-up numbers can’t be typed</h3>Numlock works while the AI writes, one digit at a time. If your document says $81.1 million, then after an 8 only the 1 works. Every other key is locked.<br><br><a href="https://natural.inc/numlock/#try"><b>Try the keyboard yourself</b></a></td>
<td><a href="https://natural.inc/numlock/#try"><img src="assets/keys.png" alt="A number pad. An 8 has been typed. The source prints 81.1 million, so only the 1 key is lit."></a></td>
</tr>
<tr>
<td valign="top"><h3>It calculates instead of guessing</h3>Need a growth rate that the document does not print? The AI chooses the calculation, Numlock does the arithmetic, and the exact result goes into the sentence.</td>
<td><img src="assets/calc.png" alt="The AI picks the calculation, 81.1 minus 65.9, divided by 65.9. Numlock does the arithmetic: 23.1%. The reader sees: or a 23.1% increase."></td>
</tr>
<tr>
<td valign="top"><h3>Every number has a receipt</h3>See which figure in which document a number came from, and how it was calculated. A small separate checker replays every receipt, so you do not have to take the AI’s word for it.<br><br><a href="docs/receipt.md"><b>What is in a receipt</b></a></td>
<td><a href="docs/receipt.md"><img src="assets/receipt.png" alt="A paper receipt for 23.1%, with the calculation, the two source figures, and the line: checked by a separate program."></a></td>
</tr>
<tr>
<td valign="top"><h3>It says when it does not know</h3>If the AI can neither find a number in your documents nor work it out, it writes <code>[not in sources]</code>. A visible gap is better than a confident mistake.</td>
<td><img src="assets/gap.png" alt="Asked for the 2011 to 2012 increase in the Dow Jones U.S. Technology Index, the AI alone wrote 9.95%, which has no source. The right answer was 9.42%. With Numlock it wrote: not in sources."></td>
</tr>
<tr>
<td valign="top"><h3>It knows what the numbers mean</h3>Numlock tracks dollars, shares, percentages, thousands and millions. It refuses to add revenue to earnings per share, however sure the AI is.</td>
<td><img src="assets/units.png" alt="469 million dollars of revenue plus 0.96 dollars per share: refused. Numlock cannot add dollars and dollars per share."></td>
</tr>
<tr>
<td valign="top"><h3>It is faster, too</h3>There is no second call to a calculator tool and no retraining. Many numbers and common phrases are filled in several words at a time.<br><br><a href="#results"><b>See the results</b></a></td>
<td><a href="#results"><img src="assets/speed.png" alt="Time to answer a question: 0.66 seconds for the AI alone, 0.72 with a calculator, 0.43 with Numlock. Time to write a summary: 1.73 seconds alone, 2.68 with a calculator, 1.42 with Numlock."></a></td>
</tr>
</table>

**Also in the box**

- **Flag mode:** let the AI write freely, and mark each number that has no source.
- **Single answers:** `ask` returns one figure with its calculation, for questions over tables.
- **Any source:** tables, plain text, and the facts that companies report to the SEC.
- **A tiny checker:** [one file](numlock/verify.py) that uses only Python’s standard library.

## Use cases

Real questions from the test, answered by the same AI with and without Numlock:

| Asked about a company’s report | AI alone | With Numlock |
|---|---|---|
| What is the growth rate in net income of the Bermuda subsidiaries from 2007 to 2008? | ❌&nbsp;−48.9% | ✅&nbsp;**−55.4%**<br><sub>(684 − 1,535) ÷ 1,535</sub> |
| What percentage of net assets acquired was considered goodwill? | ❌&nbsp;8.18% | ✅&nbsp;**81.6%**<br><sub>13,536 ÷ 16,594</sub> |
| What is the percentage change in total accrued liabilities in 2018 and 2019? | ❌&nbsp;79.4% | ✅&nbsp;**73.7%**<br><sub>(15,562 − 8,960) ÷ 8,960</sub> |

Use it for:

- **Earnings and filing summaries** whose growth rates match the statements
- **Questions over tables**, with the cells behind each answer
- **Reports that somebody audits**, where every number can be replayed
- **Checking AI text as it is written**, with flag mode

## Works with

<p>
  <a href="docs/engines.md#mlx"><kbd>&nbsp;MLX&nbsp;</kbd></a> &nbsp;
  <a href="docs/engines.md#sglang"><kbd>&nbsp;SGLang&nbsp;</kbd></a> &nbsp;
  <a href="docs/engines.md#vllm"><kbd>&nbsp;vLLM&nbsp;</kbd></a> &nbsp;
  <a href="docs/engines.md#transformers"><kbd>&nbsp;Hugging Face Transformers&nbsp;</kbd></a>
</p>

MLX is the engine behind every result on this page. SGLang was checked in a real server. vLLM has not run on a real GPU yet, and Transformers was tested with a small model only. [What was tested, and how to use each one](docs/engines.md).

## Get started

On a Mac with Apple silicon:

```bash
pip install "numlock[mlx] @ git+https://github.com/naturalintell/numlock"
```

```python
from numlock import Ledger, add_table, verify
from numlock.engines.mlx import Engine

ledger = Ledger()                                   # keeps every number in your documents
context = add_table(ledger, [
    ["", "2025", "2024"],
    ["Revenue", "$4,213", "$3,987"],
], caption="(in millions)")

engine = Engine("mlx-community/Qwen3-4B-Instruct-2507-4bit")
result, timing = engine.generate(ledger, context, "How did revenue change?")

print(result.text)                                  # the answer
print(verify(result.receipt, ledger.docs))          # the check
```

For a question with one answer, `ask` is faster and more accurate:

```python
from numlock.focus import second_look

table = [["", "2025", "2024"], ["Revenue", "$4,213", "$3,987"]]
question = "What was the percentage change in revenue?"
result, timing = engine.ask(ledger, context, question, look=second_look(table, "", question, []))
```

On Linux, or with another model or server, see [engines](docs/engines.md).

## Results

1,200 questions about company reports and 120 earnings summaries, with the same small AI model on one laptop:

| | Right answers | Questions: numbers with no source | Time | Summaries: numbers with no source | Time |
|---|---|---|---|---|---|
| AI alone | 62.7% | 244 of 8,156 | 0.66&nbsp;s | 158 of 3,433 | 1.73&nbsp;s |
| AI with a calculator | 63.9% | 231 of 9,064 | 0.72&nbsp;s | 140 of 2,690 | 2.68&nbsp;s |
| AI with a calculator and Numlock’s prompt | **74.3%** | 8 of 1,363 | 0.56&nbsp;s | | |
| **AI with Numlock** | 73.3% | **0 of 1,339** | **0.43&nbsp;s** | **0 of 3,704** | **1.42&nbsp;s** |

Much of the gain in right answers comes from Numlock’s prompt. A calculator with the same prompt is about as accurate, but slower, and it still let 8 numbers through. [How this was measured, with every caveat](docs/benchmark.md).

### What Numlock does not do

It guarantees where a number came from. It does not guarantee that the AI picked the right one, or that the words around it are true. Asked about 2023, it can still calculate correctly from 2025 figures. That is what the receipt is for.

## How it works

A language model writes one small piece of text at a time, choosing from a list of likely pieces. Numlock edits that list before each choice.

| The AI wants to write | What Numlock does |
|---|---|
| a number that the source prints | lets it through digit by digit, then adds the source’s unit |
| a number that the source does not print | blocks the digits and opens a hidden calculation, `<<=(4,213 - 3,987) / 3,987 * 100>>`, then writes the result: `5.7%` |
| a number that cannot be found or calculated | writes `[not in sources]` |

This is a form of constrained decoding. It needs access to the model’s choices, so it works with models that you run yourself, not with hosted APIs that return only text.

## Community and support

- **Questions and ideas:** [open an issue](https://github.com/naturalintell/numlock/issues/new/choose)
- **News:** follow [@naturalintelinc](https://x.com/naturalintelinc) on X
- **Like it?** A star helps other people find it.

## Developing

```bash
git clone https://github.com/naturalintell/numlock && cd numlock && pip install -e ".[test]"
```

```bash
pytest
```

[CONTRIBUTING.md](CONTRIBUTING.md) shows where to start, and [docs/benchmark.md](docs/benchmark.md) how to repeat the tests.

## Credits

- Test questions: [FinQA](https://github.com/czyssrs/FinQA) and [ConvFinQA](https://github.com/czyssrs/ConvFinQA) (MIT), and [TAT-QA](https://github.com/NExTplusplus/TAT-QA) (data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The files in [results](results) quote its questions and answers beside the AI’s. Summaries use figures that companies reported to the SEC, from [Open Financial Data](https://huggingface.co/datasets/naturalinc/open-financial-data).
- Ideas: the calculator notes of [GSM8K](https://arxiv.org/abs/2110.14168) (Cobbe et al., 2021) and [Prompt Repetition](https://arxiv.org/abs/2512.14982).

[MIT license](LICENSE). A work of [Natural Intelligence](https://natural.inc/).
