# Results

Model: Qwen3-4B-Instruct-2507-4bit. Written by `python -m bench.report`.

## 1200 test questions

| | Accuracy | Unsourced numbers | Answers with one | Mean time | Median time |
|---|---|---|---|---|---|
| Model alone | 62.7% | 244 of 8,156 | 196 of 1200 | 0.66 s | 0.63 s |
| Model alone, second look | 67.8% | 200 of 7,222 | 189 of 1200 | 0.72 s | 0.69 s |
| Calculator tool | 63.9% | 231 of 9,064 | 192 of 1200 | 0.72 s | 0.64 s |
| Calculator tool, second look, short reply | 74.3% | 8 of 1,363 | 8 of 1200 | 0.56 s | 0.54 s |
| Numlock | 73.3% | 0 of 1,339 | 0 of 1200 | 0.43 s | 0.41 s |

Numlock minus each of the others, with 95% intervals. The last column counts the questions only one of the two got right.

| Compared with | Accuracy, points | Mean time, seconds | Only ledger / only the other |
|---|---|---|---|
| Model alone | +10.6 (+8.2 to +13.3) | -0.24 (-0.25 to -0.22) | 198 / 71 |
| Model alone, second look | +5.6 (+3.2 to +7.9) | -0.29 (-0.30 to -0.28) | 138 / 71 |
| Calculator tool | +9.4 (+6.9 to +11.9) | -0.30 (-0.31 to -0.28) | 181 / 68 |
| Calculator tool, second look, short reply | -1.0 (-2.1 to +0.1) | -0.13 (-0.13 to -0.12) | 16 / 28 |

### FinQA

| | Accuracy | Unsourced numbers | Answers with one | Mean time | Median time |
|---|---|---|---|---|---|
| Model alone | 48.5% | 133 of 3,292 | 97 of 400 | 0.78 s | 0.73 s |
| Model alone, second look | 56.2% | 112 of 2,842 | 105 of 400 | 0.81 s | 0.78 s |
| Calculator tool | 53.0% | 120 of 3,540 | 102 of 400 | 0.86 s | 0.73 s |
| Calculator tool, second look, short reply | 66.2% | 3 of 418 | 3 of 400 | 0.64 s | 0.61 s |
| Numlock | 65.5% | 0 of 415 | 0 of 400 | 0.48 s | 0.46 s |

### ConvFinQA

| | Accuracy | Unsourced numbers | Answers with one | Mean time | Median time |
|---|---|---|---|---|---|
| Model alone | 71.5% | 62 of 2,494 | 55 of 400 | 0.64 s | 0.62 s |
| Model alone, second look | 74.5% | 47 of 2,128 | 45 of 400 | 0.70 s | 0.66 s |
| Calculator tool | 68.5% | 66 of 2,708 | 54 of 400 | 0.66 s | 0.63 s |
| Calculator tool, second look, short reply | 77.8% | 4 of 415 | 4 of 400 | 0.57 s | 0.55 s |
| Numlock | 76.0% | 0 of 407 | 0 of 400 | 0.44 s | 0.41 s |

### TAT-QA

| | Accuracy | Unsourced numbers | Answers with one | Mean time | Median time |
|---|---|---|---|---|---|
| Model alone | 68.2% | 49 of 2,370 | 44 of 400 | 0.57 s | 0.55 s |
| Model alone, second look | 72.5% | 41 of 2,252 | 39 of 400 | 0.65 s | 0.61 s |
| Calculator tool | 70.2% | 45 of 2,816 | 36 of 400 | 0.65 s | 0.56 s |
| Calculator tool, second look, short reply | 79.0% | 1 of 530 | 1 of 400 | 0.46 s | 0.44 s |
| Numlock | 78.5% | 0 of 517 | 0 of 400 | 0.36 s | 0.32 s |

## 120 earnings summaries

| | Unsourced numbers | Answers with one | Mean time | Median time |
|---|---|---|---|---|
| Model alone | 158 of 3,433 | 81 of 120 | 1.73 s | 1.71 s |
| Model alone, prompt lookup | 159 of 3,486 | 82 of 120 | 1.73 s | 1.70 s |
| Calculator tool | 140 of 2,690 | 84 of 120 | 2.68 s | 2.67 s |
| Numlock | 0 of 3,704 | 0 of 120 | 1.42 s | 1.39 s |

Numlock minus the others, mean seconds: -0.31 (-0.38 to -0.23) against the model alone, -0.31 (-0.38 to -0.23) against it with prompt lookup, -1.26 (-1.33 to -1.19) against the tool.

Receipts that pass the separate checker: 1319 of 1320. Answers that say "[not in sources]" somewhere: 7 of 1200 questions, 15 of 120 summaries.
