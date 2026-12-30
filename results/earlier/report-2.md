# Results

Model: Qwen3-4B-Instruct-2507-4bit. Written by `python -m bench.report`.

## 1200 test questions

| | Accuracy | Unsourced numbers | Answers with one | Mean time | Median time |
|---|---|---|---|---|---|
| Model alone | 63.7% | 192 of 8,211 | 156 of 1200 | 0.68 s | 0.65 s |
| Model alone, second look | 68.2% | 179 of 7,387 | 151 of 1200 | 0.73 s | 0.71 s |
| Calculator tool | 65.1% | 189 of 9,159 | 167 of 1200 | 0.73 s | 0.66 s |
| Calculator tool, second look, short reply | 72.8% | 5 of 1,337 | 5 of 1200 | 0.57 s | 0.57 s |
| Numlock | 70.0% | 0 of 1,346 | 0 of 1200 | 0.43 s | 0.42 s |

Numlock minus each of the others, with 95% intervals. The last column counts the questions only one of the two got right.

| Compared with | Accuracy, points | Mean time, seconds | Only ledger / only the other |
|---|---|---|---|
| Model alone | +6.2 (+3.4 to +9.0) | -0.25 (-0.26 to -0.23) | 181 / 106 |
| Model alone, second look | +1.8 (-0.5 to +4.2) | -0.30 (-0.31 to -0.29) | 121 / 100 |
| Calculator tool | +4.9 (+2.3 to +7.7) | -0.30 (-0.31 to -0.28) | 163 / 104 |
| Calculator tool, second look, short reply | -2.8 (-4.1 to -1.4) | -0.14 (-0.15 to -0.13) | 17 / 50 |

### FinQA

| | Accuracy | Unsourced numbers | Answers with one | Mean time | Median time |
|---|---|---|---|---|---|
| Model alone | 53.2% | 106 of 3,123 | 84 of 400 | 0.78 s | 0.74 s |
| Model alone, second look | 58.2% | 95 of 2,818 | 81 of 400 | 0.82 s | 0.79 s |
| Calculator tool | 55.0% | 111 of 3,507 | 96 of 400 | 0.86 s | 0.74 s |
| Calculator tool, second look, short reply | 67.5% | 3 of 415 | 3 of 400 | 0.65 s | 0.63 s |
| Numlock | 64.5% | 0 of 428 | 0 of 400 | 0.49 s | 0.46 s |

### ConvFinQA

| | Accuracy | Unsourced numbers | Answers with one | Mean time | Median time |
|---|---|---|---|---|---|
| Model alone | 69.5% | 47 of 2,653 | 38 of 400 | 0.67 s | 0.65 s |
| Model alone, second look | 74.0% | 56 of 2,293 | 46 of 400 | 0.72 s | 0.69 s |
| Calculator tool | 71.0% | 45 of 2,795 | 40 of 400 | 0.67 s | 0.63 s |
| Calculator tool, second look, short reply | 76.2% | 0 of 412 | 0 of 400 | 0.57 s | 0.56 s |
| Numlock | 73.2% | 0 of 413 | 0 of 400 | 0.45 s | 0.42 s |

### TAT-QA

| | Accuracy | Unsourced numbers | Answers with one | Mean time | Median time |
|---|---|---|---|---|---|
| Model alone | 68.5% | 39 of 2,435 | 34 of 400 | 0.58 s | 0.55 s |
| Model alone, second look | 72.5% | 28 of 2,276 | 24 of 400 | 0.66 s | 0.63 s |
| Calculator tool | 69.2% | 33 of 2,857 | 31 of 400 | 0.66 s | 0.56 s |
| Calculator tool, second look, short reply | 74.5% | 2 of 510 | 2 of 400 | 0.49 s | 0.44 s |
| Numlock | 72.2% | 0 of 505 | 0 of 400 | 0.36 s | 0.33 s |

## 60 earnings summaries

| | Unsourced numbers | Answers with one | Mean time | Median time |
|---|---|---|---|---|
| Model alone | 81 of 1,735 | 50 of 60 | 1.93 s | 1.95 s |
| Calculator tool | 73 of 1,333 | 41 of 60 | 2.91 s | 2.92 s |
| Numlock | 0 of 1,814 | 0 of 60 | 2.71 s | 2.65 s |

Numlock minus the others, mean seconds: +0.78 (+0.66 to +0.89) against the model alone, -0.20 (-0.32 to -0.09) against the tool.

Receipts that pass the separate checker: 1257 of 1260. Answers that say "[not in sources]" somewhere: 11 of 1200 questions, 10 of 60 summaries.
