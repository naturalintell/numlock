# Engines

Numlock edits a model’s choices while it writes, so it has to sit inside the program that runs the model. It has four homes:

| Engine | Runs on | What was tested |
|---|---|---|
| [MLX](#mlx) | Macs with Apple silicon | Every result in the [benchmark](benchmark.md). The only one with `ask` and with guessing ahead |
| [SGLang](#sglang) | A server | A real server on Apple silicon: 6 requests at once, 6 valid receipts |
| [vLLM](#vllm) | A server with an NVIDIA GPU | A stand-in for vLLM only. It has not run on a real GPU yet |
| [Transformers](#transformers) | Anywhere | A small random model only |

MLX can write a locked number in one step. The other three take one step for each piece of it, so expect them to be slower.

## Sources

All four read the same kinds of source. In Python:

```python
from numlock import Ledger, add_facts, add_table, add_text

ledger = Ledger()
context = add_table(ledger, [["", "2025"], ["Revenue", "$4,213"]], caption="(in millions)")
context += "\n\n" + add_text(ledger, "The company had 1,204 employees at year end.")
```

For the servers and Transformers, sources are JSON:

```json
{"tables": [{"table": [["", "2025"], ["Revenue", "$4,213"]], "caption": "(in millions)"}],
 "texts": ["The company had 1,204 employees at year end."],
 "mode": "block"}
```

`mode` is `"block"` (the default: a number without a source cannot be written) or `"flag"` (the model writes freely, and the receipt marks numbers without a source). In flag mode, “about $4.2 billion” is accepted for a source value of 4,213 in millions, and “$4.4 billion” is flagged.

## MLX

```bash
pip install "numlock[mlx] @ git+https://github.com/naturalintell/numlock"
```

`engine.generate` writes free text, and `engine.ask` answers one question. Both are shown in the [README](../README.md#get-started). For flag mode, pass `mode="flag"` to `generate`.

## Transformers

```bash
pip install "numlock[hf] @ git+https://github.com/naturalintell/numlock"
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from numlock.engines.hf import generate

name = "Qwen/Qwen3-4B-Instruct-2507"
model, tokenizer = AutoModelForCausalLM.from_pretrained(name), AutoTokenizer.from_pretrained(name)
sources = {"tables": [{"table": [["", "2025", "2024"], ["Revenue", "$4,213", "$3,987"]], "caption": "(in millions)"}]}

result = generate(model, tokenizer, sources, "How did revenue change?")
print(result.text, result.receipt)
```

## SGLang

Install Numlock where the server runs, and start the server with `--enable-custom-logit-processor`. On a Mac, add `--mlx-enable-sampling`. Then, for each request:

```python
import requests
from numlock.engines.serve import finish, sglang_request

body = sglang_request(prompt, sources, max_new_tokens=300)
out = requests.post(url + "/generate", json=body).json()
result = finish(sources, out["output_ids"], vocab)          # vocab = numlock.Vocab(tokenizer)
```

The server returns the raw text, with its hidden calculations. `finish` turns it into the text for the reader and the receipt.

## vLLM

Installing Numlock beside vLLM registers the plugin. Then, for each request:

```python
SamplingParams(max_tokens=300, extra_args={"ledger": sources})
```

Over HTTP, send `"vllm_xargs": {"ledger": "<the sources as a JSON string>"}`. Requests without `ledger` are left alone. Use `finish` as above to get the text and the receipt. Speculative decoding is not supported yet.

If you run it on a real GPU, please [tell us how it went](https://github.com/naturalintell/numlock/issues/new/choose).
