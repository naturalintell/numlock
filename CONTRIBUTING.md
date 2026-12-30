# Contributing to Numlock

Thank you for helping. Small changes are welcome, and some need no code.

## Good first contributions

| What | Where |
|---|---|
| A number that Numlock should have blocked, or blocked by mistake | [open an issue](https://github.com/naturalintell/numlock/issues/new/choose) |
| A run on a real GPU with vLLM. Nobody has tried it yet | [docs/engines.md](docs/engines.md#vllm) |
| Results with another model | [docs/benchmark.md](docs/benchmark.md#repeat-it) |
| Common phrases for another kind of text | [numlock/phrases.txt](numlock/phrases.txt) |
| A table that is read wrongly | [numlock/ingest.py](numlock/ingest.py) |

## Set up

```bash
pip install -e ".[test]"
```

```bash
pytest
```

The first run downloads a tokenizer from Hugging Face. On a Mac with Apple silicon, install `".[mlx,test]"` to include the MLX engine.

## Find your way

| File | What it does |
|---|---|
| `ingest.py`, `values.py` | read tables and text, and keep every number with its unit, scale and place |
| `session.py` | decides at each step what the model may write next |
| `expr.py` | the hidden calculations: which are allowed, and their exact result |
| `render.py` | writes a result in the source’s style |
| `receipt.py`, `verify.py` | make the receipt, and check it. `verify.py` imports nothing else from Numlock, and has to stay that way |
| `ask.py`, `focus.py`, `foresee.py` | single answers, the second look at the source, and guessing ahead |
| `engines/` | MLX, SGLang, vLLM and Transformers |

## Rules

1. **No number without a source.** In block mode a change may never let one through, however useful the text.
2. **A fix comes with a test** that fails without it.
3. **Figures in the docs come from [results](results).** `pytest` compares them. Please do not edit the saved runs.
