---
title: Numlock
emoji: 🔒
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: AI that can't make up numbers. Try to cheat it.
thumbnail: https://huggingface.co/spaces/naturalinc/numlock/resolve/main/share.png
tags:
  - hallucination
  - llm
  - constrained-decoding
  - provenance
  - citations
  - verifiable-ai
  - finance
  - finqa
  - mlx
  - vllm
  - sglang
datasets:
  - naturalinc/open-financial-data
models:
  - Qwen/Qwen3-4B-Instruct-2507
---

# Numlock: AI that can’t make up numbers

Numlock is an open-source add-on for language models that stops AI hallucinations in numbers. Every number the model writes is copied from your documents or calculated from them, and comes with a receipt.

In this demo you can:

1. **Press the Num Lock key** to see what the same AI writes with and without it.
2. **Try to type a made-up number.** Only keys that lead to a number in the source work.
3. **Open receipts** in six earnings summaries: select a number to see its source and calculation.

The page shows saved output of Qwen3-4B, so no model runs here. It is built by `python -m demo.build` in the repository.

[Website](https://natural.inc/numlock/) · [Code](https://github.com/naturalintell/numlock) · A work of [Natural Intelligence](https://natural.inc/)
