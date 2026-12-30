"""Hugging Face transformers, for any causal language model:

    from numlock.engines.hf import generate
    result = generate(model, tokenizer, {"tables": [...], "texts": [...]}, "Summarise the results.")
    result.text, result.receipt

Forced tokens cost one step each here; the MLX engine sends them through the model together.
"""
from __future__ import annotations

from typing import Dict, List

from transformers import LogitsProcessor, LogitsProcessorList

from ..prompt import NAMED, SYSTEM, messages
from ..session import Result
from ..vocab import Vocab
from .serve import Stream, finish, ledger_from

_VOCAB: Dict[int, tuple] = {}


def vocab_for(tokenizer, eos=()) -> Vocab:
    if id(tokenizer) not in _VOCAB:
        _VOCAB[id(tokenizer)] = (Vocab(tokenizer, eos), tokenizer)      # holding the tokenizer keeps its id
    return _VOCAB[id(tokenizer)][0]


class LedgerProcessor(LogitsProcessor):
    """For model.generate(logits_processor=[...]). One request dict per row; None leaves a row alone."""

    def __init__(self, requests: List, vocab: Vocab, prompt_length: int):
        self.streams = [Stream(r, vocab) if r else None for r in requests]
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores):
        scores = scores.clone()
        for row, ids, s in zip(scores, input_ids, self.streams):
            if s:
                out = ids[self.prompt_length:].tolist()
                if not (out and out[-1] in s.vocab.eos):
                    s.edit(out, row)
        return scores


def generate(model, tokenizer, request: Dict, task: str, *, max_new_tokens: int = 512, **kw) -> Result:
    eos = model.generation_config.eos_token_id
    vocab = vocab_for(tokenizer, eos if isinstance(eos, (list, tuple)) else [] if eos is None else [eos])
    _, context = ledger_from(request)
    system = SYSTEM + (NAMED if request.get("names") else "")
    enc = tokenizer.apply_chat_template(messages(context, task, system), add_generation_prompt=True,
                                        return_tensors="pt", return_dict=True).to(model.device)
    n = enc["input_ids"].shape[1]
    kw.setdefault("do_sample", False)
    out = model.generate(**enc, max_new_tokens=max_new_tokens,
                         logits_processor=LogitsProcessorList([LedgerProcessor([request], vocab, n)]), **kw)
    return finish(request, out[0, n:].tolist(), vocab, {"model": model.config._name_or_path, "engine": "transformers"})
