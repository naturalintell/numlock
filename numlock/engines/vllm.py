"""vLLM plugin, for the V2 model runner's logits processor interface.

Installing this package registers it. Then, per request:

    SamplingParams(..., extra_args={"ledger": {"tables": [...], "texts": [...]}})

or over HTTP, "vllm_xargs": {"ledger": "<the same object as a JSON string>"}.
Requests without "ledger" are left alone.
"""
from __future__ import annotations

import json
from typing import Dict, Optional

from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

from ..vocab import Vocab
from .serve import Stream, check


def _request(params) -> Optional[Dict]:
    r = (getattr(params, "extra_args", None) or {}).get("ledger")
    if isinstance(r, str):
        try:
            r = json.loads(r)
        except json.JSONDecodeError as e:
            raise ValueError(f"ledger is not valid JSON: {e}")
    return r


class LedgerLogitsProcessor(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError("Numlock does not support speculative decoding yet")
        self.config, self.req = vllm_config, req_states
        self.vocab: Optional[Vocab] = None
        self.streams: Dict[int, Stream] = {}

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        r = _request(sampling_params)
        if r is not None:
            check(r)

    def _load(self) -> Vocab:
        if self.vocab is None:
            from vllm.tokenizers import cached_tokenizer_from_config
            self.vocab = Vocab(cached_tokenizer_from_config(self.config.model_config))
        return self.vocab

    def add_request(self, req_idx: int, sampling_params) -> bool:
        self.streams.pop(req_idx, None)                 # slots are recycled
        r = _request(sampling_params)
        if r is None:
            return False
        self.streams[req_idx] = Stream(r, self._load())
        return True

    def apply(self, logits, ctx):
        slots = ctx.expanded_idx_mapping.tolist()
        rows = [i for i, s in enumerate(slots) if s in self.streams]
        if not rows:
            return logits
        ends = ctx.pos.tolist()
        for i in rows:
            slot = slots[i]
            start = int(self.req.prompt_len.np[slot])
            tokens = self.req.all_token_ids.gpu
            self.streams[slot].edit(tokens[slot, start: ends[i] + 1].tolist(), logits[i])
        return logits
