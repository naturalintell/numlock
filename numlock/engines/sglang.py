"""SGLang plugin. Start the server with --enable-custom-logit-processor, then per request:

    from numlock.engines.serve import sglang_request
    body = sglang_request(prompt, {"tables": [...], "texts": [...]}, max_new_tokens=300)
    out = requests.post(url + "/generate", json=body).json()
    result = finish(sources, out["output_ids"], vocab)

This package must be installed where the server runs. The client does not need SGLang.
The server accepts only flat values in custom_params, so the sources travel as a JSON string.
"""
from __future__ import annotations

import json
from typing import Dict

from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

from ..vocab import Vocab
from .serve import Stream

_VOCAB: Dict[int, Vocab] = {}
_STREAMS: Dict[str, Stream] = {}


def _vocab(tokenizer) -> Vocab:
    if id(tokenizer) not in _VOCAB:
        _VOCAB[id(tokenizer)] = Vocab(tokenizer)
    return _VOCAB[id(tokenizer)]


class LedgerLogitProcessor(CustomLogitProcessor):
    def __call__(self, logits, custom_param_list=None):
        for row, params in zip(logits, custom_param_list or ()):
            if not params or "ledger" not in params:
                continue
            req = params["__req__"]
            stream = _STREAMS.get(req.rid)
            if stream is None:
                if len(_STREAMS) > 4096:                  # finished requests; a live one is rebuilt from its output
                    _STREAMS.clear()
                sources = params["ledger"]
                stream = _STREAMS[req.rid] = Stream(json.loads(sources) if isinstance(sources, str) else sources,
                                                    _vocab(req.tokenizer))
            stream.edit(req.output_ids, row)
        return logits
