"""A model with random weights writes noise, so every number it leaves behind is there because of the decoder."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from numlock import verify
from numlock.engines import hf, serve

REQUEST = {"tables": [{"table": [["", "2025", "2024"], ["Revenue", "$4,213", "$3,987"], ["Net income", "$512", "$455"]],
                       "caption": "(in millions)"}]}


@pytest.mark.parametrize("seed", range(3))
def test_generate_with_a_random_model(vocab, seed):
    tok = vocab.tokenizer
    torch.manual_seed(seed)
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=4096,
                                   eos_token_id=tok.eos_token_id)
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    r = hf.generate(model, tok, REQUEST, "Summarise.", max_new_tokens=120, do_sample=True)
    led, _ = serve.ledger_from(REQUEST)
    assert verify(r.receipt, led.docs)["ok"], verify(r.receipt, led.docs)["errors"]
