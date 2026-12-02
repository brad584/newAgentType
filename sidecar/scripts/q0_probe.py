"""G0 gate: Qwen3.5-0.8B WSP loads, generates, and its cache layout is measured.

Run on asus only. Nothing assumed: every architecture fact is printed from the
loaded model, not from config docs.
"""
import json
import os
import sys
import time

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

MODEL = os.path.expanduser("~/sidecar/models/Qwen3.5-0.8B-weight-space-programming")
OUT = os.path.expanduser("~/sidecar/results/q0_probe.json")

report = {}

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    MODEL, dtype=torch.bfloat16,
    attn_implementation="eager").to("cuda")
model.eval()
report["load_seconds"] = round(time.time() - t0, 1)

# ---- measured architecture facts -------------------------------------------
cfg = model.config
tc = getattr(cfg, "text_config", cfg)
report["class"] = type(model).__name__
report["layer_types"] = list(tc.layer_types)
report["attn_layers"] = [i for i, t in enumerate(tc.layer_types) if t == "full_attention"]
report["linear_layers"] = [i for i, t in enumerate(tc.layer_types) if t == "linear_attention"]
report["num_hidden_layers"] = tc.num_hidden_layers
report["hidden_size"] = tc.hidden_size
report["num_attention_heads"] = tc.num_attention_heads
report["num_key_value_heads"] = tc.num_key_value_heads
report["head_dim"] = getattr(tc, "head_dim", None)
report["partial_rotary_factor"] = getattr(tc, "partial_rotary_factor", None)
report["rope_theta"] = getattr(tc, "rope_theta", None)
report["linear_num_value_heads"] = getattr(tc, "linear_num_value_heads", None)
report["linear_key_head_dim"] = getattr(tc, "linear_key_head_dim", None)
report["linear_value_head_dim"] = getattr(tc, "linear_value_head_dim", None)
report["linear_conv_kernel_dim"] = getattr(tc, "linear_conv_kernel_dim", None)
report["tie_word_embeddings"] = tc.tie_word_embeddings
report["vocab_size"] = tc.vocab_size

# module types per layer (verify which mixer each layer really has)
mixers = {}
for i, layer in enumerate(model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers):
    kinds = [n for n in ("self_attn", "linear_attn") if hasattr(layer, n)]
    mixers[i] = kinds
report["mixers"] = mixers

# ---- prefill + cache layout -------------------------------------------------
text = ("The capital of France is Paris. Marie Curie won the Nobel Prize in "
        "Physics in 1903. The user's favorite color is teal and their dog is "
        "named Biscuit. Water boils at 100 degrees Celsius at sea level. "
        "Shakespeare wrote Hamlet around 1600. The mitochondrion is the "
        "powerhouse of the cell. Ada Lovelace wrote the first algorithm "
        "intended for a machine. The user works as a civil engineer in Lyon. "
        "Biscuit is afraid of vacuum cleaners.")
ids = tok(text, return_tensors="pt").to("cuda")
n_tokens = ids.input_ids.shape[1]
report["n_tokens"] = n_tokens

with torch.no_grad():
    t1 = time.time()
    out = model(**ids, use_cache=True, output_logits=False)
    cache = out.past_key_values
report["prefill_seconds"] = round(time.time() - t1, 2)

report["cache_class"] = type(cache).__name__
layers_info = {}


def _describe(v):
    if isinstance(v, torch.Tensor):
        return tuple(v.shape) + (str(v.dtype),)
    if isinstance(v, (list, tuple)):
        return [_describe(t) for t in v]
    return repr(v)


for i, layer in enumerate(cache.layers):
    d = {"type": type(layer).__name__}
    for attr in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
        v = getattr(layer, attr, None)
        if v is not None and len(v) > 0:
            d[attr] = _describe(v)
    layers_info[i] = d
report["cache_layers"] = layers_info

# logits shape + last-token logits sanity
logits = out.logits
report["logits_shape"] = tuple(logits.shape)
report["logits_finite"] = bool(torch.isfinite(logits).all())
report["last_token_argmax"] = int(logits[0, -1].argmax())
report["last_token_decoded"] = tok.decode([int(logits[0, -1].argmax())])

# ---- mean loss / ppl on the same text ---------------------------------------
with torch.no_grad():
    out2 = model(**ids, labels=ids.input_ids, use_cache=False)
report["loss"] = float(out2.loss)
report["ppl"] = float(torch.exp(out2.loss))

# ---- greedy generation -------------------------------------------------------
with torch.no_grad():
    t2 = time.time()
    gen = model.generate(**ids, max_new_tokens=32, do_sample=False,
                         use_cache=True)
report["gen_seconds"] = round(time.time() - t2, 2)
report["generated"] = tok.decode(gen[0][n_tokens:], skip_special_tokens=True)

# ---- RoPE position embeddings probe ------------------------------------------
# what shape does the rotary module produce for 2D text position_ids?
try:
    rotary = model.model.language_model.rotary_emb if hasattr(model.model.language_model, "rotary_emb") else model.model.rotary_emb
    pos = torch.arange(n_tokens, device="cuda").view(1, -1)
    dummy = torch.zeros(1, n_tokens, tc.hidden_size, device="cuda", dtype=torch.bfloat16)
    cos, sin = rotary(dummy, pos)
    report["rope_cos_shape"] = tuple(cos.shape)
    report["rope_sin_shape"] = tuple(sin.shape)
except Exception as e:  # noqa: BLE001
    report["rope_probe_error"] = repr(e)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(report, fh, indent=2)
print(json.dumps(report, indent=2))
print("WROTE", OUT)
