"""G0 follow-up: compact cache-layout measurement on Qwen3.5-0.8B WSP.

Prints ONLY shapes/dtypes/keys (no tensor reprs) so the result JSON stays small.
Answers the open questions from q0_probe:
  - conv_states channel count C and dtype
  - recurrent_states shape and dtype
  - where full-attention K/V lives on DynamicLayer (.keys/.values) and its shape
  - rope config attribute names (rope_theta was None in config top level)
"""
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = os.path.expanduser("~/sidecar/models/Qwen3.5-0.8B-weight-space-programming")
OUT = os.path.expanduser("~/sidecar/results/q0b_cache_probe.json")

res = {}

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                             attn_implementation="eager")
model.to("cuda")
model.eval()
res["load_seconds"] = round(time.time() - t0, 2)

cfg = model.config
# rope params location
res["has_rope_theta"] = hasattr(cfg, "rope_theta")
for attr in ("rope_parameters", "rope_scaling", "text_config"):
    if hasattr(cfg, attr):
        v = getattr(cfg, attr)
        if isinstance(v, dict):
            res[f"cfg.{attr}"] = {k: (str(type(x)) if not isinstance(x, (int, float, str, list, bool)) else x)
                                  for k, x in v.items()}
        elif attr == "text_config":
            res["text_config.rope_theta"] = getattr(v, "rope_theta", None)
            res["text_config.partial_rotary_factor"] = getattr(v, "partial_rotary_factor", None)
        else:
            res[f"cfg.{attr}"] = str(v)

text = ("The user's favorite color is teal. The user works at Brightloop Inc. "
        "The user's dog is named Comet. The user's birthday is March 14. "
        "Please remember these facts about the user.")
ids = tok(text, return_tensors="pt").to("cuda")
res["n_tokens"] = int(ids["input_ids"].shape[1])

with torch.no_grad():
    out = model(**ids, use_cache=True)
logits = out.logits
res["logits_shape"] = list(logits.shape)
res["logits_finite"] = bool(torch.isfinite(logits).all())

cache = out.past_key_values
res["cache_class"] = type(cache).__name__
res["n_cache_layers"] = len(cache.layers)

layers = {}
for i, layer in enumerate(cache.layers):
    d = {"type": type(layer).__name__}
    for attr in ("keys", "values", "key_cache", "value_cache", "conv_states", "recurrent_states"):
        v = getattr(layer, attr, None)
        if v is None:
            continue
        if isinstance(v, torch.Tensor):
            d[attr] = {"shape": list(v.shape), "dtype": str(v.dtype)}
        elif isinstance(v, dict):
            d[attr] = {str(k): {"shape": list(t.shape), "dtype": str(t.dtype)}
                       for k, t in v.items() if isinstance(t, torch.Tensor)}
        else:
            d[attr] = type(v).__name__
    layers[str(i)] = d
res["cache_layers"] = layers

# rotary instance check
rm = model.model.language_model.rotary_emb if hasattr(model.model, "language_model") else model.model.rotary_emb
res["rotary_class"] = type(rm).__name__
pos = torch.arange(res["n_tokens"], device="cuda").view(1, -1).unsqueeze(0).expand(3, -1, -1)
with torch.no_grad():
    cos, sin = rm(torch.zeros(1, res["n_tokens"], 256, device="cuda", dtype=torch.bfloat16), pos)
res["rope_cos_shape"] = list(cos.shape)
res["rope_sin_shape"] = list(sin.shape)

# second forward with cache: verify incremental decode path works and shapes grow
with torch.no_grad():
    nxt = logits[:, -1:, :].argmax(-1)
    out2 = model(input_ids=nxt, past_key_values=cache, use_cache=True)
cache2 = out2.past_key_values
grow = {}
for i in (3, 19):
    lay = cache2.layers[i]
    grow[f"layer{i}.keys"] = list(lay.keys.shape)
    grow[f"layer{i}.values"] = list(lay.values.shape)
for i in (0, 22):
    lay = cache2.layers[i]
    grow[f"layer{i}.recurrent"] = {str(k): list(t.shape) for k, t in lay.recurrent_states.items()}
    grow[f"layer{i}.conv"] = {str(k): list(t.shape) for k, t in lay.conv_states.items()}
res["decode_step_cache"] = grow

with open(OUT, "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
