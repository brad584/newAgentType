"""Experiment 1: confirm Olmicro's exact gate form from the shipped modeling code.

Reads the model repo's modeling file (trust_remote_code) and prints the lines that
define beta (erase/write strengths) and g (decay), plus the recurrence itself.
Also loads the config and prints the relevant flags.
"""
import inspect
import json
import os
import sys

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))

from transformers import AutoConfig

cfg = AutoConfig.from_pretrained(MODEL_DIR, trust_remote_code=True)
print("=== config ===")
for k in sorted(vars(cfg)):
    if any(s in k for s in ("linear", "layer_types", "allow_neg", "num_hidden", "head", "attention")):
        v = getattr(cfg, k)
        if k == "layer_types" and isinstance(v, list):
            v = f"{len(v)} layers: {v[:6]}... (pattern 4x linear + 1x full)"
        print(f"  {k} = {v}")

from transformers import AutoModelForCausalLM

# Build on meta device: we only need the code, not the weights, for this experiment.
import torch
with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

gdn_cls = None
attn_cls = None
for module in model.modules():
    name = type(module).__name__
    if "GatedDeltaNet" in name and gdn_cls is None:
        gdn_cls = type(module)
    if name.endswith("Attention") and "Delta" not in name and attn_cls is None and hasattr(module, "q_proj"):
        attn_cls = type(module)

print("\n=== GatedDeltaNet class:", gdn_cls.__name__, "===")
src = inspect.getsource(gdn_cls.forward)
print(src)

print("\n=== gate-form facts extracted ===")
for line in src.splitlines():
    ls = line.strip()
    if any(s in ls for s in ("beta", "A_log", "softplus", "allow_neg", "l2norm", "sigmoid")):
        print("  ", ls)
