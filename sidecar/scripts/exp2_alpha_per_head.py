"""Experiment 2: measure the decay gate alpha per GDN layer/head on real text.

This decides:
  - how much of each head's slot log can be collected (dropped) safely,
  - which heads accumulate error (alpha near 1) vs forget fast.

Method: register forward hooks on every OlmicroGatedDeltaNet layer, recompute
    g = -exp(A_log) * softplus(a_proj(x) + dt_bias)      (per token, per v-head)
    alpha = exp(g)
from the layer's own inputs (captured via the hook's args), and accumulate
statistics. Uses the same formula as the modeling code (verified in exp1).

Runs on CPU, bf16 weights upcast to fp32 for the hook math.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

TEXT_SOURCE = sys.argv[1] if len(sys.argv) > 1 else "wikitext"
MAX_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
CHUNK = 1024  # process in chunks to bound memory


def get_text(tokenizer):
    if TEXT_SOURCE == "wikitext":
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
        parts, n = [], 0
        for row in ds:
            t = row["text"].strip()
            if t:
                parts.append(t)
                n += len(t)
            if n > MAX_TOKENS * 6:
                break
        return "\n".join(parts)
    raise ValueError(f"unknown source {TEXT_SOURCE}")


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, dtype=dtype
    ).to(device).eval()
    print(f"device={device} dtype={dtype}")

    text = get_text(tok)
    ids = tok(text, return_tensors="pt").input_ids[0, :MAX_TOKENS]
    print(f"tokens: {len(ids)}")

    # find GDN layers
    gdn_layers = {}
    for i, module in enumerate(model.modules()):
        if "GatedDeltaNet" in type(module).__name__:
            gdn_layers[type(module).__name__ + f"#{i}"] = module
    # map layer_idx attribute -> module
    gdn_by_idx = {m.layer_idx: m for m in gdn_layers.values()}
    print(f"GDN layers: {sorted(gdn_by_idx)}")

    captured = {}  # layer_idx -> list of g tensors (T, n_v_heads)

    def make_hook(layer_idx, module):
        def hook(mod, args, kwargs, output):
            # hidden_states is the first arg (peri-norm already applied by decoder layer)
            hs = args[0] if args else kwargs.get("hidden_states")
            with torch.no_grad():
                g = -mod.A_log.float().exp() * F.softplus(mod.a_proj(hs).float() + mod.dt_bias)
                # g shape: (batch, seq, n_v_heads)
                captured.setdefault(layer_idx, []).append(g[0].cpu().numpy())
        return hook

    handles = []
    for idx, mod in gdn_by_idx.items():
        handles.append(mod.register_forward_hook(make_hook(idx, mod), with_kwargs=True))

    with torch.no_grad():
        for start in range(0, len(ids), CHUNK):
            chunk = ids[start:start + CHUNK].unsqueeze(0).to(device)
            model(chunk, use_cache=False)
            print(f"  processed {min(start + CHUNK, len(ids))}/{len(ids)}", flush=True)

    for h in handles:
        h.remove()

    results = {}
    print("\n=== per-head alpha statistics (over all tokens) ===")
    for idx in sorted(captured):
        g = np.concatenate(captured[idx], axis=0)  # (T, heads)
        alpha = np.exp(g)
        mean_a = alpha.mean(axis=0)
        results[idx] = {
            "n_heads": int(g.shape[1]),
            "mean_alpha_per_head": mean_a.tolist(),
            "min_alpha_per_head": alpha.min(axis=0).tolist(),
            "overall_mean_alpha": float(alpha.mean()),
        }
        # half-life in tokens: log(0.5)/log(mean_alpha)
        hl = np.log(0.5) / np.log(np.clip(mean_a, 1e-12, 1 - 1e-12))
        hl = np.where(np.isfinite(hl), hl, np.inf)
        print(f"layer {idx}: heads={g.shape[1]}  mean alpha per head:")
        for h_i in range(g.shape[1]):
            print(f"    head {h_i:2d}: mean alpha={mean_a[h_i]:.6f}  half-life={hl[h_i]:10.1f} tokens  min alpha={alpha[:, h_i].min():.4f}")

    out = os.path.join(RESULTS, "exp2_alpha_per_head.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
