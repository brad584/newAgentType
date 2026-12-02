"""Experiment 13 (queue #6): alpha on ONE continuous thread.

Exp2 measured alpha in eight cold-start chunks with no state carried between
them, and saved only the arithmetic mean and the minimum. The review's corrected
reading: describe a head by the mean of log alpha and the count of flushes
(tokens where alpha drops sharply), because a flush also clears accumulated error.

This run carries the hybrid cache across chunks (one continuous 65,536-token
thread) and records, per GDN head:
  - mean alpha, mean log alpha (the right average for the decay clock)
  - flush count: tokens with alpha < 0.5 (and < 0.1), i.e. near-complete resets
  - the effective half-life implied by mean log alpha
  - per-head collectability: fraction of the log below weight 1e-3 at the end
    (using the actual accumulated clock, not the mean-alpha approximation)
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

TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 65536
CHUNK = 2048
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_text(tokenizer, max_tokens):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
    parts, n = [], 0
    for row in ds:
        t = row["text"].strip()
        if t:
            parts.append(t)
            n += len(t)
        if n > max_tokens * 6:
            break
    return "\n".join(parts)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True,
                                                 dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "sdpa"

    text = get_text(tok, TOTAL)
    ids = tok(text, return_tensors="pt").input_ids[0, :TOTAL].to(device)
    T = len(ids)
    print(f"tokens: {T}", flush=True)

    gdn_modules = {}
    for module in model.modules():
        if type(module).__name__ == "OlmicroGatedDeltaNet":
            gdn_modules[module.layer_idx] = module

    # accumulate per-head log-alpha sums and flush counts without storing the stream
    stats = {i: {"logsum": None, "flush05": None, "flush01": None,
                 "sum": None, "min": None, "n": 0} for i in gdn_modules}

    def make_hook(idx, mod):
        def hook(m, args, kwargs, output):
            hs = args[0] if args else kwargs.get("hidden_states")
            with torch.no_grad():
                g = -mod.A_log.float().exp() * F.softplus(mod.a_proj(hs).float() + mod.dt_bias)
                alpha = g.exp()[0]  # (S, H)
                st = stats[idx]
                if st["logsum"] is None:
                    H = alpha.shape[1]
                    st["logsum"] = torch.zeros(H, device=device, dtype=torch.float64)
                    st["flush05"] = torch.zeros(H, device=device)
                    st["flush01"] = torch.zeros(H, device=device)
                    st["sum"] = torch.zeros(H, device=device, dtype=torch.float64)
                    st["min"] = torch.ones(H, device=device)
                st["logsum"] += g[0].double().sum(dim=0)
                st["sum"] += alpha.double().sum(dim=0)
                st["flush05"] += (alpha < 0.5).sum(dim=0)
                st["flush01"] += (alpha < 0.1).sum(dim=0)
                st["min"] = torch.minimum(st["min"], alpha.min(dim=0).values)
                st["n"] += alpha.shape[0]
        return hook

    handles = [mod.register_forward_hook(make_hook(i, mod), with_kwargs=True)
               for i, mod in gdn_modules.items()]
    cache = None
    with torch.no_grad():
        for s in range(0, T, CHUNK):
            out = model(ids[s:s + CHUNK].unsqueeze(0), use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            print(f"  {min(s + CHUNK, T)}/{T}", flush=True)
    for h in handles:
        h.remove()

    results = {"total_tokens": T, "layers": {}}
    print("\n=== per-head alpha on one continuous thread ===")
    for idx in sorted(stats):
        st = stats[idx]
        n = st["n"]
        mean_log = (st["logsum"] / n).cpu().numpy()
        mean_a = (st["sum"] / n).cpu().numpy()
        min_a = st["min"].cpu().numpy()
        f05 = st["flush05"].cpu().numpy()
        f01 = st["flush01"].cpu().numpy()
        # effective half-life from the mean LOG alpha (the decay clock's true rate)
        hl = np.log(0.5) / np.clip(mean_log, -1e9, -1e-12)
        hl = np.where(np.isfinite(hl), hl, np.inf)
        # collectability at weight threshold 1e-3 using the actual clock:
        # a slot written at the start has weight exp(sum log alpha) = exp(n * mean_log)
        total_forget = n * mean_log
        frac_collectable = np.clip(total_forget / np.log(1e-3), 0.0, 1.0)
        results["layers"][idx] = {
            "mean_alpha_per_head": mean_a.tolist(),
            "mean_log_alpha_per_head": mean_log.tolist(),
            "min_alpha_per_head": min_a.tolist(),
            "flush_count_alpha_lt_0.5": f05.tolist(),
            "flush_count_alpha_lt_0.1": f01.tolist(),
            "half_life_tokens_from_mean_log": hl.tolist(),
            "fraction_of_log_collectable_at_1e-3": frac_collectable.tolist(),
        }
        print(f"layer {idx}:")
        for h in range(len(mean_a)):
            print(f"  h{h}: mean_a={mean_a[h]:.5f} mean_log={mean_log[h]:+.5f} "
                  f"hl={hl[h]:9.0f}  flush(<0.5)={int(f05[h]):6d} ({f05[h]/n:.1%})  "
                  f"flush(<0.1)={int(f01[h]):6d}  collectable={frac_collectable[h]:.3f}")

    out = os.path.join(RESULTS, "exp13_alpha_continuous.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
