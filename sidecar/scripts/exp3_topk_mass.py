"""Experiment 3: measure the left-out softmax mass p_D vs top-K, per attention head.

This sets K and the size of the hot tier for the sidecar's attention read.
Bound from the design note: ||o - o_hat|| <= 2 * p_D * V.

Method: run the unmodified model on real text (full-sequence forward, no cache).
Hook each OlmicroAttention layer, recompute the per-head-normalized q and k from
the layer input (same math as the forward: q_proj/k_proj -> view -> q_norm/k_norm),
then for sampled query positions compute the causal softmax and the mass left out
by a top-K read, per head.
"""
import json
import os
import sys

import numpy as np
import torch

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

N_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
N_QUERIES = int(sys.argv[2]) if len(sys.argv) > 2 else 512   # sampled query positions (from the end)
KS = (8, 16, 32, 64, 128, 256)
QBLOCK = 128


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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=dtype).to(device).eval()
    model.config._attn_implementation = "eager"

    text = get_text(tok, N_TOKENS)
    ids = tok(text, return_tensors="pt").input_ids[0, :N_TOKENS]
    T = len(ids)
    print(f"tokens: {T}")

    attn_layers = {}
    for module in model.modules():
        if type(module).__name__ == "OlmicroAttention":
            attn_layers[module.layer_idx] = module
    print(f"attention layers: {sorted(attn_layers)}")

    captured = {}

    def make_hook(layer_idx, mod):
        def hook(m, args, kwargs, output):
            hs = args[0] if args else kwargs.get("hidden_states")
            with torch.no_grad():
                B, S, _ = hs.shape
                q = mod.q_proj(hs).view(B, S, -1, mod.head_dim).transpose(1, 2)
                k = mod.k_proj(hs).view(B, S, -1, mod.head_dim).transpose(1, 2)
                q = mod.q_norm(q)
                k = mod.k_norm(k)
                captured[layer_idx] = (q[0].float(), k[0].float())  # (heads, T, d)
        return hook

    handles = [mod.register_forward_hook(make_hook(idx, mod), with_kwargs=True)
               for idx, mod in attn_layers.items()]

    with torch.no_grad():
        model(ids.unsqueeze(0).to(device), use_cache=False)
    for h in handles:
        h.remove()

    # query positions: last N_QUERIES tokens
    qpos = np.arange(max(0, T - N_QUERIES), T)
    scale = 1.0 / np.sqrt(attn_layers[sorted(attn_layers)[0]].head_dim)

    results = {}
    for idx in sorted(captured):
        q_all, k_all = captured[idx]  # (H, T, d) on device
        H, _, d = q_all.shape
        # per-head, per-K left-out mass (vectorized over heads)
        mass = {K: np.zeros((H, len(qpos)), dtype=np.float64) for K in KS}
        for qi, t in enumerate(qpos):
            n_avail = t + 1
            # (H, n_avail) logits for all heads at once
            logits = torch.einsum("hd,hnd->hn", q_all[:, t, :].double(), k_all[:, :n_avail, :].double()) * scale
            m = logits.max(dim=1, keepdim=True).values
            e = torch.exp(logits - m)
            Z = e.sum(dim=1)
            for K in KS:
                if n_avail <= K:
                    mass[K][:, qi] = 0.0
                else:
                    topk = torch.topk(e, K, dim=1).values.sum(dim=1)
                    mass[K][:, qi] = (1.0 - topk / Z).cpu().numpy()
        results[idx] = {}
        print(f"\n=== attention layer {idx}: left-out softmax mass p_D (median over {len(qpos)} queries) ===")
        for K in KS:
            per_head_med = np.median(mass[K], axis=1)
            results[idx][K] = {
                "median_per_head": per_head_med.tolist(),
                "p95_per_head": np.percentile(mass[K], 95, axis=1).tolist(),
                "max_per_head": mass[K].max(axis=1).tolist(),
            }
            print(f"  K={K:4d}: median p_D per head = " + " ".join(f"{v:.2e}" for v in per_head_med))
            print(f"           p95    p_D per head = " + " ".join(f"{v:.2e}" for v in results[idx][K]["p95_per_head"]))

    out = os.path.join(RESULTS, "exp3_topk_mass.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
