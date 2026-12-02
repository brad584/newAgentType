"""Experiment 5: probe whether token position is decodable from Olmicro's attention keys.

From the design note ("Open test"): if position can be decoded from the keys, then
key similarity already carries temporal context, and retrieval by key inherits
recency and contiguity for free.

Method (no model modification, real weights, real text):
  1. Capture per-head post-QK-norm keys k_t from both attention layers (4, 9) and
     post-conv L2-normalised keys from the GDN layers, over a long text.
  2. Linear probe: ridge regression from k_t (128-d) to normalized position t/T.
     Train on a random 50% of text-A positions (interleaved, full range), test on
     the held-out half of A and on a second, disjoint text B. Report R^2 and
     Spearman correlation. NOTE: interleaved train/test on one text cannot
     separate a position code from slow topic drift; the cross-text R^2 penalises
     a constant offset, so it cannot settle it either (see FINDINGS.md).
  3. Contiguity: correlation between key cosine similarity and -|t_i - t_j| for
     sampled pairs — does key similarity decay with temporal distance?
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

N_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
CHUNK = 2048
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_texts(tokenizer, max_tokens):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
    parts, n = [], 0
    for row in ds:
        t = row["text"].strip()
        if t:
            parts.append(t)
            n += len(t)
        if n > max_tokens * 14:
            break
    full = "\n".join(parts)
    ids = tokenizer(full, return_tensors="pt").input_ids[0]
    return ids[:max_tokens], ids[max_tokens:2 * max_tokens]


def probe(Xtr, ytr, Xte, yte, lam=10.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    ymu, ysd = ytr.mean(), ytr.std() + 1e-12
    Xtr_s, Xte_s = (Xtr - mu) / sd, (Xte - mu) / sd
    ytr_s, yte_s = (ytr - ymu) / ysd, (yte - ymu) / ysd
    d = Xtr_s.shape[1]
    w = np.linalg.solve(Xtr_s.T @ Xtr_s + lam * np.eye(d), Xtr_s.T @ ytr_s)
    pred = Xte_s @ w
    r2 = 1.0 - ((pred - yte_s) ** 2).sum() / ((yte_s - yte_s.mean()) ** 2).sum()
    # spearman
    from scipy.stats import spearmanr
    rho = spearmanr(pred, yte_s).statistic
    return float(r2), float(rho)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch.nn.functional as F

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "eager"

    import importlib
    mm = importlib.import_module(type(model).__module__)
    l2norm = mm.l2norm

    ids_a, ids_b = get_texts(tok, N_TOKENS)
    print(f"text A tokens: {len(ids_a)}  text B tokens: {len(ids_b)}")

    attn_layers, gdn_layers = {}, {}
    for module in model.modules():
        tn = type(module).__name__
        if tn == "OlmicroAttention":
            attn_layers[module.layer_idx] = module
        elif tn == "OlmicroGatedDeltaNet":
            gdn_layers[module.layer_idx] = module

    keys_attn = {}   # layer -> (H, T, d) post-qk-norm keys
    keys_gdn = {}    # layer -> (H, T, dk) post-conv l2-normalised keys

    def attn_hook(idx, mod):
        def hook(m, args, kwargs, output):
            hs = args[0] if args else kwargs.get("hidden_states")
            B, S, _ = hs.shape
            with torch.no_grad():
                k = mod.k_proj(hs).view(B, S, -1, mod.head_dim).transpose(1, 2)
                k = mod.k_norm(k)
                keys_attn.setdefault(idx, []).append(k[0].float().cpu())
        return hook

    def gdn_hook(idx, mod):
        def hook(m, args, kwargs, output):
            hs = args[0] if args else kwargs.get("hidden_states")
            B, S, _ = hs.shape
            with torch.no_grad():
                k = mod.k_proj(hs)
                k, _ = mod.k_conv1d(k, cache=None, use_precomputed=False, output_final_state=False)
                k = k.view(B, S, -1, mod.head_k_dim)
                k = l2norm(k.float(), dim=-1, eps=1e-6)
                keys_gdn.setdefault(idx, []).append(k[0].transpose(0, 1).cpu())  # (H, S, dk)
        return hook

    handles = [mod.register_forward_hook(attn_hook(i, mod), with_kwargs=True) for i, mod in attn_layers.items()]
    handles += [mod.register_forward_hook(gdn_hook(i, mod), with_kwargs=True) for i, mod in gdn_layers.items()]

    with torch.no_grad():
        # full-sequence semantics via the hybrid cache: context accumulates across chunks
        cache = None
        for start in range(0, len(ids_a), CHUNK):
            out = model(ids_a[start:start + CHUNK].unsqueeze(0).to(device),
                        use_cache=True, past_key_values=cache)
            cache = out.past_key_values
        cache = None
        for start in range(0, len(ids_b), CHUNK):
            out = model(ids_b[start:start + CHUNK].unsqueeze(0).to(device),
                        use_cache=True, past_key_values=cache)
            cache = out.past_key_values
    for h in handles:
        h.remove()

    results = {"probe": {}, "contiguity": {}}
    TA, TB = len(ids_a), len(ids_b)

    print("\n=== 1. Linear position probe (ridge, k_t -> t/T) ===")
    print("    train: random 50% of text A positions (full range); test: held-out A half, and full text B")
    rng_split = np.random.default_rng(1)
    perm = rng_split.permutation(TA)
    tr_idx, te_idx = np.sort(perm[: TA // 2]), np.sort(perm[TA // 2:])
    for name, store in (("attn", keys_attn), ("gdn", keys_gdn)):
        for idx in sorted(store):
            K_all = torch.cat(store[idx], dim=1)  # (H, TA+TB, d)
            H, Ttot, d = K_all.shape
            K_A = K_all[:, :TA].numpy()
            K_B = K_all[:, TA:].numpy()
            yA = np.arange(TA, dtype=np.float64) / TA
            yB = np.arange(TB, dtype=np.float64) / TB
            r2_in, rho_in, r2_out = [], [], []
            for h in range(H):
                r2a, rhoa = probe(K_A[h, tr_idx], yA[tr_idx], K_A[h, te_idx], yA[te_idx])
                r2b, _ = probe(K_A[h, tr_idx], yA[tr_idx], K_B[h], yB)
                r2_in.append(r2a); rho_in.append(rhoa); r2_out.append(r2b)
            results["probe"][f"{name}_layer{idx}"] = {
                "r2_within_text_mean": float(np.mean(r2_in)),
                "r2_within_text_per_head": [float(x) for x in r2_in],
                "spearman_within_text_mean": float(np.mean(rho_in)),
                "r2_cross_text_mean": float(np.mean(r2_out)),
                "r2_cross_text_per_head": [float(x) for x in r2_out],
            }
            print(f"  {name} layer {idx}: R^2 within-text = {np.mean(r2_in):.3f} (spearman {np.mean(rho_in):.3f})   "
                  f"R^2 cross-text = {np.mean(r2_out):.3f}   per-head R^2 within: " +
                  " ".join(f"{x:.2f}" for x in r2_in))

    print("\n=== 2. Contiguity: key cosine similarity vs temporal distance (text A, layer samples) ===")
    rng = np.random.default_rng(0)
    for name, store in (("attn", keys_attn), ("gdn", keys_gdn)):
        for idx in sorted(store):
            K_A = torch.cat(store[idx], dim=1)[:, :TA]  # (H, TA, d)
            H = K_A.shape[0]
            Kn = K_A / K_A.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            # sample pairs at controlled distances
            dists = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
            sim_by_dist = {}
            n_pairs = 2000
            for dd in dists:
                if dd >= TA:
                    continue
                i = rng.integers(0, TA - dd, n_pairs)
                j = i + dd
                sims = []
                for h in range(H):
                    s = (Kn[h, i] * Kn[h, j]).sum(-1)
                    sims.append(s)
                s_all = torch.cat(sims).numpy()
                sim_by_dist[int(dd)] = {"mean": float(s_all.mean()), "std": float(s_all.std())}
            results["contiguity"][f"{name}_layer{idx}"] = sim_by_dist
            line = "  ".join(f"d={dd}:{v['mean']:+.3f}" for dd, v in sim_by_dist.items())
            print(f"  {name} layer {idx}: mean key cosine by |dt|:  {line}")

    out = os.path.join(RESULTS, "exp5_position_probe.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
