"""Test the review's tail-summary read on REAL Olmicro attention data (GPU, fp32).

The review proposes: for a top-K attention read, approximate the left-out tail
with a truncated-Gaussian summary from four fixed-size running means per head
(k_bar, v_bar, C = mean k k^T, M = mean v k^T):

    mu = q.k_bar,  sigma^2 = q.C.q - mu^2,  kappa = M.q - mu.v_bar
    z = (c - mu - sigma^2)/sigma          (c = K-th largest logit)
    Z_D = N e^{mu+sigma^2/2} Phi(z)
    n_D = N e^{mu+sigma^2/2} [ v_bar Phi(z) + kappa (Phi(z) - phi(z)/sigma) ]
    o_hat = (sum_kept e^{s_i} v_i + n_D) / (sum_kept e^{s_i} + Z_D)

The review's error table is synthetic (Gaussian logits by construction — the
favourable case). This measures it on real captured keys/values from attention
layers 4 and 9 of olmicro-275m-base over wikitext, against the exact causal
softmax read, for four read variants:
    top-K only | top-K + tail | hot(W)+top-K | hot(W)+top-K + tail
Reports median/mean/p95 relative output error per layer per K.
"""
import json
import math
import os
import sys

import numpy as np
import torch

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

N_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
N_QUERIES = int(sys.argv[2]) if len(sys.argv) > 2 else 128
CHUNK = 2048
KS = (64, 128, 256, 512)
HOT_W = 64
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
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "eager"

    text = get_text(tok, N_TOKENS)
    ids = tok(text, return_tensors="pt").input_ids[0, :N_TOKENS]
    T = len(ids)
    print(f"tokens: {T}  queries: {N_QUERIES}")

    attn_layers = {}
    for module in model.modules():
        if type(module).__name__ == "OlmicroAttention":
            attn_layers[module.layer_idx] = module

    captured = {}

    def make_hook(idx, mod):
        def hook(m, args, kwargs, output):
            hs = args[0] if args else kwargs.get("hidden_states")
            B, S, _ = hs.shape
            with torch.no_grad():
                q = mod.q_proj(hs).view(B, S, -1, mod.head_dim).transpose(1, 2)
                k = mod.k_proj(hs).view(B, S, -1, mod.head_dim).transpose(1, 2)
                v = mod.v_proj(hs).view(B, S, -1, mod.head_dim).transpose(1, 2)
                q = mod.q_norm(q).float()
                k = mod.k_norm(k).float()
                # keep only the last chunk's q (queries), but full k/v need whole seq.
                captured.setdefault(idx, {"q": [], "k": [], "v": []})
                captured[idx]["q"].append(q[0])
                captured[idx]["k"].append(k[0])
                captured[idx]["v"].append(v[0].float())
        return hook

    handles = [mod.register_forward_hook(make_hook(i, mod), with_kwargs=True) for i, mod in attn_layers.items()]
    cache = None
    with torch.no_grad():
        for start in range(0, T, CHUNK):
            out = model(ids[start:start + CHUNK].unsqueeze(0).to(device), use_cache=True, past_key_values=cache)
            cache = out.past_key_values
    for h in handles:
        h.remove()
    del cache
    torch.cuda.empty_cache()

    for idx in captured:
        for key in ("q", "k", "v"):
            captured[idx][key] = torch.cat(captured[idx][key], dim=1)  # (H, T, d)

    scaling = 1.0 / math.sqrt(128)
    results = {}
    qpos = np.linspace(T - N_QUERIES, T - 1, N_QUERIES).astype(int)

    for idx in sorted(captured):
        Q, Kn, Vn = captured[idx]["q"], captured[idx]["k"], captured[idx]["v"]
        H, _, d = Q.shape
        print(f"\n=== attention layer {idx} ({H} heads, real keys/values) ===")
        layer_res = {}
        for K in KS:
            errs = {"topk_only": [], "topk_tail": [], "topk_tail_all": [],
                    "hot_topk": [], "hot_topk_tail": [], "hot_topk_tail_all": []}
            for t in qpos:
                n_avail = int(t) + 1
                if n_avail <= K + HOT_W:
                    continue
                q = Q[:, t] * scaling                                    # (H, d)
                Ksl = Kn[:, :n_avail]                                    # (H, n, d)
                Vsl = Vn[:, :n_avail]
                logits = torch.einsum("hd,hnd->hn", q, Ksl)              # (H, n) fp32
                order = torch.argsort(logits, dim=-1, descending=True)
                top_idx = order[:, :K]
                c = torch.gather(logits, 1, top_idx[:, -1:])             # (H,1)
                hot_idx = torch.arange(max(0, n_avail - HOT_W), n_avail, device=device).expand(H, -1)

                m = logits.max(dim=-1, keepdim=True).values
                e_all = torch.exp(logits - m)
                o_exact = torch.einsum("hn,hnd->hd", e_all / e_all.sum(-1, keepdim=True), Vsl)
                negvar_counts = {}

                def make_keep(with_hot):
                    keep = torch.zeros(H, n_avail, dtype=torch.bool, device=device)
                    keep.scatter_(1, top_idx, True)
                    if with_hot:
                        keep.scatter_(1, hot_idx, True)
                    return keep

                def read(keep, with_tail, stats_over_all=False):
                    kf = keep.float()
                    e_k = e_all * kf
                    den = e_k.sum(dim=-1, keepdim=True)
                    num = torch.einsum("hn,hnd->hd", e_k, Vsl)
                    if not with_tail:
                        return num / den, 0
                    # fp64 for the tail summary: fp32 cancellation makes var negative
                    # and exp(mu + var/2 - m) overflows fp32 (the NaN source).
                    q64 = q.double()
                    K64 = Ksl.double()
                    V64 = Vsl.double()
                    if stats_over_all:
                        # the review's fixed-size proposal: running means over ALL N slots
                        w = torch.ones(H, n_avail, device=device, dtype=torch.float64)
                        N_D = torch.full((H, 1), float(n_avail), device=device, dtype=torch.float64)
                    else:
                        # oracle variant: stats over the actual left-out tail only
                        w = (~keep).double()
                        N_D = w.sum(dim=-1, keepdim=True)                # (H,1)
                    k_bar = torch.einsum("hn,hnd->hd", w, K64) / N_D
                    v_bar = torch.einsum("hn,hnd->hd", w, V64) / N_D
                    C = torch.einsum("hn,hni,hnj->hij", w, K64, K64) / N_D[:, :, None]
                    M = torch.einsum("hn,hni,hnj->hij", w, V64, K64) / N_D[:, :, None]
                    mu = (q64 * k_bar).sum(-1, keepdim=True)             # (H,1)
                    var_raw = torch.einsum("hd,hij,hj->h", q64, C, q64)[:, None] - mu * mu
                    n_negvar = int((var_raw < 0).sum())
                    var = var_raw.clamp(min=1e-12)
                    sigma = var.sqrt()
                    kappa = torch.einsum("hij,hj->hi", M, q64) - mu * v_bar
                    z = (c.double() - mu - var) / sigma
                    Phi_z = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
                    phi_z = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
                    # clamp the exponent: the Gaussian moment e^{mu+var/2} can exceed
                    # every actual tail logit when the fit is poor; cap at the
                    # trivial bound N_D * e^{c - m} (all tail logits <= c).
                    expo = (mu + var / 2 - m.double()).clamp(max=60.0)
                    pref = N_D * torch.exp(expo)
                    Z_D = pref * Phi_z
                    n_D = pref * (v_bar * Phi_z + kappa * (Phi_z - phi_z / sigma))
                    o = (num.double() + n_D) / (den.double() + Z_D)
                    return o.float(), n_negvar

                ne = o_exact.norm(dim=-1)
                for name, keep, tail_on, all_stats in (
                    ("topk_only", make_keep(False), False, False),
                    ("topk_tail", make_keep(False), True, False),
                    ("topk_tail_all", make_keep(False), True, True),
                    ("hot_topk", make_keep(True), False, False),
                    ("hot_topk_tail", make_keep(True), True, False),
                    ("hot_topk_tail_all", make_keep(True), True, True),
                ):
                    o, n_neg = read(keep, tail_on, all_stats)
                    negvar_counts[name] = negvar_counts.get(name, 0) + n_neg
                    rel = ((o - o_exact).norm(dim=-1) / ne).cpu().numpy()
                    errs[name].append(rel)

            layer_res[K] = {}
            print(f"  K={K:4d} (n={len(errs['topk_only']) * H} head-positions):")
            for name in errs:
                a = np.concatenate(errs[name])
                layer_res[K][name] = {"median": float(np.median(a)), "mean": float(a.mean()),
                                      "p95": float(np.percentile(a, 95)), "n": int(a.size),
                                      "negvar_events": negvar_counts.get(name, 0)}
                nv = f"  negvar={negvar_counts.get(name, 0)}" if negvar_counts.get(name, 0) else ""
                print(f"    {name:15s} rel err: median={np.median(a):.4f} mean={a.mean():.4f} p95={np.percentile(a, 95):.4f}{nv}")
        results[idx] = layer_res
        del Q, Kn, Vn
        torch.cuda.empty_cache()

    out = os.path.join(RESULTS, "exp7_tail_summary.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
