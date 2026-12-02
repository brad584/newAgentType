"""Experiment 12 (queue #5): rebuild error against thread length in 32-bit floats.

Question: the slot-form rebuild of S had relative error ~2e-05 at 1,024 tokens
(exp4, fp32) and grew to 1e-3..6e-02 by 32K in the bf16 chunk run (exp11). Does
the error grow with length in clean fp32, and if so, should the sidecar hold S
in 64-bit?

Method:
  1. Run Olmicro 275M in fp32 over 64K wikitext tokens (chunked prefill with
     the hybrid cache). Hook every GDN layer and capture its input hidden
     states; offline, compute the exact per-token stream the kernel sees:
     post-conv k (L2-normalised), post-conv v, beta = 2*sigmoid(b_proj),
     alpha = exp(-exp(A_log)*softplus(a_proj + dt_bias)).
  2. Replay the exact token-level recurrence once per dtype (fp32, fp64), all 8
     layers batched into 64 heads. At each length checkpoint (1K..64K):
       - rebuild S from the slot log (the note's slot form)
       - rebuild relative error, per layer
       - fp32-vs-fp64 state drift (fp32's error against the fp64 ground truth)
       - read error: S32 q vs S64 q on fixed random unit queries
  3. If the fp32 error grows ~linearly, extrapolate to agent-scale threads.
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
CHECKPOINTS = [1024, 2048, 4096, 8192, 16384, 32768, 65536]
N_QUERIES = 128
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


def l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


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
    layer_ids = sorted(gdn_modules)
    print(f"GDN layers: {layer_ids}", flush=True)

    hidden = {i: [] for i in layer_ids}

    def make_hook(idx):
        def hook(mod, args, kwargs, output):
            hs = args[0] if args else kwargs.get("hidden_states")
            hidden[idx].append(hs[0].detach())
        return hook

    handles = [mod.register_forward_hook(make_hook(i), with_kwargs=True)
               for i, mod in gdn_modules.items()]
    cache = None
    with torch.no_grad():
        for s in range(0, T, CHUNK):
            out = model(ids[s:s + CHUNK].unsqueeze(0), use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            print(f"  captured {min(s + CHUNK, T)}/{T}", flush=True)
    for h in handles:
        h.remove()
    del cache, out
    torch.cuda.empty_cache()

    # ---- exact per-token input stream, full-sequence causal conv offline ----
    LH = len(layer_ids) * gdn_modules[layer_ids[0]].num_v_heads
    dk = gdn_modules[layer_ids[0]].head_k_dim
    dv = gdn_modules[layer_ids[0]].head_v_dim
    K_all = torch.empty(T, LH, dk, device=device)
    V_all = torch.empty(T, LH, dv, device=device)
    ALPHA = torch.empty(T, LH, device=device)
    BETA = torch.empty(T, LH, device=device)
    with torch.no_grad():
        for li, idx in enumerate(layer_ids):
            mod = gdn_modules[idx]
            hs = torch.cat(hidden[idx], dim=0)  # (T, hidden)
            H = mod.num_v_heads
            k = mod.k_proj(hs).unsqueeze(0)
            k, _ = mod.k_conv1d(k, cache=None, use_precomputed=False, output_final_state=False)
            k = l2norm(k.view(T, H, dk).float(), dim=-1, eps=1e-6)
            v = mod.v_proj(hs).unsqueeze(0)
            v, _ = mod.v_conv1d(v, cache=None, use_precomputed=False, output_final_state=False)
            v = v.view(T, H, dv).float()
            beta = mod.b_proj(hs).sigmoid().float()
            if mod.allow_neg_eigval:
                beta = beta * 2.0
            g = -mod.A_log.float().exp() * F.softplus(mod.a_proj(hs).float() + mod.dt_bias)
            sl = slice(li * H, (li + 1) * H)
            K_all[:, sl] = k
            V_all[:, sl] = v
            ALPHA[:, sl] = g.exp()
            BETA[:, sl] = beta
            print(f"  stream ready for layer {idx}", flush=True)
    del hidden
    torch.cuda.empty_cache()

    rng = np.random.default_rng(0)
    Q = torch.from_numpy(rng.standard_normal((LH, N_QUERIES, dk))).to(device)
    Q = Q / Q.norm(dim=-1, keepdim=True)

    cp_set = {c for c in CHECKPOINTS if c <= T}

    def replay(dtype):
        """Token-level exact recurrence in `dtype`; returns checkpoint records and
        S snapshots at each checkpoint."""
        K_buf = torch.empty(LH, T, dk, device=device, dtype=dtype)
        U_buf = torch.empty(LH, T, dv, device=device, dtype=dtype)
        G_buf = torch.empty(LH, T, device=device, dtype=dtype)
        S = torch.zeros(LH, dk, dv, device=device, dtype=dtype)
        G = torch.zeros(LH, device=device, dtype=dtype)
        snaps = {}
        records = {}
        for t in range(T):
            k = K_all[t].to(dtype)
            v = V_all[t].to(dtype)
            alpha = ALPHA[t].to(dtype)
            beta = BETA[t].to(dtype)
            S = S * alpha[:, None, None]
            kv_mem = torch.einsum("hdv,hd->hv", S, k)
            u = beta[:, None] * (v - kv_mem)
            S = S + torch.einsum("hd,hv->hdv", k, u)
            G = G + torch.log(alpha)
            K_buf[:, t] = k
            U_buf[:, t] = u
            G_buf[:, t] = G
            tt = t + 1
            if tt in cp_set or tt == T:
                w = torch.exp(G[:, None] - G_buf[:, :tt])
                S_rb = torch.einsum("ht,htd,htv->hdv", w, K_buf[:, :tt], U_buf[:, :tt])
                per_layer = []
                for li in range(len(layer_ids)):
                    sl = slice(li * 8, (li + 1) * 8)
                    per_layer.append(float((S[sl] - S_rb[sl]).norm() / S[sl].norm()))
                records[tt] = {
                    "rebuild_rel_err": float((S - S_rb).norm() / S.norm()),
                    "rebuild_rel_err_per_layer": per_layer,
                }
                snaps[tt] = S.clone()
                print(f"    [{str(dtype)[-4:]}] t={tt}: rebuild rel err = {records[tt]['rebuild_rel_err']:.3e}", flush=True)
        del K_buf, U_buf, G_buf
        torch.cuda.empty_cache()
        return records, snaps

    print("=== fp32 replay ===", flush=True)
    rec32, snap32 = replay(torch.float32)
    print("=== fp64 replay ===", flush=True)
    rec64, snap64 = replay(torch.float64)

    results = {"total_tokens": T, "checkpoints": {}}
    for tt in sorted(rec32):
        if tt not in cp_set:
            continue
        S32, S64 = snap32[tt], snap64[tt]
        drift = float((S32.double() - S64).norm() / S64.norm())
        drift_layers = []
        read_rel = []
        for li in range(len(layer_ids)):
            sl = slice(li * 8, (li + 1) * 8)
            drift_layers.append(float((S32[sl].double() - S64[sl]).norm() / S64[sl].norm()))
            r32 = torch.einsum("hdv,hqd->hqv", S32[sl].double(), Q[sl])
            r64 = torch.einsum("hdv,hqd->hqv", S64[sl], Q[sl])
            rel = (r32 - r64).norm(dim=-1) / r64.norm(dim=-1).clamp(min=1e-30)
            read_rel.append(rel)
        read_rel = torch.cat(read_rel)
        results["checkpoints"][tt] = {
            "rebuild_rel_err_fp32": rec32[tt]["rebuild_rel_err"],
            "rebuild_rel_err_fp64": rec64[tt]["rebuild_rel_err"],
            "rebuild_rel_err_fp32_per_layer": rec32[tt]["rebuild_rel_err_per_layer"],
            "state_drift_fp32_vs_fp64": drift,
            "state_drift_per_layer": drift_layers,
            "read_rel_err_fp32_median": float(read_rel.median()),
            "read_rel_err_fp32_max": float(read_rel.max()),
        }
        print(f"t={tt}: rebuild fp32={rec32[tt]['rebuild_rel_err']:.3e} fp64={rec64[tt]['rebuild_rel_err']:.3e}  "
              f"drift={drift:.3e}  read err med={float(read_rel.median()):.3e} max={float(read_rel.max()):.3e}",
              flush=True)

    out = os.path.join(RESULTS, "exp12_rebuild_vs_length.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
