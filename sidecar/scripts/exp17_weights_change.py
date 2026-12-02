"""Experiment 17 (queue #9): the weights-change path — log replay, measured.

The note's open question: when the model's weights change (new checkpoint),
either (a) replay the raw slot log through the new weights to rebuild the
sidecar, or (b) train a reader on the new model. This measures (a)'s cost.

Key insight: the sidecar's slot log stores RAW per-token inputs — the hidden
states entering each layer (plus conv states). Replay = re-run the new model's
projections/gates over the stored hidden states and rebuild S per layer. No
training needed. The question is how far the reads drift.

Design (Olmicro 275M, two real weight sets: main = final long-context
checkpoint, and an intermediate stage checkpoint downloaded from the model
repo's branches):
  1. Run model A over a thread; store each GDN layer's input hidden states
     (the raw log) and the attention layers' (k, v) slots.
  2. Build model A's sidecar state (S per GDN layer, slots per attention layer).
  3. Replay the SAME raw log through model B's weights (per-layer: B's conv,
     projections, gates over A's stored hidden states) -> S_B, slots_B.
  4. Measure:
     - recurrent read drift: cos(S_A q, S_B q) and relative error on random
       unit queries, per layer
     - attention slot drift: cos(k_A, k_B) per slot, and the top-K read output
       drift on the same queries
     - end-to-end proxy: with model B's weights, compare logits of (B + B's own
       fresh pass) vs (B + replayed-from-A state) on a continuation request.
       This is the real acceptance question: after a weights change, does the
       replayed thread still behave like a natively-run thread?

Usage: exp17_weights_change.py [revision_B] [N_TOKENS]
"""
import importlib
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
MODEL_B_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base-B"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

REVISION_B = sys.argv[1] if len(sys.argv) > 1 else "stage3-step0020000"
N_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
CHUNK = 1024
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


def load_model(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True,
                                                 dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "eager"
    return tok, model


def index_modules(model):
    gdn, attn = {}, {}
    for module in model.modules():
        tn = type(module).__name__
        if tn == "OlmicroGatedDeltaNet":
            gdn[module.layer_idx] = module
        elif tn == "OlmicroAttention":
            attn[module.layer_idx] = module
    return gdn, attn


def capture_hidden(model, ids):
    """Run model A; capture each decoder layer's INPUT hidden states (the raw log
    the sidecar would store) plus the final logits."""
    gdn, attn = index_modules(model)
    hidden = {}

    def make_hook(name):
        def hook(mod, args, kwargs, output):
            hs = args[0] if args else kwargs.get("hidden_states")
            hidden.setdefault(name, []).append(hs[0].detach())
        return hook

    handles = []
    # hook the decoder layers by enumeration: the mixer's input is already
    # post-input_layernorm, but replay must apply the NEW weights' norm, so
    # capture the decoder layer's raw input instead.
    for i, module in enumerate(model.model.layers):
        handles.append(module.register_forward_hook(make_hook(f"dec{i}"), with_kwargs=True))
    logits = []
    cache = None
    with torch.no_grad():
        for s in range(0, len(ids), CHUNK):
            out = model(ids[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            logits.append(out.logits[0].float().cpu())
    for h in handles:
        h.remove()
    return {k: torch.cat(v, dim=0) for k, v in hidden.items()}, torch.cat(logits)


def replay_gdn(model, hidden, layer_idx, dec_idx):
    """Rebuild one GDN layer's state from stored decoder-layer input hidden states
    using THIS model's weights. Returns S (H, dk, dv), and per-token k/v/alpha/beta."""
    gdn, _ = index_modules(model)
    mod = gdn[layer_idx]
    dec = model.model.layers[dec_idx]
    hs_full = hidden[f"dec{dec_idx}"].unsqueeze(0)  # (1, T, hidden)
    T = hs_full.shape[1]
    with torch.no_grad():
        hs = dec.input_layernorm(hs_full)
        q = mod.q_proj(hs); k = mod.k_proj(hs); v = mod.v_proj(hs)
        q, _ = mod.q_conv1d(q, cache=None, use_precomputed=False, output_final_state=False)
        k, _ = mod.k_conv1d(k, cache=None, use_precomputed=False, output_final_state=False)
        v, _ = mod.v_conv1d(v, cache=None, use_precomputed=False, output_final_state=False)
        k = k.view(1, T, -1, mod.head_k_dim)
        v = v.view(1, T, -1, mod.head_v_dim)
        kl2 = l2norm(k.float(), dim=-1, eps=1e-6)
        beta = mod.b_proj(hs).sigmoid().float()
        if mod.allow_neg_eigval:
            beta = beta * 2.0
        g = -mod.A_log.float().exp() * F.softplus(mod.a_proj(hs).float() + mod.dt_bias)
        alpha = g.exp()
        # exact token-level recurrence
        H, dk, dv = mod.num_v_heads, mod.head_k_dim, mod.head_v_dim
        S = torch.zeros(H, dk, dv, device=device)
        for t in range(T):
            kk = kl2[0, t]; vv = v[0, t].float(); aa = alpha[0, t]; bb = beta[0, t]
            S = S * aa[:, None, None]
            kv_mem = torch.einsum("hdv,hd->hv", S, kk)
            u = bb[:, None] * (vv - kv_mem)
            S = S + torch.einsum("hd,hv->hdv", kk, u)
    return S, kl2[0], v[0].float(), alpha[0], beta[0]


def replay_attn(model, hidden, layer_idx, dec_idx):
    """Rebuild one attention layer's (k, v) slots from stored hidden states."""
    _, attn = index_modules(model)
    mod = attn[layer_idx]
    dec = model.model.layers[dec_idx]
    hs_full = hidden[f"dec{dec_idx}"].unsqueeze(0)
    with torch.no_grad():
        hs = dec.input_layernorm(hs_full)
        k = mod.k_proj(hs).view(1, hs.shape[1], -1, mod.head_dim).transpose(1, 2)
        v = mod.v_proj(hs).view(1, hs.shape[1], -1, mod.head_dim).transpose(1, 2)
        k = mod.k_norm(k).float()[0]   # (H, T, d)
        v = v.float()[0]
    return k, v


def main():
    if not os.path.exists(MODEL_B_DIR):
        print(f"downloading revision {REVISION_B} as model B ...")
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id="allenai/olmicro-275m-base", revision=REVISION_B,
                          local_dir=MODEL_B_DIR, max_workers=4)

    tok_a, model_a = load_model(MODEL_DIR)
    text = get_text(tok_a, N_TOKENS)
    ids = tok_a(text, return_tensors="pt").input_ids[0, :N_TOKENS].to(device)
    T = len(ids)
    print(f"tokens: {T}  model B revision: {REVISION_B}", flush=True)

    # layer map: decoder layer i hosts GDN or attention at the same index
    gdn_a, attn_a = index_modules(model_a)
    dec_of_gdn = {i: i for i in gdn_a}      # decoder layer idx == mixer layer idx
    dec_of_attn = {i: i for i in attn_a}

    print("capturing raw log with model A ...", flush=True)
    hidden, _ = capture_hidden(model_a, ids)

    tok_b, model_b = load_model(MODEL_B_DIR)

    rng = np.random.default_rng(0)
    results = {"revision_B": REVISION_B, "n_tokens": T, "gdn": {}, "attn": {}}

    print("\n=== GDN layers: replayed state vs native state ===", flush=True)
    for li in sorted(gdn_a):
        S_a, k_a, v_a, al_a, be_a = replay_gdn(model_a, hidden, li, dec_of_gdn[li])
        S_b, k_b, v_b, al_b, be_b = replay_gdn(model_b, hidden, li, dec_of_gdn[li])
        H, dk, dv = S_a.shape
        Q = torch.from_numpy(rng.standard_normal((H, 128, dk))).to(device).float()
        Q = Q / Q.norm(dim=-1, keepdim=True)
        r_a = torch.einsum("hdv,hqd->hqv", S_a, Q)
        r_b = torch.einsum("hdv,hqd->hqv", S_b, Q)
        cos = F.cosine_similarity(r_a, r_b, dim=-1)
        rel = (r_a - r_b).norm(dim=-1) / r_a.norm(dim=-1).clamp(min=1e-12)
        # input drift: how different are the keys/gates themselves
        kcos = F.cosine_similarity(k_a, k_b, dim=-1).mean().item()
        results["gdn"][li] = {
            "read_cos_mean": float(cos.mean()), "read_cos_min": float(cos.min()),
            "read_rel_err_median": float(rel.median()), "read_rel_err_p95": float(rel.quantile(0.95)),
            "key_cos_mean": kcos,
            "state_rel_diff": float((S_a - S_b).norm() / S_a.norm()),
        }
        print(f"  L{li}: state rel diff={results['gdn'][li]['state_rel_diff']:.3e}  "
              f"read cos mean={results['gdn'][li]['read_cos_mean']:.4f} min={results['gdn'][li]['read_cos_min']:.4f}  "
              f"read rel err med={results['gdn'][li]['read_rel_err_median']:.3e}  key cos={kcos:.4f}", flush=True)
        del S_a, S_b, r_a, r_b
        torch.cuda.empty_cache()

    print("\n=== attention layers: replayed slots vs native slots ===", flush=True)
    for li in sorted(attn_a):
        k_a, v_a = replay_attn(model_a, hidden, li, dec_of_attn[li])
        k_b, v_b = replay_attn(model_b, hidden, li, dec_of_attn[li])
        kcos = F.cosine_similarity(k_a, k_b, dim=-1)
        vcos = F.cosine_similarity(v_a, v_b, dim=-1)
        # top-K read drift on the last 128 queries with model A's queries... use k_a as queries proxy
        results["attn"][li] = {
            "key_cos_mean": float(kcos.mean()), "key_cos_min": float(kcos.min()),
            "value_cos_mean": float(vcos.mean()),
        }
        print(f"  L{li}: key cos mean={results['attn'][li]['key_cos_mean']:.4f} "
              f"min={results['attn'][li]['key_cos_min']:.4f}  value cos={results['attn'][li]['value_cos_mean']:.4f}", flush=True)

    out = os.path.join(RESULTS, "exp17_weights_change.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
