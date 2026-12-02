"""Experiment 10 (queue #2): tail summary end-to-end — logits, not just read error.

Exp7 measured the tail summary's OUTPUT error on captured keys/values. This runs
the WHOLE model through the sidecar with top-K + tail-summary attention reads and
compares end-to-end logits against the unmodified single-pass reference, at
K = 64, 128, 256 (and 512 for continuity with exp4), hot tier W = 64.

Variants per K:
  - topk        : top-K + hot tier only (exp4's variant C)
  - topk_tail   : top-K + hot tier + truncated-Gaussian tail summary (engine)

Reference: fp32 model, repo torch GDN kernel, eager attention. GDN layers run
through the exact slot recurrence (exp4-verified); only the attention read varies.

Runs on asus (GB10). Usage: exp10_tail_endtoend.py [N_TOKENS] [K list] [W]
"""
import importlib
import json
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from engine import AttentionStore, RecurrentStore

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

N_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
KS = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["64", "128", "256", "512"])]
HOT_W = int(sys.argv[3]) if len(sys.argv) > 3 else 64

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


def logit_metrics(ref: torch.Tensor, got: torch.Tensor) -> dict:
    diff = (got - ref).abs()
    rel = diff.norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-12)
    top1_ref, top1_got = ref.argmax(dim=-1), got.argmax(dim=-1)
    p_ref, p_got = F.log_softmax(ref, dim=-1), F.log_softmax(got, dim=-1)
    kl = (p_ref.exp() * (p_ref - p_got)).sum(dim=-1)
    cos = F.cosine_similarity(ref, got, dim=-1)
    return {
        "max_abs_logit_diff": float(diff.max()),
        "median_rel_logit_norm_diff": float(rel.median()),
        "top1_agreement": float((top1_ref == top1_got).float().mean()),
        "mean_kl": float(kl.mean()),
        "max_kl": float(kl.max()),
        "min_cosine": float(cos.min()),
    }


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "eager"

    mm = importlib.import_module(type(model).__module__)
    l2norm = mm.l2norm

    text = get_text(tok, N_TOKENS)
    ids = tok(text, return_tensors="pt").input_ids[0, :N_TOKENS].unsqueeze(0).to(device)
    T = ids.shape[1]
    print(f"tokens: {T}  device: {device}  Ks: {KS}  W: {HOT_W}")

    gdn_modules, attn_modules = {}, {}
    for module in model.modules():
        tn = type(module).__name__
        if tn == "OlmicroGatedDeltaNet":
            gdn_modules[module.layer_idx] = module
            module.chunk_gated_delta_rule = mm.torch_chunk_gated_delta_rule
            module.recurrent_gated_delta_rule = mm.torch_recurrent_gated_delta_rule
        elif tn == "OlmicroAttention":
            attn_modules[module.layer_idx] = module

    with torch.no_grad():
        ref_logits = model(ids, use_cache=False).logits[0].float().cpu()
    print("reference forward done")

    def fresh_stores():
        gs = {idx: RecurrentStore(m.num_v_heads, m.head_k_dim, m.head_v_dim, device)
              for idx, m in gdn_modules.items()}
        as_ = {idx: AttentionStore(m.config.num_attention_heads, m.head_dim, m.head_dim,
                                   device, scaling=m.scaling)
               for idx, m in attn_modules.items()}
        return gs, as_

    def make_gdn_forward(mod, store):
        def forward(hidden_states, cache_params=None, attention_mask=None, **kwargs):
            B, S, _ = hidden_states.shape
            q = mod.q_proj(hidden_states)
            k = mod.k_proj(hidden_states)
            v = mod.v_proj(hidden_states)
            q, _ = mod.q_conv1d(q, cache=None, use_precomputed=False, output_final_state=False)
            k, _ = mod.k_conv1d(k, cache=None, use_precomputed=False, output_final_state=False)
            v, _ = mod.v_conv1d(v, cache=None, use_precomputed=False, output_final_state=False)
            q = q.view(B, S, -1, mod.head_k_dim)
            k = k.view(B, S, -1, mod.head_k_dim)
            v = v.view(B, S, -1, mod.head_v_dim)
            q = l2norm(q.float(), dim=-1, eps=1e-6) * (1.0 / (mod.head_k_dim ** 0.5))
            k = l2norm(k.float(), dim=-1, eps=1e-6)
            beta = mod.b_proj(hidden_states).sigmoid().float()
            if mod.allow_neg_eigval:
                beta = beta * 2.0
            g = -mod.A_log.float().exp() * F.softplus(mod.a_proj(hidden_states).float() + mod.dt_bias)
            alpha = g.exp()
            outs = []
            for t in range(S):
                store.write(k[0, t], v[0, t].float(), alpha[0, t], beta[0, t])
                outs.append(store.read(q[0, t]))
            output = torch.stack(outs, dim=0).unsqueeze(0)
            gate = mod.g_proj(hidden_states)
            output = output.reshape(-1, mod.head_v_dim)
            gate = gate.reshape(-1, mod.head_v_dim)
            output = mod.o_norm(output, gate)
            output = output.reshape(B, S, -1)
            return mod.o_proj(output)
        return forward

    def make_attn_forward(mod, store, use_tail, K, W):
        def forward(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
            B, S, _ = hidden_states.shape
            q = mod.q_proj(hidden_states).view(B, S, -1, mod.head_dim).transpose(1, 2)
            k = mod.k_proj(hidden_states).view(B, S, -1, mod.head_dim).transpose(1, 2)
            v = mod.v_proj(hidden_states).view(B, S, -1, mod.head_dim).transpose(1, 2)
            q = mod.q_norm(q).float()
            k = mod.k_norm(k).float()
            v = v.float()
            for t in range(S):
                store.write(k[0, :, t], v[0, :, t])
            if use_tail:
                out, p_D, bound = store.read_topk_tail_causal(q[0], K, W)
            else:
                out, p_D, bound = store.read_topk_causal(q[0], K, W)
            stats = {"p_D_mean": float(p_D.mean()), "p_D_max": float(p_D.max()),
                     "bound_max": float(bound.max())}
            attn_output = out.permute(1, 0, 2).reshape(B, S, -1)
            if hasattr(mod, "attn_gate"):
                gate = torch.sigmoid(mod.attn_gate(hidden_states).float())
                attn_output = attn_output * gate
            attn_output = attn_output.to(mod.o_proj.weight.dtype)
            return (mod.o_proj(attn_output), None), stats
        return forward

    def run_sidecar(use_tail, K, W):
        gs, as_ = fresh_stores()
        stats = {"attn": {}}
        orig_gdn, orig_attn = {}, {}
        for idx, mod in gdn_modules.items():
            orig_gdn[idx] = mod.forward
            gdn_fwd = make_gdn_forward(mod, gs[idx])
            mod.forward = types.MethodType(lambda self, *a, _f=gdn_fwd, **kw: _f(*a, **kw), mod)
        for idx, mod in attn_modules.items():
            orig_attn[idx] = mod.forward
            wrapped = make_attn_forward(mod, as_[idx], use_tail, K, W)
            def bound_forward(self, *a, _w=wrapped, _idx=idx, **kw):
                out, st = _w(*a, **kw)
                stats["attn"][_idx] = st
                return out
            mod.forward = types.MethodType(bound_forward, mod)
        try:
            with torch.no_grad():
                logits = model(ids, use_cache=False).logits[0].float().cpu()
        finally:
            for idx, mod in gdn_modules.items():
                mod.forward = orig_gdn[idx]
            for idx, mod in attn_modules.items():
                mod.forward = orig_attn[idx]
        return logits, stats

    results = {"n_tokens": T, "hot_W": HOT_W}
    print(f"\n=== end-to-end logits: top-K vs top-K + tail summary (W={HOT_W}) ===")
    for K in KS:
        for use_tail in (False, True):
            name = f"K{K}_{'tail' if use_tail else 'topk'}"
            logits, stats = run_sidecar(use_tail, K, HOT_W)
            m = logit_metrics(ref_logits, logits)
            results[name] = {"logit_metrics": m, "attn_stats": stats["attn"]}
            print(f"  {name:12s}: top1={m['top1_agreement']:.4f}  mean_kl={m['mean_kl']:.3e}  "
                  f"max_kl={m['max_kl']:.3e}  max_abs_diff={m['max_abs_logit_diff']:.3e}  "
                  f"min_cos={m['min_cosine']:.6f}")
            for idx, st in stats["attn"].items():
                print(f"      attn L{idx}: p_D mean={st['p_D_mean']:.3e} max={st['p_D_max']:.3e}")

    out = os.path.join(RESULTS, "exp10_tail_endtoend.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
