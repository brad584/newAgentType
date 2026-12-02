"""Experiment 4: the acceptance test — run the whole model through the sidecar.

Compares the logits of the unmodified Olmicro against the same model with every
memory operation routed through the sidecar engine:

  A. GDN layers, exact slot recurrence  -> should match the reference to fp32 noise.
     Also validates the design note's central claim ON REAL WEIGHTS:
     S rebuilt from the slot log == S from the recurrence (relative error).
  B. Attention layers, exact causal softmax read from the slot store -> fp32 noise.
  C. Attention layers, top-K read (+ hot tier W) for several K -> bounded drift,
     with the measured left-out mass p_D and the note's analytic bound.

Reference: model in fp32 with the repo's own torch_chunk_gated_delta_rule kernel
(the unmodified model's semantics, minus bf16/Triton kernel noise) and eager attention.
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

N_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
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
    """ref/got: (T, vocab) fp32."""
    diff = (got - ref).abs()
    ref_norm = ref.norm(dim=-1)
    rel = diff.norm(dim=-1) / ref_norm.clamp(min=1e-12)
    top1_ref = ref.argmax(dim=-1)
    top1_got = got.argmax(dim=-1)
    p_ref = F.log_softmax(ref, dim=-1)
    p_got = F.log_softmax(got, dim=-1)
    kl = (p_ref.exp() * (p_ref - p_got)).sum(dim=-1)
    cos = F.cosine_similarity(ref, got, dim=-1)
    return {
        "max_abs_logit_diff": float(diff.max()),
        "mean_abs_logit_diff": float(diff.mean()),
        "median_rel_logit_norm_diff": float(rel.median()),
        "max_rel_logit_norm_diff": float(rel.max()),
        "top1_agreement": float((top1_ref == top1_got).float().mean()),
        "mean_kl_ref_to_got": float(kl.mean()),
        "max_kl_ref_to_got": float(kl.max()),
        "min_cosine": float(cos.min()),
    }


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "eager"

    mm = importlib.import_module(type(model).__module__)  # modeling_olmicro (remote code)
    l2norm = mm.l2norm

    text = get_text(tok, N_TOKENS)
    ids = tok(text, return_tensors="pt").input_ids[0, :N_TOKENS].unsqueeze(0).to(device)
    T = ids.shape[1]
    print(f"tokens: {T}  device: {device}")

    # ---- reference: unmodified semantics, fp32 torch kernel, eager attention ----
    gdn_modules, attn_modules = {}, {}
    for module in model.modules():
        tn = type(module).__name__
        if tn == "OlmicroGatedDeltaNet":
            gdn_modules[module.layer_idx] = module
            # force the repo's pure-torch fp32 kernel (same maths as the Triton path)
            module.chunk_gated_delta_rule = mm.torch_chunk_gated_delta_rule
            module.recurrent_gated_delta_rule = mm.torch_recurrent_gated_delta_rule
        elif tn == "OlmicroAttention":
            attn_modules[module.layer_idx] = module

    with torch.no_grad():
        ref_logits = model(ids, use_cache=False).logits[0].float().cpu()
    print("reference forward done")

    # ---- sidecar stores ----
    def fresh_stores():
        gdn_cfg = next(iter(gdn_modules.values()))
        attn_cfg = next(iter(attn_modules.values()))
        gs = {
            idx: RecurrentStore(m.num_v_heads, m.head_k_dim, m.head_v_dim, device)
            for idx, m in gdn_modules.items()
        }
        as_ = {
            idx: AttentionStore(
                attn_modules[idx].config.num_attention_heads,
                attn_modules[idx].head_dim,
                attn_modules[idx].head_dim,
                device,
                scaling=attn_modules[idx].scaling,
            )
            for idx in attn_modules
        }
        return gs, as_

    # ---- patched GDN forward: exact slot recurrence through the sidecar ----
    def make_gdn_forward(mod, store):
        def forward(hidden_states, cache_params=None, attention_mask=None, **kwargs):
            B, S, _ = hidden_states.shape
            assert B == 1
            q = mod.q_proj(hidden_states)
            k = mod.k_proj(hidden_states)
            v = mod.v_proj(hidden_states)
            q, _ = mod.q_conv1d(q, cache=None, use_precomputed=False, output_final_state=False)
            k, _ = mod.k_conv1d(k, cache=None, use_precomputed=False, output_final_state=False)
            v, _ = mod.v_conv1d(v, cache=None, use_precomputed=False, output_final_state=False)
            q = q.view(B, S, -1, mod.head_k_dim)
            k = k.view(B, S, -1, mod.head_k_dim)
            v = v.view(B, S, -1, mod.head_v_dim)
            # in-kernel l2norm + query scale, applied here explicitly
            q = l2norm(q.float(), dim=-1, eps=1e-6) * (1.0 / (mod.head_k_dim ** 0.5))
            k = l2norm(k.float(), dim=-1, eps=1e-6)
            beta = mod.b_proj(hidden_states).sigmoid().float()
            if mod.allow_neg_eigval:
                beta = beta * 2.0
            g = -mod.A_log.float().exp() * F.softplus(mod.a_proj(hidden_states).float() + mod.dt_bias)
            alpha = g.exp()  # (B, S, H)
            outs = []
            for t in range(S):
                store.write(k[0, t], v[0, t].float(), alpha[0, t], beta[0, t])
                outs.append(store.read(q[0, t]))
            output = torch.stack(outs, dim=0).unsqueeze(0)  # (1, S, H, dv)
            gate = mod.g_proj(hidden_states)
            output = output.reshape(-1, mod.head_v_dim)
            gate = gate.reshape(-1, mod.head_v_dim)
            output = mod.o_norm(output, gate)
            output = output.reshape(B, S, -1)
            return mod.o_proj(output)
        return forward

    # ---- patched attention forward: reads through the sidecar store ----
    def make_attn_forward(mod, store, mode, K, W):
        def forward(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
            B, S, _ = hidden_states.shape
            assert B == 1
            q = mod.q_proj(hidden_states).view(B, S, -1, mod.head_dim).transpose(1, 2)
            k = mod.k_proj(hidden_states).view(B, S, -1, mod.head_dim).transpose(1, 2)
            v = mod.v_proj(hidden_states).view(B, S, -1, mod.head_dim).transpose(1, 2)
            q = mod.q_norm(q).float()
            k = mod.k_norm(k).float()
            v = v.float()
            for t in range(S):
                store.write(k[0, :, t], v[0, :, t])
            stats = {}
            if mode == "exact":
                out = store.read_exact_causal(q[0])  # (H, S, dv)
            else:
                out, p_D, bound = store.read_topk_causal(q[0], K, W)
                stats["p_D_mean"] = float(p_D.mean())
                stats["p_D_max"] = float(p_D.max())
                stats["bound_max"] = float(bound.max())
            attn_output = out.permute(1, 0, 2).reshape(B, S, -1)  # (B, S, H*dv)
            if hasattr(mod, "attn_gate"):
                gate = torch.sigmoid(mod.attn_gate(hidden_states).float())
                attn_output = attn_output * gate
            attn_output = attn_output.to(mod.o_proj.weight.dtype)
            return (mod.o_proj(attn_output), None), stats
        return forward

    def run_sidecar(gdn_mode="exact", attn_mode="exact", K=None, W=0):
        gs, as_ = fresh_stores()
        stats = {"attn": {}}
        orig_gdn, orig_attn = {}, {}
        for idx, mod in gdn_modules.items():
            orig_gdn[idx] = mod.forward
            gdn_fwd = make_gdn_forward(mod, gs[idx])
            mod.forward = types.MethodType(lambda self, *a, _f=gdn_fwd, **kw: _f(*a, **kw), mod)
        for idx, mod in attn_modules.items():
            orig_attn[idx] = mod.forward
            wrapped = make_attn_forward(mod, as_[idx], attn_mode, K, W)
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
        # slot-form validation on real weights: S vs rebuild from the slot log
        rebuild = {}
        for idx, store in gs.items():
            S_rb = store.rebuild_S_from_slots()
            rel = (store.S - S_rb).norm() / store.S.norm()
            rebuild[idx] = float(rel)
        return logits, stats, rebuild, gs, as_

    results = {}

    print("\n=== A+B. exact sidecar (slot recurrence + exact attention read) ===")
    logits, stats, rebuild, gs, as_ = run_sidecar("exact", "exact")
    m = logit_metrics(ref_logits, logits)
    results["exact"] = {"logit_metrics": m, "slot_rebuild_rel_err_per_gdn_layer": rebuild}
    for k_, v_ in m.items():
        print(f"  {k_}: {v_:.6g}")
    print("  slot-form rebuild rel. error per GDN layer (design-note claim, real weights):")
    for idx, rel in rebuild.items():
        print(f"    layer {idx}: {rel:.3e}")

    print(f"\n=== C. top-K attention reads (hot tier W={HOT_W}) ===")
    for K in KS:
        logits, stats, _, _, _ = run_sidecar("exact", "topk", K, HOT_W)
        m = logit_metrics(ref_logits, logits)
        results[f"topk_K{K}_W{HOT_W}"] = {"logit_metrics": m, "attn_stats": stats["attn"]}
        print(f"  K={K}: top1_agreement={m['top1_agreement']:.4f}  mean_kl={m['mean_kl_ref_to_got']:.3e}  "
              f"max_abs_logit_diff={m['max_abs_logit_diff']:.3e}  min_cos={m['min_cosine']:.6f}")
        for idx, st in stats["attn"].items():
            if st:
                print(f"      attn layer {idx}: p_D mean={st['p_D_mean']:.3e} max={st['p_D_max']:.3e}  bound_max={st['bound_max']:.3e}")

    out = os.path.join(RESULTS, "exp4_acceptance.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
