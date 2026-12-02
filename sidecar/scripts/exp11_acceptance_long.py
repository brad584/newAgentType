"""Experiment 11 (queue #4): acceptance test at 8K and 32K tokens.

At 1,024 tokens (exp4) too many positions had their whole history inside the
read, so top-K looked better than it is. This runs the WHOLE model through the
sidecar at realistic thread lengths, using the design note's chunk-commit
protocol (not a per-token Python loop, which does not scale):

  GDN head, per chunk:  initial_state = store.S  -> model's chunk kernel ->
                        commit final state to S, advance clock G, append the
                        chunk's raw (k, v, alpha, beta) to the slot log.
  Attention head:       append the chunk's (k, v) slots, then exact / top-K
                        causal read of this chunk's queries against all slots.

Both reference and sidecar run as chunked prefill (the model's own hybrid cache
for the reference). Variants:
  exact   : GDN chunk-commit + exact attention read   -> should track reference
  topk    : GDN chunk-commit + top-K(+hot) attention  -> the real drift at scale

Also validates the slot-form claim at length: replaying the committed chunk log
rebuilds S (replay_chunk_log + rebuild_S_from_slots).

Usage: exp11_acceptance_long.py [N_TOKENS] [CHUNK] [K list] [W] [dtype]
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

N_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
CHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
KS = [int(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["256", "512", "1024"])]
HOT_W = int(sys.argv[4]) if len(sys.argv) > 4 else 64
DTYPE = {"fp32": torch.float32, "bf16": torch.bfloat16}[sys.argv[5] if len(sys.argv) > 5 else "bf16"]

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


def logit_metrics(ref, got):
    diff = (got - ref).abs()
    rel = diff.norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-12)
    p_ref, p_got = F.log_softmax(ref, dim=-1), F.log_softmax(got, dim=-1)
    kl = (p_ref.exp() * (p_ref - p_got)).sum(dim=-1)
    cos = F.cosine_similarity(ref, got, dim=-1)
    return {
        "max_abs_logit_diff": float(diff.max()),
        "median_rel_logit_norm_diff": float(rel.median()),
        "top1_agreement": float((ref.argmax(-1) == got.argmax(-1)).float().mean()),
        "mean_kl": float(kl.mean()), "max_kl": float(kl.max()),
        "min_cosine": float(cos.min()),
    }


class MetricAcc:
    """Accumulates logit metrics chunk-by-chunk so full-sequence logits
    (13 GB each at 32K x 100k vocab) are never held in memory."""

    def __init__(self):
        self.max_abs = 0.0
        self.rels = []
        self.top1_match = 0
        self.top1_total = 0
        self.kl_sum = 0.0
        self.kl_max = 0.0
        self.cos_min = 1.0
        self.n = 0

    def update(self, ref: torch.Tensor, got: torch.Tensor):
        diff = (got - ref).abs()
        self.max_abs = max(self.max_abs, float(diff.max()))
        self.rels.append((diff.norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-12)).cpu())
        self.top1_match += int((ref.argmax(-1) == got.argmax(-1)).sum())
        self.top1_total += ref.shape[0]
        p_ref, p_got = F.log_softmax(ref, dim=-1), F.log_softmax(got, dim=-1)
        kl = (p_ref.exp() * (p_ref - p_got)).sum(dim=-1)
        self.kl_sum += float(kl.sum())
        self.kl_max = max(self.kl_max, float(kl.max()))
        self.cos_min = min(self.cos_min, float(F.cosine_similarity(ref, got, dim=-1).min()))
        self.n += ref.shape[0]

    def finish(self):
        rel = torch.cat(self.rels)
        return {
            "max_abs_logit_diff": self.max_abs,
            "median_rel_logit_norm_diff": float(rel.median()),
            "top1_agreement": self.top1_match / self.top1_total,
            "mean_kl": self.kl_sum / self.n,
            "max_kl": self.kl_max,
            "min_cosine": self.cos_min,
        }


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=DTYPE).to(device).eval()
    model.config._attn_implementation = "sdpa"
    mm = importlib.import_module(type(model).__module__)
    l2norm = mm.l2norm

    text = get_text(tok, N_TOKENS)
    ids = tok(text, return_tensors="pt").input_ids[0, :N_TOKENS].to(device)
    T = len(ids)
    print(f"tokens: {T}  chunk: {CHUNK}  dtype: {DTYPE}  Ks: {KS}  W: {HOT_W}")

    gdn_modules, attn_modules = {}, {}
    for module in model.modules():
        tn = type(module).__name__
        if tn == "OlmicroGatedDeltaNet":
            gdn_modules[module.layer_idx] = module
        elif tn == "OlmicroAttention":
            attn_modules[module.layer_idx] = module

    # ---- reference + sidecar are compared chunk-by-chunk below (memory-safe) ----

    def fresh_stores():
        gs = {i: RecurrentStore(m.num_v_heads, m.head_k_dim, m.head_v_dim, device, dtype=torch.float32)
              for i, m in gdn_modules.items()}
        as_ = {i: AttentionStore(m.config.num_attention_heads, m.head_dim, m.head_dim,
                                 device, scaling=m.scaling) for i, m in attn_modules.items()}
        return gs, as_

    # ---- patched GDN: chunk-commit protocol ----
    def make_gdn_forward(mod, store, conv_state):
        def forward(hidden_states, cache_params=None, attention_mask=None, **kwargs):
            B, S, _ = hidden_states.shape
            q = mod.q_proj(hidden_states); k = mod.k_proj(hidden_states); v = mod.v_proj(hidden_states)
            use_pre = conv_state is not None
            q, cq = mod.q_conv1d(q, cache=conv_state[0] if use_pre else None, use_precomputed=use_pre, output_final_state=True)
            k, ck = mod.k_conv1d(k, cache=conv_state[1] if use_pre else None, use_precomputed=use_pre, output_final_state=True)
            v, cv = mod.v_conv1d(v, cache=conv_state[2] if use_pre else None, use_precomputed=use_pre, output_final_state=True)
            forward.new_conv = (cq, ck, cv)
            q = q.view(B, S, -1, mod.head_k_dim); k = k.view(B, S, -1, mod.head_k_dim); v = v.view(B, S, -1, mod.head_v_dim)
            beta = mod.b_proj(hidden_states).sigmoid()
            if mod.allow_neg_eigval:
                beta = beta * 2.0
            g = -mod.A_log.float().exp() * F.softplus(mod.a_proj(hidden_states).float() + mod.dt_bias)
            # model's own chunk kernel, initial_state = the store's S (chunk-commit)
            init = store.S.unsqueeze(0).to(q.dtype) if store.n_tokens > 0 else None
            output, new_state = mod.chunk_gated_delta_rule(
                q, k, v, g=g, beta=beta, initial_state=init,
                output_final_state=True, use_qk_l2norm_in_kernel=True)
            # commit: raw chunk log (post-conv, l2-normalised k as the kernel sees it) + final state
            kl2 = l2norm(k.float(), dim=-1, eps=1e-6)
            store.commit_chunk(kl2[0], v[0].float(), g.exp()[0], beta[0].float(),
                               new_state[0].float())
            gate = mod.g_proj(hidden_states)
            output = output.reshape(-1, mod.head_v_dim); gate = gate.reshape(-1, mod.head_v_dim)
            output = mod.o_norm(output, gate).reshape(B, S, -1)
            return mod.o_proj(output)
        forward.new_conv = None
        return forward

    # ---- patched attention: store slots, exact or top-K causal read ----
    def make_attn_forward(mod, store, mode, K, W):
        def forward(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
            B, S, _ = hidden_states.shape
            q = mod.q_proj(hidden_states).view(B, S, -1, mod.head_dim).transpose(1, 2)
            k = mod.k_proj(hidden_states).view(B, S, -1, mod.head_dim).transpose(1, 2)
            v = mod.v_proj(hidden_states).view(B, S, -1, mod.head_dim).transpose(1, 2)
            q = mod.q_norm(q).float(); k = mod.k_norm(k).float(); v = v.float()
            store.write_chunk(k[0].transpose(0, 1).contiguous(), v[0].transpose(0, 1).contiguous())
            if mode == "exact":
                out = store.read_exact_offset(q[0])
                stats = {}
            else:
                out, p_D, bound = store.read_topk_causal(q[0], K, W)
                stats = {"p_D_mean": float(p_D.mean()), "p_D_max": float(p_D.max()),
                         "bound_max": float(bound.max())}
            forward.stats = stats
            attn_output = out.permute(1, 0, 2).reshape(B, S, -1)
            if hasattr(mod, "attn_gate"):
                attn_output = attn_output * torch.sigmoid(mod.attn_gate(hidden_states).float())
            return mod.o_proj(attn_output.to(mod.o_proj.weight.dtype)), None
        forward.stats = {}
        return forward

    def run_sidecar(mode, K, W):
        """Interleaved: for each chunk, run the unpatched model with its hybrid
        cache (reference) and the patched sidecar model, compare immediately.
        Never holds more than one chunk of logits (~0.8 GB at 32K vocab)."""
        gs, as_ = fresh_stores()
        conv = {i: None for i in gdn_modules}
        orig_gdn, orig_attn = {}, {}
        for i, mod in gdn_modules.items():
            orig_gdn[i] = mod.forward
        for i, mod in attn_modules.items():
            orig_attn[i] = mod.forward
        agg = MetricAcc()
        agg_stats = {i: [] for i in attn_modules}
        cache = None
        try:
            for s in range(0, T, CHUNK):
                chunk = ids[s:s + CHUNK].unsqueeze(0)
                # reference: unpatched model, hybrid cache.  (Modules may still be
                # patched from the previous chunk's sidecar run — restore first.)
                for i, mod in gdn_modules.items():
                    mod.forward = orig_gdn[i]
                for i, mod in attn_modules.items():
                    mod.forward = orig_attn[i]
                with torch.no_grad():
                    ref_out = model(chunk, use_cache=True, past_key_values=cache)
                    cache = ref_out.past_key_values
                    ref_chunk = ref_out.logits[0].float()
                # sidecar: patch modules for this chunk
                attn_fwd = {}
                for i, mod in gdn_modules.items():
                    f = make_gdn_forward(mod, gs[i], conv[i])
                    mod.forward = types.MethodType(lambda self, *a, _f=f, **kw: _f(*a, **kw), mod)
                    mod._cur_fwd = f
                for i, mod in attn_modules.items():
                    f = make_attn_forward(mod, as_[i], mode, K, W)
                    attn_fwd[i] = f
                    mod.forward = types.MethodType(lambda self, *a, _f=f, **kw: _f(*a, **kw), mod)
                with torch.no_grad():
                    side_out = model(chunk, use_cache=False)
                    got_chunk = side_out.logits[0].float()
                agg.update(ref_chunk, got_chunk)
                del ref_chunk, got_chunk, ref_out, side_out
                for i, mod in gdn_modules.items():
                    conv[i] = mod._cur_fwd.new_conv
                for i in attn_modules:
                    if attn_fwd[i].stats:
                        agg_stats[i].append(attn_fwd[i].stats)
                print(f"  chunk {s + CHUNK}/{T} done", flush=True)
        finally:
            for i, mod in gdn_modules.items():
                mod.forward = orig_gdn[i]
            for i, mod in attn_modules.items():
                mod.forward = orig_attn[i]
        # slot-form validation at length: replay chunk log -> rebuild S
        rebuild = {}
        for i, store in gs.items():
            S_replay = store.replay_chunk_log()
            S_rb = store.rebuild_S_from_slots()
            rebuild[i] = {"replay_vs_committed": float((S_replay - store.S).norm() / store.S.norm()),
                          "slotform_vs_replay": float((S_rb - S_replay).norm() / S_replay.norm())}
        return agg.finish(), agg_stats, rebuild

    results = {"n_tokens": T, "chunk": CHUNK, "dtype": str(DTYPE), "hot_W": HOT_W}

    print("\n=== exact sidecar (chunk-commit GDN + exact attention) ===")
    m, _, rebuild = run_sidecar("exact", None, HOT_W)
    results["exact"] = {"logit_metrics": m, "slot_rebuild": rebuild}
    for k_, v_ in m.items():
        print(f"  {k_}: {v_:.6g}")
    print("  slot-form rebuild (replay chunk log vs committed S, and slot-form vs replay):")
    for i, r in rebuild.items():
        print(f"    GDN L{i}: replay_vs_committed={r['replay_vs_committed']:.2e}  slotform_vs_replay={r['slotform_vs_replay']:.2e}")

    print(f"\n=== top-K attention (hot W={HOT_W}) at length ===")
    for K in KS:
        m, stats, _ = run_sidecar("topk", K, HOT_W)
        results[f"topk_K{K}"] = {"logit_metrics": m, "attn_stats": stats}
        print(f"  K={K}: top1={m['top1_agreement']:.4f}  mean_kl={m['mean_kl']:.3e}  "
              f"max_kl={m['max_kl']:.3e}  max_abs_diff={m['max_abs_logit_diff']:.3e}  min_cos={m['min_cosine']:.6f}")
        for i, sts in stats.items():
            if sts:
                pdm = np.mean([s["p_D_mean"] for s in sts]); pdx = np.max([s["p_D_max"] for s in sts])
                print(f"      attn L{i}: p_D mean={pdm:.3e} max={pdx:.3e}")
        torch.cuda.empty_cache()

    out = os.path.join(RESULTS, f"exp11_acceptance_{T}.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
