"""Experiment 8: latest-request-only acceptance test (the design's central claim).

Splits one sequence into several requests. Between requests, ALL sidecar state is
saved to disk and reloaded:
  - per GDN layer: the slot log, materialised S, decay clock G, and the three
    conv1d states (q/k/v) — the note's "extra per-thread state"
  - per attention layer: the full slot log (k, v)

Each request runs the model with patched layer forwards that read/write ONLY the
sidecar stores; the model itself gets no cache and sees only the current request's
tokens. Logits are compared against the single-pass reference (unmodified model,
one forward over the whole sequence, fp32, repo torch kernel, eager attention).

Pass criterion: same as exp4 — fp32 noise (top-1 agreement 1.000, rel diff ~1e-6).

Usage: exp8_requests.py [n_tokens] [n_requests]
"""
import importlib
import json
import os
import shutil
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from engine import AttentionStore, RecurrentStore

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
STORE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "thread_store"))
os.makedirs(RESULTS, exist_ok=True)

N_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
N_REQUESTS = int(sys.argv[2]) if len(sys.argv) > 2 else 4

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
    p_ref, p_got = F.log_softmax(ref, -1), F.log_softmax(got, -1)
    kl = (p_ref.exp() * (p_ref - p_got)).sum(-1)
    return {
        "max_abs_logit_diff": float(diff.max()),
        "median_rel_logit_norm_diff": float(rel.median()),
        "max_rel_logit_norm_diff": float(rel.max()),
        "top1_agreement": float((ref.argmax(-1) == got.argmax(-1)).float().mean()),
        "mean_kl": float(kl.mean()),
        "max_kl": float(kl.max()),
        "min_cosine": float(F.cosine_similarity(ref, got, dim=-1).min()),
    }


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "eager"
    mm = importlib.import_module(type(model).__module__)
    l2norm = mm.l2norm

    text = get_text(tok, N_TOKENS)
    ids = tok(text, return_tensors="pt").input_ids[0, :N_TOKENS].to(device)
    T = len(ids)
    bounds = np.linspace(0, T, N_REQUESTS + 1).astype(int)
    print(f"tokens: {T}  requests: {[int(b) for b in bounds]}")

    gdn_modules, attn_modules = {}, {}
    for module in model.modules():
        tn = type(module).__name__
        if tn == "OlmicroGatedDeltaNet":
            gdn_modules[module.layer_idx] = module
            module.chunk_gated_delta_rule = mm.torch_chunk_gated_delta_rule
            module.recurrent_gated_delta_rule = mm.torch_recurrent_gated_delta_rule
        elif tn == "OlmicroAttention":
            attn_modules[module.layer_idx] = module

    # ---- reference: single pass, unmodified semantics ----
    with torch.no_grad():
        ref_logits = model(ids.unsqueeze(0), use_cache=False).logits[0].float().cpu()
    print("reference single-pass forward done")

    # ---- sidecar multi-request run ----
    if os.path.exists(STORE_DIR):
        shutil.rmtree(STORE_DIR)
    os.makedirs(STORE_DIR)

    def store_paths(kind, idx, r):
        return os.path.join(STORE_DIR, f"{kind}{idx}_r{r}.pt")

    def conv_paths(idx, r):
        return os.path.join(STORE_DIR, f"conv{idx}_r{r}.pt")

    def make_gdn_forward(mod, store, conv_state):
        def forward(hidden_states, cache_params=None, attention_mask=None, **kwargs):
            B, S, _ = hidden_states.shape
            assert B == 1
            q = mod.q_proj(hidden_states)
            k = mod.k_proj(hidden_states)
            v = mod.v_proj(hidden_states)
            use_pre = conv_state is not None
            q, new_cq = mod.q_conv1d(q, cache=conv_state[0] if use_pre else None,
                                     use_precomputed=use_pre, output_final_state=True)
            k, new_ck = mod.k_conv1d(k, cache=conv_state[1] if use_pre else None,
                                     use_precomputed=use_pre, output_final_state=True)
            v, new_cv = mod.v_conv1d(v, cache=conv_state[2] if use_pre else None,
                                     use_precomputed=use_pre, output_final_state=True)
            forward.new_conv = (new_cq, new_ck, new_cv)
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
        forward.new_conv = None
        return forward

    def make_attn_forward(mod, store):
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
            # exact causal read: new request's queries against restored slots + own writes
            out = store.read_exact_offset(q[0])           # (H, S, dv)
            attn_output = out.permute(1, 0, 2).reshape(B, S, -1)
            if hasattr(mod, "attn_gate"):
                gate = torch.sigmoid(mod.attn_gate(hidden_states).float())
                attn_output = attn_output * gate
            return mod.o_proj(attn_output.to(mod.o_proj.weight.dtype)), None
        return forward

    all_logits = []
    roundtrip = {}
    for r in range(N_REQUESTS):
        chunk = ids[bounds[r]:bounds[r + 1]]
        # load or create stores
        gs, as_, convs = {}, {}, {}
        for idx, mod in gdn_modules.items():
            if r == 0:
                gs[idx] = RecurrentStore(mod.num_v_heads, mod.head_k_dim, mod.head_v_dim, device)
                convs[idx] = None
            else:
                gs[idx] = RecurrentStore.load(store_paths("gdn", idx, r - 1), device)
                convs[idx] = torch.load(conv_paths(idx, r - 1), map_location=device, weights_only=False)
        for idx, mod in attn_modules.items():
            if r == 0:
                as_[idx] = AttentionStore(mod.config.num_attention_heads, mod.head_dim, mod.head_dim,
                                          device, scaling=mod.scaling)
            else:
                as_[idx] = AttentionStore.load(store_paths("attn", idx, r - 1), device)

        # patch
        orig_gdn, orig_attn = {}, {}
        gdn_fwds = {}
        for idx, mod in gdn_modules.items():
            orig_gdn[idx] = mod.forward
            gdn_fwds[idx] = make_gdn_forward(mod, gs[idx], convs[idx])
            mod.forward = types.MethodType(lambda self, *a, _f=gdn_fwds[idx], **kw: _f(*a, **kw), mod)
        for idx, mod in attn_modules.items():
            orig_attn[idx] = mod.forward
            attn_fwd = make_attn_forward(mod, as_[idx])
            mod.forward = types.MethodType(lambda self, *a, _f=attn_fwd, **kw: _f(*a, **kw), mod)
        try:
            with torch.no_grad():
                logits_r = model(chunk.unsqueeze(0), use_cache=False).logits[0].float().cpu()
        finally:
            for idx, mod in gdn_modules.items():
                mod.forward = orig_gdn[idx]
            for idx, mod in attn_modules.items():
                mod.forward = orig_attn[idx]
        all_logits.append(logits_r)

        # save everything to disk (the thread's persistent state)
        for idx, store in gs.items():
            S_before = store.S.clone()
            store.save(store_paths("gdn", idx, r))
            reloaded = RecurrentStore.load(store_paths("gdn", idx, r), device)
            roundtrip[f"gdn{idx}_r{r}"] = float((reloaded.S - S_before).norm() / S_before.norm().clamp(min=1e-12))
            torch.save(gdn_fwds[idx].new_conv, conv_paths(idx, r))
        for idx, store in as_.items():
            n_before = store.n_tokens
            store.save(store_paths("attn", idx, r))
            reloaded = AttentionStore.load(store_paths("attn", idx, r), device)
            roundtrip[f"attn{idx}_r{r}"] = int(reloaded.n_tokens == n_before)
        print(f"  request {r}: {len(chunk)} tokens, stores saved "
              f"(gdn slots={gs[sorted(gs)[0]].n_tokens}, attn slots={as_[sorted(as_)[0]].n_tokens})")

    got_logits = torch.cat(all_logits, dim=0)
    assert got_logits.shape == ref_logits.shape

    m = logit_metrics(ref_logits, got_logits)
    print("\n=== latest-request-only vs single-pass reference ===")
    for k_, v_ in m.items():
        print(f"  {k_}: {v_:.6g}")
    print("  save/load roundtrip rel err (S) per GDN layer:", 
          {k_: f"{v_:.1e}" for k_, v_ in roundtrip.items() if k_.startswith("gdn")})

    results = {"n_tokens": T, "n_requests": N_REQUESTS, "bounds": [int(b) for b in bounds],
               "logit_metrics": m, "roundtrip": roundtrip}
    out = os.path.join(RESULTS, "exp8_latest_request_only.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
