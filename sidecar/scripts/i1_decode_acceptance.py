"""I1: overlay-at-defaults acceptance — per-sentence commit + single-token decode.

Test-plan item I1 (Sidecar management interface: research basis, verification
and test plan).  Reruns exp8's latest-request-only acceptance with two additions
the design's commit protocol depends on and exp8 never tested:

  1. PER-SENTENCE COMMIT: each request is prefilled one sentence at a time; the
     next sentence's forward reads the stores the previous sentence committed
     (in memory).  Between requests, everything is saved to disk and reloaded
     (exp8's protocol).
  2. SINGLE-TOKEN DECODE: after the prefill requests, N_DECODE tokens are
     generated-position forwards of ONE token each through the sidecar stores,
     with conv states carried in memory.  This is the design's step-6 "decode
     the answer with the overlay as committed" at overlay defaults.

No overlay exists yet; the engine's exact path IS the overlay-at-defaults read
(bias 0, sigma identity).  Pass condition (I1): top-1 agreement 1.000 with the
unmodified single-pass reference, overall AND on decode positions.

Reference: one unmodified forward over the whole token sequence (fp32, eager,
repo torch kernels), exactly as exp8.

Usage: i1_decode_acceptance.py [n_prefill_tokens] [n_decode_tokens] [n_requests]
"""
import importlib
import json
import os
import re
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
STORE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "thread_store_i1"))
os.makedirs(RESULTS, exist_ok=True)

N_PREFILL = int(sys.argv[1]) if len(sys.argv) > 1 else 512
N_DECODE = int(sys.argv[2]) if len(sys.argv) > 2 else 512
N_REQUESTS = int(sys.argv[3]) if len(sys.argv) > 3 else 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_sentences(tokenizer, max_tokens):
    """wikitext text split into sentences, each tokenised separately.

    Returns (list of per-sentence token-id tensors, total tokens).  The
    reference forward runs on the CONCATENATION of these ids, so both paths see
    identical tokens regardless of sentence-boundary tokenisation effects.
    """
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
    parts, n = [], 0
    for row in ds:
        t = row["text"].strip()
        if t:
            parts.append(t)
            n += len(t)
        if n > max_tokens * 8:
            break
    text = "\n".join(parts)
    # split keeping terminators; sentence = run ending in . ! ? or a line break
    raw = re.split(r"(?<=[.!?\n])\s*", text)
    sents = []
    for s in raw:
        s = s.strip()
        if not s:
            continue
        ids = tokenizer(s, add_special_tokens=False, return_tensors="pt").input_ids[0]
        if len(ids) > 0:
            sents.append(ids)
    return sents


def logit_metrics(ref, got):
    diff = (got - ref).abs()
    rel = diff.norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-12)
    p_ref, p_got = F.log_softmax(ref, -1), F.log_softmax(got, -1)
    kl = (p_ref.exp() * (p_ref - p_got)).sum(-1)
    return {
        "n_positions": int(ref.shape[0]),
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

    sents = get_sentences(tok, N_PREFILL + N_DECODE)
    # budget: prefill sentences up to N_PREFILL tokens, then N_DECODE decode tokens
    pre_sents, tot = [], 0
    i = 0
    while i < len(sents) and tot + len(sents[i]) <= N_PREFILL:
        pre_sents.append(sents[i]); tot += len(sents[i]); i += 1
    dec_ids = torch.cat(sents[i:]) if i < len(sents) else torch.tensor([], dtype=torch.long)
    dec_ids = dec_ids[:N_DECODE].to(device)
    assert len(dec_ids) == N_DECODE, f"not enough text for decode: got {len(dec_ids)}"
    pre_sents = [s.to(device) for s in pre_sents]
    ids = torch.cat([torch.cat(pre_sents), dec_ids]).to(device)
    T = len(ids)
    n_pre = T - N_DECODE
    print(f"tokens: {T} (prefill {n_pre} in {len(pre_sents)} sentences, decode {N_DECODE} single-token steps)")

    # group prefill sentences into N_REQUESTS requests of ~equal token counts
    groups, cur, cur_n = [], [], 0
    target = n_pre / N_REQUESTS
    for s in pre_sents:
        cur.append(s); cur_n += len(s)
        if cur_n >= target and len(groups) < N_REQUESTS - 1:
            groups.append(cur); cur, cur_n = [], 0
    if cur:
        groups.append(cur)
    while len(groups) < N_REQUESTS:
        groups.append([])
    print(f"requests: {[sum(len(s) for s in g) for g in groups]} tokens")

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

    # ---- sidecar run ----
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
            out = store.read_exact_offset(q[0])           # (H, S, dv)
            attn_output = out.permute(1, 0, 2).reshape(B, S, -1)
            if hasattr(mod, "attn_gate"):
                gate = torch.sigmoid(mod.attn_gate(hidden_states).float())
                attn_output = attn_output * gate
            return mod.o_proj(attn_output.to(mod.o_proj.weight.dtype)), None
        return forward

    def patch(gs, as_, convs):
        """Patch all layer forwards onto the given stores/conv states.

        Returns (unpatch fn, gdn_fwds dict) — caller reads gdn_fwds[idx].new_conv
        after each forward to carry conv state (per-sentence commit / decode).
        """
        orig_gdn, orig_attn, gdn_fwds = {}, {}, {}
        for idx, mod in gdn_modules.items():
            orig_gdn[idx] = mod.forward
            gdn_fwds[idx] = make_gdn_forward(mod, gs[idx], convs[idx])
            mod.forward = types.MethodType(lambda self, *a, _f=gdn_fwds[idx], **kw: _f(*a, **kw), mod)
        for idx, mod in attn_modules.items():
            orig_attn[idx] = mod.forward
            attn_fwd = make_attn_forward(mod, as_[idx])
            mod.forward = types.MethodType(lambda self, *a, _f=attn_fwd, **kw: _f(*a, **kw), mod)

        def unpatch():
            for idx, mod in gdn_modules.items():
                mod.forward = orig_gdn[idx]
            for idx, mod in attn_modules.items():
                mod.forward = orig_attn[idx]
        return unpatch, gdn_fwds

    all_logits = []
    roundtrip = {}
    sentence_lens = []

    # ---- prefill requests, per-sentence commit, save/load between requests ----
    for r, group in enumerate(groups):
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

        for sent in group:
            unpatch, gdn_fwds = patch(gs, as_, convs)
            try:
                with torch.no_grad():
                    logits_s = model(sent.to(device).unsqueeze(0), use_cache=False).logits[0].float().cpu()
            finally:
                unpatch()
            for idx in gdn_modules:
                convs[idx] = gdn_fwds[idx].new_conv
            all_logits.append(logits_s)
            sentence_lens.append(len(sent))

        for idx, store in gs.items():
            S_before = store.S.clone()
            store.save(store_paths("gdn", idx, r))
            reloaded = RecurrentStore.load(store_paths("gdn", idx, r), device)
            roundtrip[f"gdn{idx}_r{r}"] = float((reloaded.S - S_before).norm() / S_before.norm().clamp(min=1e-12))
            torch.save(convs[idx], conv_paths(idx, r))
        for idx, store in as_.items():
            n_before = store.n_tokens
            store.save(store_paths("attn", idx, r))
            reloaded = AttentionStore.load(store_paths("attn", idx, r), device)
            roundtrip[f"attn{idx}_r{r}"] = int(reloaded.n_tokens == n_before)
        print(f"  request {r}: {sum(len(s) for s in group)} tokens in {len(group)} sentence commits, stores saved")

    # ---- decode phase: single-token forwards, stores reloaded from last save ----
    last_r = len(groups) - 1
    gs, as_, convs = {}, {}, {}
    for idx, mod in gdn_modules.items():
        gs[idx] = RecurrentStore.load(store_paths("gdn", idx, last_r), device)
        convs[idx] = torch.load(conv_paths(idx, last_r), map_location=device, weights_only=False)
    for idx, mod in attn_modules.items():
        as_[idx] = AttentionStore.load(store_paths("attn", idx, last_r), device)
    assert gs[sorted(gs)[0]].n_tokens == n_pre, f"GDN store has {gs[sorted(gs)[0]].n_tokens} tokens, expected {n_pre}"

    decode_logits = []
    for t in range(N_DECODE):
        unpatch, gdn_fwds = patch(gs, as_, convs)
        try:
            with torch.no_grad():
                logits_t = model(ids[n_pre + t].view(1, 1), use_cache=False).logits[0].float().cpu()
        finally:
            unpatch()
        for idx in gdn_modules:
            convs[idx] = gdn_fwds[idx].new_conv
        decode_logits.append(logits_t[0])
        if (t + 1) % 128 == 0:
            print(f"  decode step {t + 1}/{N_DECODE}")
    all_logits.append(torch.stack(decode_logits))

    got_logits = torch.cat(all_logits, dim=0)
    assert got_logits.shape == ref_logits.shape, f"{got_logits.shape} vs {ref_logits.shape}"

    m_all = logit_metrics(ref_logits, got_logits)
    m_pre = logit_metrics(ref_logits[:n_pre], got_logits[:n_pre])
    m_dec = logit_metrics(ref_logits[n_pre:], got_logits[n_pre:])
    print("\n=== I1: per-sentence commit + single-token decode vs single-pass reference ===")
    for name, m in (("ALL", m_all), ("PREFILL", m_pre), ("DECODE", m_dec)):
        print(f"  [{name}]")
        for k_, v_ in m.items():
            print(f"    {k_}: {v_:.6g}")

    passed = (m_all["top1_agreement"] == 1.0 and m_dec["top1_agreement"] == 1.0
              and m_all["max_rel_logit_norm_diff"] < 1e-4)
    print(f"\nI1 PASS CONDITION (top-1 1.000 overall and on decode): {'PASS' if passed else 'FAIL'}")

    results = {
        "n_tokens": T, "n_prefill": n_pre, "n_decode": N_DECODE,
        "n_requests": len(groups), "sentence_lens": sentence_lens,
        "logit_metrics_all": m_all, "logit_metrics_prefill": m_pre, "logit_metrics_decode": m_dec,
        "roundtrip": roundtrip, "passed": bool(passed),
    }
    out = os.path.join(RESULTS, "i1_decode_acceptance.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
