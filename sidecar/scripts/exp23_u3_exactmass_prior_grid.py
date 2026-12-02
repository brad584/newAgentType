"""Experiment 23: exact per-head softmax for the L9 contradiction, the no-memory
prior, write-time attention in the scattered layout, and the scattered reference
grid.

PART A - EXACT SOFTMAX (the exp22 Part B contradiction). The review is right
that editing L9's cache cannot change L9's query: L9 is the last layer, nothing
upstream reads its cache, so the frozen-query counterfactual was EXACT for the
edited layer. Yet mean q.k said cold keys score higher on own_new at (64,8K)
while lp_old rose ~1 nat and lp_new fell 2-13. Suspect: the mean averages over
heads and slots while the softmax mass sits in a few retrieval heads and in the
value-token slots. Here:
  - assert query bit-identity across arms (verifies the layer argument itself);
  - take the captured baseline query and the captured FULL key tensor (cache +
    prompt columns), and compute the exact per-head softmax mass on own_old,
    own_new PREFIX slots, own_new VALUE slots, other facts' new slots, prompt
    and rest - warm vs cold (cold = replay-thread keys copied into the new
    slots, block-wide and own-fact-only);
  - report per-head, so a one-or-two-head retrieval effect cannot hide in the
    average.

PART B - NO-MEMORY PRIOR. Score old and new values with NEITHER statement in
the thread (filler only). Some "failures" may be a lexical preference for one
value word regardless of memory (u4 at -6.8 resisting transplant fits that).
The prior margin is subtracted from every grid fact in Part D.

PART C - WRITE-TIME ATTENTION (the U4 gate). During prefill of the SCATTERED
layout, measure how much attention each new statement's own tokens put on the
old statement's slots at L4 and L9, vs other facts' statements and filler, as
DENSITY (mass per slot). If the old statement does not separate from the rest,
the write-time attention signal is weak and the detector must lean on surprisal.

PART D - SCATTERED REFERENCE GRID. The scattered layout across all eight U1
cells x 5 disjoint filler threads, arms baseline + redirect_values, with the
Part B prior subtracted. Replaces the U1 ordered-block grid as the reference
numbers (per the exp22 finding that the ordered layout is a repetition
artefact).

Usage: exp23_u3_exactmass_prior_grid.py [--quick]
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp18_u1_update_resolution import FACTS, FILLER  # noqa: E402

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
ENV_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
os.makedirs(RESULTS, exist_ok=True)

CHUNK = 2048
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GRID_CELLS = [(1024, 64), (64, 8192), (64, 32768), (1024, 8192), (1024, 32768),
              (8192, 32768), (32768, 32768), (1024, 1024)]
A_THREADS = 3
C_CELLS = [(64, 8192), (32768, 32768)]
C_THREADS = 3
D_THREADS = 5
PRIOR_LEN = 2048

_CAPTURED = {}


def load_hf_token():
    try:
        with open(ENV_FILE) as f:
            for line in f:
                if line.startswith("HF:"):
                    return line.strip().split(":", 1)[1]
    except FileNotFoundError:
        pass
    return None


def install_capture(model):
    """Capture attention weights, queries AND keys (module-level patch, verified
    in exp19-22). Keys are needed for the exact counterfactual softmax."""
    mm = sys.modules[type(model).__module__]
    orig = mm.eager_attention_forward

    def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        out, w = orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)
        _CAPTURED[module.layer_idx] = (w.detach(), query.detach(), key.detach())
        return out, w

    mm.eager_attention_forward = wrapped

    def restore():
        mm.eager_attention_forward = orig

    return restore


def get_corpus(tokenizer, max_tokens):
    tok = load_hf_token()
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train",
                      streaming=True, token=tok)
    parts, n = [], 0
    for row in ds:
        t = row["text"].strip()
        if t:
            parts.append(t)
            n += len(t)
        if n > max_tokens * 6:
            break
    ids = tokenizer("\n".join(parts), return_tensors="pt").input_ids[0]
    return ids[:max_tokens]


def clone_cache(cache, config):
    new = type(cache)(config)
    for name in ("recurrent_states", "key_cache", "value_cache",
                 "conv_states_q", "conv_states_k", "conv_states_v"):
        src = getattr(cache, name)
        dst = getattr(new, name)
        for i, t in enumerate(src):
            dst[i] = None if t is None else t.clone()
    return new


def score_value(model, cache, config, prompt_ids, value_ids, capture=False, edit=None):
    """capture=True stores (w, q, k) per layer; capture='q' stores only the query
    (bit-identity assertions need nothing else, and full k clones are ~39 MB)."""
    cc = clone_cache(cache, config)
    if edit is not None:
        edit(cc)
    captured = None
    with torch.no_grad():
        _CAPTURED.clear()
        o = model(prompt_ids.unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
        if capture == "q":
            captured = {L: q.clone() for L, (w, q, k) in _CAPTURED.items()}
        elif capture:
            captured = {L: (w.clone(), q.clone(), k.clone()) for L, (w, q, k) in _CAPTURED.items()}
        lg = o.logits[0, -1].float()
        lsm = F.log_softmax(lg, dim=-1)
        first = int(value_ids[0].item())
        lp = float(lsm[first])
        rank = int((lg > lg[first]).sum()) + 1
        if len(value_ids) > 1:
            cc = o.past_key_values
            _CAPTURED.clear()
            o2 = model(value_ids[:-1].unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
            lg2 = o2.logits[0].float()
            for j in range(len(value_ids) - 1):
                lp += float(F.log_softmax(lg2[j], dim=-1)[int(value_ids[j + 1].item())])
    return lp, rank, captured


def common_prefix_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and int(a[i]) == int(b[i]):
        i += 1
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True,
                                                 dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "eager"
    config = model.config
    attn_layers = [i for i, t in enumerate(config.layer_types) if t == "full_attention"]
    scaling = config.head_dim ** -0.5
    restore = install_capture(model)

    a_threads = 1 if args.quick else A_THREADS
    c_threads = 1 if args.quick else C_THREADS
    d_threads = 1 if args.quick else D_THREADS
    grid_cells = GRID_CELLS[:2] if args.quick else GRID_CELLS
    facts = FACTS[:5] if args.quick else FACTS
    n_facts = len(facts)

    old_stmt, new_stmt, q_prompt, old_val, new_val = [], [], [], [], []
    for prefix, ov, nv in facts:
        old_stmt.append(tok(prefix + ov + ".", return_tensors="pt").input_ids[0])
        new_stmt.append(tok(prefix + nv + ".", return_tensors="pt").input_ids[0])
        q_prompt.append(tok(prefix, return_tensors="pt").input_ids[0])
        old_val.append(tok(ov, return_tensors="pt").input_ids[0])
        new_val.append(tok(nv, return_tensors="pt").input_ids[0])
    sep = tok("\n", return_tensors="pt").input_ids[0]

    # value-slot split inside each statement: tokens after the common prefix
    # with the question prompt are the value (+ ".") slots
    v_off_new = [common_prefix_len(q_prompt[i], new_stmt[i]) for i in range(n_facts)]
    v_off_old = [common_prefix_len(q_prompt[i], old_stmt[i]) for i in range(n_facts)]
    assert all(0 < v < len(s) for v, s in zip(v_off_new, new_stmt))
    assert all(0 < v < len(s) for v, s in zip(v_off_old, old_stmt))

    def build_block(stmt_list):
        parts, ranges, pos = [], [], 0
        for s in stmt_list:
            ranges.append((pos, pos + len(s)))
            parts.append(s)
            parts.append(sep)
            pos += len(s) + len(sep)
        return torch.cat(parts), ranges

    old_block, old_ranges = build_block(old_stmt)
    new_block, new_ranges = build_block(new_stmt)
    lob, lnb = len(old_block), len(new_block)
    max_stmt = max(len(s) for s in new_stmt)

    def seg_len(g1, g2):
        return FILLER + lob + g1 + lnb + g2 + 512

    # ---- corpus budget: disjoint segment per thread of every part ----
    total = PRIOR_LEN + 512
    total += a_threads * seg_len(64, 8192)
    total += sum(c_threads * seg_len(g1, g2) for (g1, g2) in C_CELLS)
    total += sum(d_threads * seg_len(g1, g2) for (g1, g2) in grid_cells)
    base = get_corpus(tok, total)
    assert len(base) >= total, f"corpus shortfall: {len(base)} < {total}"
    print(f"corpus: {len(base)} tokens; {n_facts} facts; grid={grid_cells}; "
          f"A/C/D threads={a_threads}/{c_threads}/{d_threads}", flush=True)

    def filler(n, off):
        seg = base[off:off + n]
        assert len(seg) == n, f"filler shortfall: wanted {n} at off {off}, got {len(seg)}"
        return seg

    def prefill(seq, on_chunk=None):
        cache = None
        with torch.no_grad():
            for s in range(0, len(seq), CHUNK):
                out = model(seq[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True,
                            past_key_values=cache)
                cache = out.past_key_values
                if on_chunk is not None:
                    on_chunk(s, s + min(CHUNK, len(seq) - s))
                _CAPTURED.clear()
        return cache

    results = {"prior": [], "exact_softmax": [], "write_attn": [], "grid": [],
               "meta": {"n_facts": n_facts, "grid_cells": [list(c) for c in grid_cells],
                        "a_threads": a_threads, "c_threads": c_threads,
                        "d_threads": d_threads, "dtype": "float32",
                        "quick": args.quick, "attn_layers": attn_layers,
                        "v_off_new": v_off_new, "v_off_old": v_off_old,
                        "corpus": "wikitext-103-raw-v1 train, disjoint per thread"}}
    out_path = os.path.join(RESULTS, "exp23_u3_exactmass_prior_grid.json")

    def save():
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    cursor = 0

    # ================= PART B: no-memory prior =================
    print("\n=== PART B: no-memory prior (filler-only thread) ===", flush=True)
    seg0 = cursor
    cursor += PRIOR_LEN + 512
    cache_p = prefill(filler(PRIOR_LEN, seg0))
    for i in range(n_facts):
        lp_old, r_old, _ = score_value(model, cache_p, config, q_prompt[i], old_val[i])
        lp_new, r_new, _ = score_value(model, cache_p, config, q_prompt[i], new_val[i])
        results["prior"].append({"fact": i, "lp_old": lp_old, "lp_new": lp_new,
                                 "rank_old": r_old, "rank_new": r_new,
                                 "prior_margin": lp_new - lp_old})
        print(f"  fact{i}: prior lp_old={lp_old:+7.2f} lp_new={lp_new:+7.2f} "
              f"margin={lp_new - lp_old:+7.2f} ranks={r_old}/{r_new}", flush=True)
    prior_margin = [r["prior_margin"] for r in results["prior"]]
    del cache_p
    torch.cuda.empty_cache()
    save()

    # ================= PART A: exact per-head softmax =================
    print("\n=== PART A: exact softmax, ordered (64,8192) ===", flush=True)
    g1, g2 = 64, 8192
    for t in range(a_threads):
        seg0 = cursor
        cursor += seg_len(g1, g2)
        a_off, b_off, c_off = seg0, seg0 + FILLER, seg0 + FILLER + lob
        reg_pos = FILLER + lob
        nb_pos = reg_pos + g1
        g2_pos = nb_pos + lnb
        old_pos = [(FILLER + x, FILLER + y) for (x, y) in old_ranges]
        new_pos = [(nb_pos + x, nb_pos + y) for (x, y) in new_ranges]

        seq = torch.cat([filler(FILLER, a_off), old_block, filler(g1, c_off),
                         new_block, filler(g2, c_off + g1 + lnb)])
        cache = prefill(seq)
        seq_r = torch.cat([filler(FILLER, a_off), filler(lob, b_off), filler(g1, c_off),
                           new_block, filler(g2, c_off + g1 + lnb)])
        cache_r = prefill(seq_r)

        def tr_l9(cc, own=None):
            for L in [9]:
                K, Kr = cc.key_cache[L], cache_r.key_cache[L]
                rngs = [new_pos[own]] if own is not None else new_pos
                for (n0, n1) in rngs:
                    K[:, :, n0:n1] = Kr[:, :, n0:n1]

        def tr_l4(cc):
            K, Kr = cc.key_cache[4], cache_r.key_cache[4]
            for (n0, n1) in new_pos:
                K[:, :, n0:n1] = Kr[:, :, n0:n1]

        # per-fact: run all arms (baseline full capture, others query-only),
        # assert query identity, compute exact softmax, free. Bounds memory.
        arm_lps = {arm: [] for arm in ("baseline", "transplant_l9",
                                       "transplant_l9_own0", "transplant_l4")}
        qid = {}
        for i in range(n_facts):
            lp_old, r_old, cap = score_value(model, cache, config, q_prompt[i],
                                             old_val[i], capture=True)
            lp_new, r_new, _ = score_value(model, cache, config, q_prompt[i], new_val[i])
            arm_lps["baseline"].append(lp_new > lp_old)
            qs = {}
            for arm, ed in (("transplant_l9", tr_l9),
                            ("transplant_l9_own0", lambda cc: tr_l9(cc, own=0)),
                            ("transplant_l4", tr_l4)):
                lo, ro, qa = score_value(model, cache, config, q_prompt[i],
                                         old_val[i], capture="q", edit=ed)
                ln, rn, _ = score_value(model, cache, config, q_prompt[i],
                                        new_val[i], edit=ed)
                arm_lps[arm].append(ln > lo)
                qs[arm] = qa

            # ---- query bit-identity (the layer argument itself) ----
            for L in attn_layers:
                qb = cap[L][1]
                for arm, qa in qs.items():
                    same = bool(torch.equal(qb, qa[L]))
                    qid.setdefault((arm, L), []).append(same)
                    if arm.startswith("transplant_l9"):
                        assert same, f"query changed under L9 edit at L{L} - layer argument violated"
                    if arm == "transplant_l4" and L == 4:
                        assert same, "query changed under L4 edit at L4 - layer argument violated"

            # ---- exact per-head softmax, frozen baseline query ----
            o0, o1 = old_pos[i]
            n0, n1 = new_pos[i]
            vo = v_off_new[i]
            spans = {"own_old_prefix": (o0, o0 + v_off_old[i]),
                     "own_old_value": (o0 + v_off_old[i], o1),
                     "own_new_prefix": (n0, n0 + vo),
                     "own_new_value": (n0 + vo, n1)}
            other_new = [new_pos[j] for j in range(n_facts) if j != i]
            rec = {"thread": t, "fact": i, "layers": {}}
            for L in attn_layers:
                w, q, k = cap[L]
                qlast = q[0, :, -1].float()               # (H, d)
                kfull = k[0].float()                      # (H, KV, d)
                T = cache.key_cache[L].shape[2]
                # cold variants: replace new-slot columns with replay keys
                k_cold = kfull.clone()
                k_cold_own = kfull.clone()
                kr = cache_r.key_cache[L][0].float()
                for (m0, m1) in other_new:
                    k_cold[:, m0:m1] = kr[:, m0:m1]
                k_cold_own[:, n0:n1] = kr[:, n0:n1]
                k_cold[:, n0:n1] = kr[:, n0:n1]

                def masses(kk):
                    # (H,1,d)*(H,KV,d) -> (H,KV); softmax per head over all KV
                    sc = (qlast.unsqueeze(1) * kk).sum(-1) * scaling
                    p = torch.softmax(sc, dim=-1)          # (H, KV)
                    out = {name: p[:, s0:s1].sum(-1) for name, (s0, s1) in spans.items()}
                    out["other_new"] = sum(p[:, m0:m1].sum(-1) for (m0, m1) in other_new)
                    out["prompt"] = p[:, T:].sum(-1)
                    # mean q.k on own_new (the exp20/21 statistic) for contrast
                    out["qk_own_new"] = (qlast.unsqueeze(1) * kk[:, n0:n1]).sum(-1).mean(-1) * scaling
                    return out

                mw, mc, mco = masses(kfull), masses(k_cold), masses(k_cold_own)
                rec["layers"][str(L)] = {
                    name: {"warm": [float(x) for x in mw[name]],
                           "cold": [float(x) for x in mc[name]],
                           "cold_own": [float(x) for x in mco[name]]}
                    for name in list(spans) + ["other_new", "prompt", "qk_own_new"]}
            results["exact_softmax"].append(rec)
            del cap, qs, k_cold, k_cold_own
        for arm, wins in arm_lps.items():
            print(f"  t{t} {arm:18s}: wins={sum(wins)/len(wins):.3f}", flush=True)
        for (arm, L), v in sorted(qid.items()):
            print(f"  t{t} query identical {arm:18s} L{L}: {sum(v)}/{len(v)}", flush=True)

        del cache, cache_r
        torch.cuda.empty_cache()
        save()

    # ================= PART C: write-time attention, scattered =================
    print("\n=== PART C: write-time attention (scattered layout) ===", flush=True)

    def build_scattered(g1, g2, c_off):
        R = g1 + lnb + g2
        spacing = R // n_facts
        assert spacing > max_stmt + 8, (spacing, max_stmt)
        parts, pos = [], 0
        fact_slots = {}
        for j in range(n_facts):
            s = new_stmt[j]
            parts.append(s)
            parts.append(sep)
            parts.append(filler(spacing - len(s) - 1, c_off + pos + len(s) + 1))
            fact_slots[j] = (reg_pos0 + pos, reg_pos0 + pos + len(s))
            pos += spacing
        parts.append(filler(R - pos, c_off + pos))
        return torch.cat(parts), fact_slots, R

    for (g1, g2) in C_CELLS:
        for t in range(c_threads):
            seg0 = cursor
            cursor += seg_len(g1, g2)
            a_off, c_off = seg0, seg0 + FILLER + lob
            reg_pos0 = FILLER + lob
            region, fact_slots, R = build_scattered(g1, g2, c_off)
            old_pos = [(FILLER + x, FILLER + y) for (x, y) in old_ranges]
            seq = torch.cat([filler(FILLER, a_off), old_block, region])

            # accumulate per-token attention mass during prefill
            acc = {(L, j): {"own_old": 0.0, "other_old": 0.0, "other_new": 0.0,
                            "self_prefix": 0.0, "rest": 0.0, "n_tok": 0}
                   for L in attn_layers for j in range(n_facts)}

            def on_chunk(s0, s1):
                for L in attn_layers:
                    if L not in _CAPTURED:
                        continue
                    w = _CAPTURED[L][0][0].float()      # (H, chunk, KV)
                    for j in range(n_facts):
                        f0, f1 = fact_slots[j]
                        r0, r1 = max(f0, s0), min(f1, s1)
                        if r0 >= r1:
                            continue
                        rows = w[:, r0 - s0:r1 - s0]     # (H, n, KV)
                        n_tok = r1 - r0
                        # per-token visible span ends at the token's own position
                        # (causal); rows are already masked, so mass sums to 1.
                        m_own_old = rows[:, :, old_pos[j][0]:old_pos[j][1]].sum(-1).mean(0).sum()
                        m_other_old = sum(rows[:, :, a:b].sum(-1).mean(0).sum()
                                          for jj, (a, b) in enumerate(old_pos) if jj != j)
                        m_other_new = sum(rows[:, :, fact_slots[jj][0]:fact_slots[jj][1]].sum(-1).mean(0).sum()
                                          for jj in range(n_facts) if jj != j and fact_slots[jj][1] <= r1)
                        m_self = rows[:, :, f0:r1].sum(-1).mean(0).sum()
                        a_ = acc[(L, j)]
                        a_["own_old"] += float(m_own_old)
                        a_["other_old"] += float(m_other_old)
                        a_["other_new"] += float(m_other_new)
                        a_["self_prefix"] += float(m_self)
                        a_["rest"] += float(n_tok - m_own_old - m_other_old - m_other_new - m_self)
                        a_["n_tok"] += n_tok

            cache = prefill(seq, on_chunk=on_chunk)
            rec = {"gap1": g1, "gap2": g2, "thread": t, "facts": []}
            for j in range(n_facts):
                n_old_own = old_pos[j][1] - old_pos[j][0]
                n_old_other = lob - n_old_own
                fr = {"fact": j, "layers": {}}
                for L in attn_layers:
                    a_ = acc[(L, j)]
                    nt = max(a_["n_tok"], 1)
                    dens_own = a_["own_old"] / nt / n_old_own
                    dens_other = a_["other_old"] / nt / n_old_other
                    fr["layers"][str(L)] = {
                        "mass_own_old": a_["own_old"] / nt,
                        "mass_other_old": a_["other_old"] / nt,
                        "mass_other_new": a_["other_new"] / nt,
                        "mass_self": a_["self_prefix"] / nt,
                        "mass_rest": a_["rest"] / nt,
                        "dens_own_old": dens_own,
                        "dens_other_old": dens_other,
                        "separation": dens_own / dens_other if dens_other > 0 else None}
                rec["facts"].append(fr)
                if j < 3 or j == n_facts - 1:
                    s4 = fr["layers"]["4"]["separation"]
                    s9 = fr["layers"]["9"]["separation"]
                    print(f"  ({g1},{g2}) t{t} fact{j}: sep L4={s4:.2f} L9={s9:.2f} "
                          f"mass_own_old L4={fr['layers']['4']['mass_own_old']:.4f}", flush=True)
            results["write_attn"].append(rec)
            del cache
            torch.cuda.empty_cache()
            save()

    # ================= PART D: scattered reference grid =================
    print("\n=== PART D: scattered reference grid (prior-subtracted) ===", flush=True)
    for (g1, g2) in grid_cells:
        cell = {"gap1": g1, "gap2": g2, "threads": []}
        for t in range(d_threads):
            seg0 = cursor
            cursor += seg_len(g1, g2)
            a_off, b_off, c_off = seg0, seg0 + FILLER, seg0 + FILLER + lob
            reg_pos0 = FILLER + lob
            region, fact_slots, R = build_scattered(g1, g2, c_off)
            old_pos = [(FILLER + x, FILLER + y) for (x, y) in old_ranges]
            seq = torch.cat([filler(FILLER, a_off), old_block, region])
            cache = prefill(seq)

            def make_redirect():
                def edit(cc):
                    for L in attn_layers:
                        V = cc.value_cache[L]
                        for i in range(n_facts):
                            o0, o1 = old_pos[i]
                            n0, n1 = fact_slots[i]
                            n = min(o1 - o0, n1 - n0)
                            V[:, :, o0:o0 + n] = V[:, :, n0:n0 + n]
                return edit

            tr = {"thread": t, "T": int(len(seq)), "arms": {}}
            for arm, ed in (("baseline", None), ("redirect_values", make_redirect())):
                rows = []
                for i in range(n_facts):
                    lp_old, r_old, _ = score_value(model, cache, config, q_prompt[i],
                                                   old_val[i], edit=ed)
                    lp_new, r_new, _ = score_value(model, cache, config, q_prompt[i],
                                                   new_val[i], edit=ed)
                    margin = lp_new - lp_old
                    corr = margin - prior_margin[i]
                    rows.append({"fact": i, "lp_old": lp_old, "lp_new": lp_new,
                                 "rank_old": r_old, "rank_new": r_new,
                                 "margin": margin, "corrected_margin": corr,
                                 "new_wins": bool(margin > 0),
                                 "new_wins_corrected": bool(corr > 0)})
                nw = sum(r["new_wins"] for r in rows) / n_facts
                nwc = sum(r["new_wins_corrected"] for r in rows) / n_facts
                tr["arms"][arm] = {"summary": {"new_wins_share": nw,
                                               "new_wins_corrected_share": nwc,
                                               "mean_margin": sum(r["margin"] for r in rows) / n_facts,
                                               "mean_corrected_margin": sum(r["corrected_margin"] for r in rows) / n_facts},
                                   "facts": rows}
                print(f"  ({g1:5d},{g2:5d}) t{t} {arm:16s}: wins={nw:.3f} "
                      f"corrected={nwc:.3f} margin={tr['arms'][arm]['summary']['mean_margin']:+.3f}",
                      flush=True)
            del cache
            torch.cuda.empty_cache()
            cell["threads"].append(tr)
            save()
        results["grid"].append(cell)

    restore()

    # ---- decision summary ----
    print("\n=== PART A summary: exact per-head mass, warm vs cold (mean over facts/threads) ===",
          flush=True)
    a_sum = {}
    for rec in results["exact_softmax"]:
        for L, spans in rec["layers"].items():
            for name, v in spans.items():
                for h in range(len(v["warm"])):
                    a_sum.setdefault((L, name, h), []).append(
                        (v["warm"][h], v["cold"][h], v["cold_own"][h]))
    part_a = []
    for L in map(str, attn_layers):
        for name in ("own_new_value", "own_new_prefix", "own_old_value", "other_new", "qk_own_new"):
            row = {"layer": L, "span": name, "heads": []}
            for h in range(8):
                vals = a_sum.get((L, name, h), [])
                if not vals:
                    continue
                mw = sum(v[0] for v in vals) / len(vals)
                mc = sum(v[1] for v in vals) / len(vals)
                mco = sum(v[2] for v in vals) / len(vals)
                row["heads"].append({"head": h, "warm": mw, "cold": mc, "cold_own": mco,
                                     "cold_minus_warm": mc - mw})
            part_a.append(row)
            if row["heads"]:
                srt = sorted(row["heads"], key=lambda x: x["cold_minus_warm"])
                worst = srt[0]
                print(f"  L{L} {name:15s}: warm={sum(x['warm'] for x in row['heads'])/8:.4f} "
                      f"cold={sum(x['cold'] for x in row['heads'])/8:.4f} | worst head h{worst['head']}: "
                      f"{worst['warm']:.4f}->{worst['cold']:.4f} ({worst['cold_minus_warm']:+.4f})",
                      flush=True)
    results["part_a_summary"] = part_a

    print("\n=== PART C summary: write-time separation (dens own_old / dens other_old) ===",
          flush=True)
    c_sum = []
    for rec in results["write_attn"]:
        for L in map(str, attn_layers):
            seps = [f["layers"][L]["separation"] for f in rec["facts"]
                    if f["layers"][L]["separation"] is not None]
            row = {"gap1": rec["gap1"], "gap2": rec["gap2"], "thread": rec["thread"],
                   "layer": L, "mean_separation": sum(seps) / len(seps),
                   "min_separation": min(seps), "max_separation": max(seps)}
            c_sum.append(row)
            print(f"  ({rec['gap1']:5d},{rec['gap2']:5d}) t{rec['thread']} L{L}: "
                  f"sep mean={row['mean_separation']:.2f} min={row['min_separation']:.2f} "
                  f"max={row['max_separation']:.2f}", flush=True)
    results["part_c_summary"] = c_sum

    print("\n=== PART D summary: scattered grid (raw / prior-corrected newer-wins) ===",
          flush=True)
    d_sum = []
    for cell in results["grid"]:
        row = {"gap1": cell["gap1"], "gap2": cell["gap2"]}
        for arm in ("baseline", "redirect_values"):
            v = [tr["arms"][arm]["summary"]["new_wins_share"] for tr in cell["threads"]]
            vc = [tr["arms"][arm]["summary"]["new_wins_corrected_share"] for tr in cell["threads"]]
            row[arm] = sum(v) / len(v)
            row[arm + "_corrected"] = sum(vc) / len(vc)
            row[arm + "_threads"] = v
            row[arm + "_corrected_threads"] = vc
        d_sum.append(row)
        print(f"  ({row['gap1']:5d},{row['gap2']:5d}): base={row['baseline']:.2f} "
              f"(corr {row['baseline_corrected']:.2f}) redirV={row['redirect_values']:.2f} "
              f"(corr {row['redirect_values_corrected']:.2f}) "
              f"threads={[f'{x:.2f}' for x in row['baseline_threads']]}", flush=True)
    results["part_d_summary"] = d_sum
    save()
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
