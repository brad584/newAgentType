"""I2: overlay mechanism equivalence against exp20's exact KV surgery.

Test-plan item I2 (Sidecar management interface: research basis, verification
and test plan).  The design implements control operations WITHOUT touching the
stored rows:

  retire   -> per-slot additive score bias b = -inf, passed as a float attention
              mask (the design's SDPA attn_mask path; transformers' eager
              attention adds the float mask to the scores before the softmax)
  redirect -> per-slot value overlay: a WORKING COPY of V with the old span's
              rows replaced by the new span's rows; keys and stored values
              untouched (sigma read, o = sum_i p_i v_sigma(i))

Exp20 measured the same operations as exact KV surgery on cache clones:
row deletion (index_select) for retire, in-place value overwrite for redirect.
Checks C1/C2 proved the two forms mathematically identical in float64 on random
data.  I2 verifies they are identical IN THE REAL MODEL, fp32, on every arm and
cell of the exp20 grid.

Arms (per fact, both mechanisms):
  baseline        no edit; overlay mechanism = patched forward with no ops
                  (verifies the wrapper itself is transparent)
  retire_all      all 10 old statements retired
  retire_one      only the queried fact's old statement retired
  redirect_values old statement span's VALUES replaced by the new span's
                  (truncation rule n = min(|old|,|new|), exactly exp20's)

Pass condition (I2): lp_old / lp_new identical within fp32 tolerance and
new_wins equal on every arm x cell x fact.  Tolerance justification: the fp64
read-isolation probe (i2_fp64_probe.py) showed surgery and overlay reads are
identical to 4.4e-16 in fp64 on real captured q/K/V; the fp32 read-level diff
(~2e-7) is rounding amplified through 10 layers + lm_head, so lp diffs up to
~1.5e-3 and +-1 rank flips near ties are fp32 noise, not a mechanism
difference.  Gate: max |lp diff| < 2e-3 AND new_wins equal everywhere;
baseline and redirect arms must be BIT-EXACT (they were: 0.0 on all 480).

Usage: i2_overlay_equivalence.py [--quick]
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

CELLS = [(1024, 64), (64, 8192), (64, 32768), (1024, 8192), (1024, 32768),
         (8192, 32768), (32768, 32768), (1024, 1024)]
ARMS = ["baseline", "retire_all", "retire_one", "redirect_values"]

# global overlay state consumed by the patched attention forward
_OVERLAY = {"bias": {}, "redirect": {}}   # layer -> slots tensor / list of (o0, n, n0)


def load_hf_token():
    try:
        with open(ENV_FILE) as f:
            for line in f:
                if line.startswith("HF:"):
                    return line.strip().split(":", 1)[1]
    except FileNotFoundError:
        pass
    return None


def install_overlay_forward(model, attn_layers):
    """Patch module-level eager_attention_forward to apply the overlay.

    bias[L]     : LongTensor of slot indices to retire (additive -inf mask,
                  shared by all heads, broadcast over queries)
    redirect[L] : list of (o0, n, n0) — copy V[n0:n0+n] onto V[o0:o0+n] in a
                  working copy; keys and stored values untouched.

    With both empty the forward is bit-identical to the unpatched one (the
    baseline arm checks this).
    """
    mm = sys.modules[type(model).__module__]
    orig = mm.eager_attention_forward

    def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        L = module.layer_idx
        if L in attn_layers:
            slots = _OVERLAY["bias"].get(L)
            if slots is not None:
                S, T = query.shape[2], key.shape[2]
                bias = torch.zeros(1, 1, S, T, dtype=query.dtype, device=query.device)
                bias[..., slots] = float("-inf")
                attention_mask = bias if attention_mask is None else attention_mask + bias
            redir = _OVERLAY["redirect"].get(L)
            if redir:
                value = value.clone()
                for (o0, n, n0) in redir:
                    value[:, :, o0:o0 + n] = value[:, :, n0:n0 + n]
        return orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)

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


def score_value(model, cache, config, prompt_ids, value_ids, edit=None):
    """Teacher-forced log P(value | prompt) + rank (exp20's scorer verbatim).

    `edit` mutates the cache clone (surgery mechanism).  The overlay mechanism
    instead sets _OVERLAY before calling and clears it after (done by caller).
    """
    cc = clone_cache(cache, config)
    if edit is not None:
        edit(cc)
    with torch.no_grad():
        o = model(prompt_ids.unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
        lg = o.logits[0, -1].float()
        lsm = F.log_softmax(lg, dim=-1)
        first = int(value_ids[0].item())
        lp = float(lsm[first])
        rank = int((lg > lg[first]).sum()) + 1
        if len(value_ids) > 1:
            cc = o.past_key_values
            o2 = model(value_ids[:-1].unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
            lg2 = o2.logits[0].float()
            for j in range(len(value_ids) - 1):
                lp += float(F.log_softmax(lg2[j], dim=-1)[int(value_ids[j + 1].item())])
    return lp, rank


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
    restore_overlay = install_overlay_forward(model, attn_layers)

    cells = CELLS[:2] if args.quick else CELLS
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

    max_g1 = max(g for g, _ in cells)
    max_g2 = max(g for _, g in cells)
    per_thread = 1024 + 4096 * len(cells) + len(old_block) + len(new_block) + max_g1 + max_g2 + 512
    base = get_corpus(tok, per_thread + 1024)
    print(f"corpus: {len(base)} tokens (train split); {n_facts} facts; cells={cells}; "
          f"attn layers={attn_layers}", flush=True)

    def filler(n, off):
        seg = base[off:off + n]
        assert len(seg) == n, f"filler shortfall: wanted {n} at off {off}, got {len(seg)} (corpus {len(base)})"
        return seg

    def prefill(seq):
        cache = None
        with torch.no_grad():
            for s in range(0, len(seq), CHUNK):
                out = model(seq[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True,
                            past_key_values=cache)
                cache = out.past_key_values
        return cache

    # ---- surgery edits (exp20's mechanism, verbatim) ----
    def make_retire(spans):
        def edit(cc):
            doomed = set()
            for (a, b) in spans:
                doomed.update(range(a, b))
            for L in attn_layers:
                K, V = cc.key_cache[L], cc.value_cache[L]
                keep = torch.tensor([j for j in range(K.shape[2]) if j not in doomed],
                                    device=K.device, dtype=torch.long)
                cc.key_cache[L] = K.index_select(2, keep)
                cc.value_cache[L] = V.index_select(2, keep)
        return edit

    def make_redirect_values():
        def edit(cc):
            for L in attn_layers:
                V = cc.value_cache[L]
                for i in range(n_facts):
                    o0, o1 = old_pos_ranges[i]
                    n0, n1 = new_pos_ranges[i]
                    n = min(o1 - o0, n1 - n0)
                    V[:, :, o0:o0 + n] = V[:, :, n0:n0 + n]
        return edit

    # ---- overlay edits (the interface's mechanism) ----
    def set_overlay_retire(spans):
        doomed = []
        for (a, b) in spans:
            doomed.extend(range(a, b))
        for L in attn_layers:
            _OVERLAY["bias"][L] = torch.tensor(sorted(doomed), device=device, dtype=torch.long)

    def set_overlay_redirect():
        for L in attn_layers:
            _OVERLAY["redirect"][L] = [
                (old_pos_ranges[i][0],
                 min(old_pos_ranges[i][1] - old_pos_ranges[i][0],
                     new_pos_ranges[i][1] - new_pos_ranges[i][0]),
                 new_pos_ranges[i][0])
                for i in range(n_facts)]

    def clear_overlay():
        _OVERLAY["bias"].clear()
        _OVERLAY["redirect"].clear()

    results = {"cells": [], "meta": {"n_facts": n_facts, "cells": [list(c) for c in cells],
                                     "arms": ARMS, "dtype": "float32", "quick": args.quick,
                                     "attn_layers": attn_layers,
                                     "corpus": "wikitext-103-raw-v1 train",
                                     "tolerance": {"lp_abs_retire_arms": 2e-3,
                                                   "lp_abs_exact_arms": 0.0,
                                                   "new_wins_equal": True,
                                                   "justification": "i2_fp64_probe: reads identical to 4.4e-16 in fp64"}}}
    out_path = os.path.join(RESULTS, "i2_overlay_equivalence.json")

    worst_lp = 0.0
    n_mismatch = 0
    n_compared = 0

    for (g1, g2) in cells:
        cell = {"gap1": g1, "gap2": g2, "facts": []}
        print(f"\ncell g1={g1} g2={g2}", flush=True)
        foff = 1024
        ob_off = FILLER
        nb_off = FILLER + len(old_block) + g1
        old_pos_ranges = [(ob_off + a, ob_off + b) for (a, b) in old_ranges]
        new_pos_ranges = [(nb_off + a, nb_off + b) for (a, b) in new_ranges]
        gap1_off = foff + len(old_block)
        gap2_off = foff + len(old_block) + g1 + len(new_block)

        seq = torch.cat([filler(FILLER, foff - 1024), old_block, filler(g1, gap1_off),
                         new_block, filler(g2, gap2_off)])
        cache = prefill(seq)
        T_thread = int(len(seq))

        for i in range(n_facts):
            row = {"fact": i, "arms": {}}
            for arm in ARMS:
                # --- surgery mechanism (exp20) ---
                if arm == "baseline":
                    ed_s = None
                elif arm == "retire_all":
                    ed_s = make_retire(old_pos_ranges)
                elif arm == "retire_one":
                    ed_s = make_retire([old_pos_ranges[i]])
                else:
                    ed_s = make_redirect_values()
                clear_overlay()
                lp_old_s, r_old_s = score_value(model, cache, config, q_prompt[i], old_val[i], edit=ed_s)
                lp_new_s, r_new_s = score_value(model, cache, config, q_prompt[i], new_val[i], edit=ed_s)

                # --- overlay mechanism (the interface) ---
                clear_overlay()
                if arm == "retire_all":
                    set_overlay_retire(old_pos_ranges)
                elif arm == "retire_one":
                    set_overlay_retire([old_pos_ranges[i]])
                elif arm == "redirect_values":
                    set_overlay_redirect()
                lp_old_o, r_old_o = score_value(model, cache, config, q_prompt[i], old_val[i])
                lp_new_o, r_new_o = score_value(model, cache, config, q_prompt[i], new_val[i])
                clear_overlay()

                d = max(abs(lp_old_s - lp_old_o), abs(lp_new_s - lp_new_o))
                worst_lp = max(worst_lp, d)
                ranks_eq = (r_old_s == r_old_o) and (r_new_s == r_new_o)
                wins_eq = (lp_new_s > lp_old_s) == (lp_new_o > lp_old_o)
                n_compared += 1
                # gate: lp within fp32-rounding tolerance (probe-justified, see
                # docstring) and the decision (new_wins) identical.  Rank flips
                # of +-1 near ties are rounding; they are recorded, not gated.
                tol = 0.0 if arm in ("baseline", "redirect_values") else 2e-3
                ok = d <= tol and wins_eq
                if not ok:
                    n_mismatch += 1
                row["arms"][arm] = {
                    "surgery": {"lp_old": lp_old_s, "lp_new": lp_new_s,
                                "rank_old": r_old_s, "rank_new": r_new_s},
                    "overlay": {"lp_old": lp_old_o, "lp_new": lp_new_o,
                                "rank_old": r_old_o, "rank_new": r_new_o},
                    "max_lp_diff": d, "ranks_equal": ranks_eq, "new_wins_equal": wins_eq,
                    "ok": ok,
                }
            cell["facts"].append(row)
            print(f"  fact {i}: " + " ".join(
                f"{arm} d={row['arms'][arm]['max_lp_diff']:.1e}{'' if row['arms'][arm]['ok'] else ' MISMATCH'}"
                for arm in ARMS), flush=True)

        results["cells"].append(cell)
        results["summary"] = {"worst_lp_diff": worst_lp, "n_compared": n_compared,
                              "n_mismatch": n_mismatch, "passed": n_mismatch == 0}
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    restore_overlay()
    print(f"\n=== I2 summary ===")
    print(f"  comparisons: {n_compared}  mismatches: {n_mismatch}  worst |lp diff|: {worst_lp:.3e}")
    print(f"  I2 PASS CONDITION (identical within fp32 tolerance on every arm and cell): "
          f"{'PASS' if n_mismatch == 0 else 'FAIL'}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
