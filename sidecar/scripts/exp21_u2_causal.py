"""Experiment 21 (U2, causal): the key-transplant test, cold-vs-warm nulls, and
the recurrent-clear control at the collapse distance.

Follow-up to exp20. Four questions:

1. CAUSAL TEST OF ADDRESS SHIFT (new arm `transplant_*`). Copy the replay
   thread's (cold-written) keys into the baseline thread's new-statement slots.
   Sequence positions align exactly (the replay thread replaces the old block
   with equal-length filler). If the warm address shift causes the failure,
   newer-wins must move TOWARDS 0.5 (not 1.0 - the old entry still competes).
   Transplant is done per layer (L4 only, L9 only, both) to test the exp20
   two-mechanism reading: at short gap1 the shift lives in L4 (address shift);
   at long gap1 L4's shift vanishes and L9's goes positive (competition).
2. COLD-VS-WARM NULLS. Exp20's check had no null. Here the same warm-minus-cold
   subtraction is also computed on spans that should NOT carry a fact-specific
   shift: (a) another fact's new-statement slots under this fact's query,
   (b) an equal-length gap1 filler span, (c) an equal-length gap2 filler span.
   All four spans are scored with the same captured question query, per layer.
3. THREAD INDEPENDENCE (exp20 bug). foff had no cell index, so the 3 threads
   reused the same fillers in every cell (3 draws, not 24). Here every
   (cell, thread) pair gets its own disjoint corpus segment.
4. RECURRENT-CLEAR AT THE COLLAPSE DISTANCE. Exp20's control put the statement
   ~1088 tokens before the question; the 0.87->0.23 collapse (exp19) happened at
   gap2=64. Here each control fact is run at BOTH distances (64 and 1024):
   clearing GDN states must be measured where the effect was claimed.

Cells are the four that carry the mechanism story: two short-gap1 strongly
failing cells and the two large-gap1 sign-flip cells.

Usage: exp21_u2_causal.py [--quick]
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
THREADS = 3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CELLS = [(64, 8192), (1024, 8192), (8192, 32768), (32768, 32768)]
ARMS = ["baseline", "redirect_values", "transplant_l4", "transplant_l9",
        "transplant_both", "replay_no_old"]
CTRL_DISTANCES = [64, 1024]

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
    """Capture attention weights AND queries by patching the module-level
    eager_attention_forward (same verified hook as exp19/exp20)."""
    mm = sys.modules[type(model).__module__]
    orig = mm.eager_attention_forward

    def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        out, w = orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)
        _CAPTURED[module.layer_idx] = (w.detach(), query.detach())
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
    """Teacher-forced log P(value | prompt) + rank. `edit`, if given, mutates the
    cache clone before scoring (exact KV surgery)."""
    cc = clone_cache(cache, config)
    if edit is not None:
        edit(cc)
    captured = None
    with torch.no_grad():
        _CAPTURED.clear()
        o = model(prompt_ids.unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
        if capture:
            captured = {L: (w.clone(), q.clone()) for L, (w, q) in _CAPTURED.items()}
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
    gdn_layers = [i for i, t in enumerate(config.layer_types) if t != "full_attention"]
    scaling = config.head_dim ** -0.5
    restore = install_capture(model)

    cells = CELLS[:2] if args.quick else CELLS
    threads = 2 if args.quick else THREADS
    facts = FACTS[:5] if args.quick else FACTS
    n_facts = len(facts)
    n_ctrl = 3 if args.quick else 10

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
    lob, lnb = len(old_block), len(new_block)

    # ---- corpus layout: one DISJOINT segment per (cell, thread) ----
    # segment = [prefix FILLER][old-block replacement lob][gap1 g1][gap2 g2][slack 512]
    seg_sizes = [FILLER + lob + g1 + g2 + 512 for (g1, g2) in cells for _ in range(threads)]
    ctrl_seg = [1024 + len(old_stmt[i]) + d + 64
                for i in range(n_ctrl) for d in CTRL_DISTANCES]
    total = sum(seg_sizes) + sum(ctrl_seg) + 1024
    base = get_corpus(tok, total)
    assert len(base) >= total, f"corpus shortfall: {len(base)} < {total}"
    print(f"corpus: {len(base)} tokens (train split, disjoint per cell x thread); "
          f"{n_facts} facts; cells={cells}; threads={threads}; attn layers={attn_layers}",
          flush=True)

    def filler(n, off):
        seg = base[off:off + n]
        assert len(seg) == n, f"filler shortfall: wanted {n} at off {off}, got {len(seg)}"
        return seg

    def prefill(seq):
        cache = None
        with torch.no_grad():
            for s in range(0, len(seq), CHUNK):
                out = model(seq[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True,
                            past_key_values=cache)
                cache = out.past_key_values
        return cache

    def summarize(rows):
        return {"new_wins_share": sum(r["new_wins"] for r in rows) / n_facts,
                "mean_margin": sum(r["margin_new_minus_old"] for r in rows) / n_facts}

    results = {"cells": [], "clear_control": [],
               "meta": {"n_facts": n_facts, "cells": [list(c) for c in cells],
                        "threads": threads, "arms": ARMS, "dtype": "float32",
                        "quick": args.quick, "attn_layers": attn_layers,
                        "ctrl_distances": CTRL_DISTANCES,
                        "corpus": "wikitext-103-raw-v1 train, disjoint per (cell,thread)"}}
    out_path = os.path.join(RESULTS, "exp21_u2_causal.json")

    cursor = 0
    for (g1, g2) in cells:
        cell = {"gap1": g1, "gap2": g2, "threads": []}
        print(f"\ncell g1={g1} g2={g2}", flush=True)
        for t in range(threads):
            seg0 = cursor
            cursor += FILLER + lob + g1 + g2 + 512
            a_off = seg0                 # prefix filler (both threads)
            b_off = a_off + FILLER       # old-block replacement filler (replay thread)
            c_off = b_off + lob          # gap1 filler (both threads)
            e_off = c_off + g1           # gap2 filler (both threads)

            # sequence positions (identical in both threads)
            ob_pos = FILLER
            g1_pos = FILLER + lob
            nb_pos = g1_pos + g1
            g2_pos = nb_pos + lnb
            old_pos_ranges = [(ob_pos + x, ob_pos + y) for (x, y) in old_ranges]
            new_pos_ranges = [(nb_pos + x, nb_pos + y) for (x, y) in new_ranges]

            seq = torch.cat([filler(FILLER, a_off), old_block, filler(g1, c_off),
                             new_block, filler(g2, e_off)])
            cache = prefill(seq)
            seq_r = torch.cat([filler(FILLER, a_off), filler(lob, b_off), filler(g1, c_off),
                               new_block, filler(g2, e_off)])
            cache_r = prefill(seq_r)
            assert len(seq) == len(seq_r)

            # ---- edit builders ----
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

            def make_transplant(layers):
                """Copy the replay (cold-written) keys into the baseline thread's
                new-statement slots. Positions align by construction."""
                def edit(cc):
                    for L in layers:
                        K = cc.key_cache[L]
                        Kr = cache_r.key_cache[L]
                        assert K.shape == Kr.shape, (K.shape, Kr.shape)
                        for (n0, n1) in new_pos_ranges:
                            K[:, :, n0:n1] = Kr[:, :, n0:n1]
                return edit

            edits = {"baseline": None,
                     "redirect_values": make_redirect_values(),
                     "transplant_l4": make_transplant([4]),
                     "transplant_l9": make_transplant([9]),
                     "transplant_both": make_transplant(attn_layers)}

            tr = {"thread": t, "thread_len": int(len(seq)), "seg0": int(seg0),
                  "arms": {}, "coldwarm": []}
            for arm in ("baseline", "redirect_values", "transplant_l4",
                        "transplant_l9", "transplant_both"):
                rows = []
                for i in range(n_facts):
                    ed = edits[arm]
                    if arm == "baseline":
                        lp_old, r_old, cap = score_value(model, cache, config, q_prompt[i],
                                                         old_val[i], capture=True)
                    else:
                        lp_old, r_old, cap = score_value(model, cache, config, q_prompt[i],
                                                         old_val[i], edit=ed)
                    lp_new, r_new, _ = score_value(model, cache, config, q_prompt[i],
                                                   new_val[i], edit=ed)
                    rows.append({"fact": i, "lp_old": lp_old, "lp_new": lp_new,
                                 "rank_old": r_old, "rank_new": r_new,
                                 "margin_new_minus_old": lp_new - lp_old,
                                 "new_wins": bool(lp_new > lp_old)})

                    # cold-vs-warm WITH NULLS: same captured query, four spans,
                    # each scored in the baseline (warm) and replay (cold) thread
                    if arm == "baseline" and cap is not None:
                        n0, n1 = new_pos_ranges[i]
                        L_i = n1 - n0
                        on0, on1 = new_pos_ranges[(i + 1) % n_facts]
                        gl = min(L_i, g1 - 16)
                        fl1 = (g1_pos + 8, g1_pos + 8 + gl)
                        fl2 = (g2_pos + 8, g2_pos + 8 + min(L_i, g2 - 16))
                        spans = {"own_new": (n0, n1), "other_new": (on0, on1),
                                 "gap1_filler": fl1, "gap2_filler": fl2}
                        cw = {"fact": i, "layers": {}}
                        for L in attn_layers:
                            _, q = cap[L]
                            qlast = q[0, :, -1].float()          # (H, d)
                            kb = cache.key_cache[L][0]           # (H, T, d)
                            kr = cache_r.key_cache[L][0]
                            per_span = {}
                            for sname, (s0, s1) in spans.items():
                                sb = (qlast.unsqueeze(1) * kb[:, s0:s1].float()).sum(-1).mean(-1) * scaling
                                sr = (qlast.unsqueeze(1) * kr[:, s0:s1].float()).sum(-1).mean(-1) * scaling
                                per_span[sname] = {"mean_baseline": float(sb.mean()),
                                                   "mean_replay": float(sr.mean()),
                                                   "warm_lt_cold": bool(sb.mean() < sr.mean())}
                            cw["layers"][str(L)] = per_span
                        tr["coldwarm"].append(cw)
                tr["arms"][arm] = {"summary": summarize(rows), "facts": rows}
                print(f"  t{t} {arm:16s}: new_wins={summarize(rows)['new_wins_share']:.3f} "
                      f"margin={summarize(rows)['mean_margin']:+.3f}", flush=True)

            # replay reference
            rows = []
            for i in range(n_facts):
                lp_old, r_old, _ = score_value(model, cache_r, config, q_prompt[i], old_val[i])
                lp_new, r_new, _ = score_value(model, cache_r, config, q_prompt[i], new_val[i])
                rows.append({"fact": i, "lp_old": lp_old, "lp_new": lp_new,
                             "rank_old": r_old, "rank_new": r_new,
                             "margin_new_minus_old": lp_new - lp_old,
                             "new_wins": bool(lp_new > lp_old)})
            tr["arms"]["replay_no_old"] = {"summary": summarize(rows), "facts": rows}
            print(f"  t{t} replay_no_old    : new_wins={summarize(rows)['new_wins_share']:.3f} "
                  f"margin={summarize(rows)['mean_margin']:+.3f}", flush=True)

            del cache, cache_r
            torch.cuda.empty_cache()
            cell["threads"].append(tr)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
        results["cells"].append(cell)

    # ---- recurrent-clear control at BOTH distances (64 = collapse distance) ----
    print("\n=== recurrent-clear control (single statement, distances "
          f"{CTRL_DISTANCES}) ===", flush=True)
    for i in range(n_ctrl):
        for d in CTRL_DISTANCES:
            seg0 = cursor
            cursor += 1024 + len(old_stmt[i]) + d + 64
            stmt = old_stmt[i]
            seq = torch.cat([filler(1024, seg0), stmt, filler(d, seg0 + 1024 + len(stmt))])
            cache = prefill(seq)
            cc = clone_cache(cache, config)
            for L in gdn_layers:
                if cc.recurrent_states[L] is not None:
                    cc.recurrent_states[L] = torch.zeros_like(cc.recurrent_states[L])
            lp_b, r_b, _ = score_value(model, cache, config, q_prompt[i], old_val[i])
            lp_c, r_c, _ = score_value(model, cc, config, q_prompt[i], old_val[i])
            results["clear_control"].append(
                {"fact": i, "distance": d, "lp_baseline": lp_b, "rank_baseline": r_b,
                 "lp_cleared": lp_c, "rank_cleared": r_c})
            print(f"  fact{i} d={d:5d}: base lp={lp_b:7.2f} rank={r_b:5d} | cleared "
                  f"lp={lp_c:7.2f} rank={r_c:5d}", flush=True)
            del cache, cc
            torch.cuda.empty_cache()
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    restore()

    # ---- decision summary ----
    summary = []
    for cell in results["cells"]:
        row = {"gap1": cell["gap1"], "gap2": cell["gap2"]}
        for arm in ARMS:
            vals = [tr["arms"][arm]["summary"]["new_wins_share"] for tr in cell["threads"]]
            row[arm + "_newwins_mean"] = sum(vals) / len(vals)
            row[arm + "_newwins_threads"] = vals
        # per-layer warm-minus-cold for each span class
        qk = {}
        for tr in cell["threads"]:
            for cw in tr["coldwarm"]:
                for L, spans in cw["layers"].items():
                    for sname, v in spans.items():
                        qk.setdefault((L, sname), []).append(
                            v["mean_baseline"] - v["mean_replay"])
        for (L, sname), vals in sorted(qk.items()):
            row[f"qk_L{L}_{sname}_warm_minus_cold"] = sum(vals) / len(vals)
        summary.append(row)
    results["decision_summary"] = summary
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== decision summary (newer-wins, mean over INDEPENDENT threads) ===", flush=True)
    for s in summary:
        print(f"  g1={s['gap1']:6d} g2={s['gap2']:6d}: "
              f"base={s['baseline_newwins_mean']:.2f} "
              f"redirV={s['redirect_values_newwins_mean']:.2f} "
              f"trL4={s['transplant_l4_newwins_mean']:.2f} "
              f"trL9={s['transplant_l9_newwins_mean']:.2f} "
              f"trBoth={s['transplant_both_newwins_mean']:.2f} "
              f"replay={s['replay_no_old_newwins_mean']:.2f}", flush=True)
        for L in attn_layers:
            print(f"    L{L} qk(warm-cold): "
                  f"own={s[f'qk_L{L}_own_new_warm_minus_cold']:+.3f} "
                  f"other={s[f'qk_L{L}_other_new_warm_minus_cold']:+.3f} "
                  f"gap1fill={s[f'qk_L{L}_gap1_filler_warm_minus_cold']:+.3f} "
                  f"gap2fill={s[f'qk_L{L}_gap2_filler_warm_minus_cold']:+.3f}", flush=True)
    print("\n=== clear control (rank_cleared>1 or big lp drop = clearing COSTS retrieval) ===",
          flush=True)
    for d in CTRL_DISTANCES:
        rows = [r for r in results["clear_control"] if r["distance"] == d]
        bad = sum(1 for r in rows if r["rank_cleared"] > 1)
        dlp = sum(r["lp_cleared"] - r["lp_baseline"] for r in rows) / len(rows)
        print(f"  d={d:5d}: rank>1 after clear: {bad}/{len(rows)}; mean dlp={dlp:+.2f}",
              flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
