"""Experiment 19 (U2): anatomy of a conflict, and the oracle arms.

Runs on U1's failing cells (gap2 >= 8K, where the older value wins) plus a
short-range cell to test the recurrent path. Separates the three explanations
from the stale-facts note:

  1. KEY SIDE   - the old slots match the question better. Redirecting or
                  dropping them should restore most of the margin.
  2. VALUE SIDE - the new statement was read with the old one in view, so its
                  slots carry a trace of the old value. Dropping the old slots
                  restores little; only replay with the old statement masked
                  works. THIS is the explanation that sinks the redirect table.
  3. RECURRENT  - the GDN states supply short-range recency. Clearing them just
                  before a close question should remove the advantage.

Arms per thread (all but replay are exact edits on clones of ONE prefilled cache):
  baseline            - unmodified cache
  oracle_retire       - drop the old statement's slots from both attention layers
  oracle_redirect     - overwrite old slots' k/v with the new statement's k/v
  oracle_reverse      - overwrite new slots' k/v with the old statement's k/v
                        (the answer should flip to the old value; if it does not,
                        the table is not controlling the answer)
  replay_no_old       - rebuild the thread with the old block MASKED (filler) and
                        re-prefill: the reference for "the old statement never
                        existed", positions preserved
  clear_recurrent     - zero all GDN recurrent states just before the question

The oracle-retire vs replay comparison is the one that can sink the redirect
table, so it is reported first.

Usage: exp19_u2_anatomy_oracle.py [--quick]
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
os.makedirs(RESULTS, exist_ok=True)

CHUNK = 2048
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Short-range cell (recurrent test) + U1's failing cells (gap2 >= 8K) + a
# passing control cell.
CELLS = [(1024, 64), (64, 8192), (64, 32768), (1024, 8192), (1024, 32768),
         (8192, 32768), (32768, 32768), (1024, 1024)]
ARMS = ["baseline", "oracle_retire", "oracle_redirect", "oracle_reverse",
        "replay_no_old", "clear_recurrent"]

# Populated by the patched eager attention during a forward.
_CAPTURED = {}


def install_capture(model):
    """Patch the module-level eager_attention_forward. Patching the registry does
    nothing for 'eager': get_interface('eager', default) returns the default, and
    that default is this very function resolved from the module globals on every
    forward (verified against transformers 5.15.1)."""
    mm = sys.modules[type(model).__module__]
    orig = mm.eager_attention_forward

    def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        out, w = orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)
        _CAPTURED[module.layer_idx] = w.detach()
        return out, w

    mm.eager_attention_forward = wrapped

    def restore():
        mm.eager_attention_forward = orig

    return restore


def get_corpus(tokenizer, max_tokens):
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


def score_value(model, cache, config, prompt_ids, value_ids, capture=False):
    """Teacher-forced log P(value | prompt) + rank of the value's first token.
    If capture, the attention weights from the PROMPT forward are returned as
    {layer_idx: (1,H,q_len,kv_len)} (captured before the value-prefix forward)."""
    cc = clone_cache(cache, config)
    captured = None
    with torch.no_grad():
        _CAPTURED.clear()
        o = model(prompt_ids.unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
        if capture:
            captured = {L: w.detach().clone() for L, w in _CAPTURED.items()}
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
    restore = install_capture(model)

    cells = CELLS[:2] if args.quick else CELLS
    facts = FACTS[:5] if args.quick else FACTS
    n_facts = len(facts)

    # Pre-tokenize statements and questions (identical to exp18), tracking the
    # per-fact token range inside each block so anatomy can align by fact.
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
    max_off = 1024 + 4096 * len(cells) + len(old_block) + len(new_block) + max_g1 + max_g2 + 512
    base = get_corpus(tok, max_off + 4096)
    print(f"corpus: {len(base)} tokens; {n_facts} facts; cells={cells}; "
          f"attn layers={attn_layers}; blocks old={len(old_block)} new={len(new_block)}", flush=True)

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

    def summarize(rows):
        return {"new_wins_share": sum(r["new_wins"] for r in rows) / n_facts,
                "mean_margin": sum(r["margin_new_minus_old"] for r in rows) / n_facts}

    def score_all(cache, old_pos_ranges=None, new_pos_ranges=None):
        """Score both values for every fact from (a clone of) cache. If the
        per-fact position ranges are given, also record per-fact attention
        anatomy at the question's last token (from the old-value prompt pass)."""
        rows, anatomy = [], ([] if old_pos_ranges is not None else None)
        for i in range(n_facts):
            capture = old_pos_ranges is not None
            lp_old, r_old, cap = score_value(model, cache, config, q_prompt[i], old_val[i], capture=capture)
            if capture and cap is not None:
                fa = {"fact": i, "layers": {}}
                for L in attn_layers:
                    w = cap.get(L)
                    if w is None:
                        continue
                    wq = w[0, :, -1].float()  # (H, kv_len) at the last question token
                    o0, o1 = old_pos_ranges[i]
                    n0, n1 = new_pos_ranges[i]
                    fa["layers"][str(L)] = {
                        "mass_old": float(wq[:, o0:o1].sum(-1).mean()),
                        "mass_new": float(wq[:, n0:n1].sum(-1).mean()),
                        "mass_old_per_head": [float(x) for x in wq[:, o0:o1].sum(-1)],
                        "mass_new_per_head": [float(x) for x in wq[:, n0:n1].sum(-1)]}
                anatomy.append(fa)
            lp_new, r_new, _ = score_value(model, cache, config, q_prompt[i], new_val[i])
            rows.append({"fact": i, "lp_old": lp_old, "lp_new": lp_new,
                         "rank_old": r_old, "rank_new": r_new,
                         "margin_new_minus_old": lp_new - lp_old,
                         "new_wins": bool(lp_new > lp_old)})
        return rows, anatomy

    results = {"cells": [], "meta": {"n_facts": n_facts, "cells": [list(c) for c in cells],
                                      "arms": ARMS, "dtype": "float32", "quick": args.quick,
                                      "attn_layers": attn_layers}}
    foff = 1024
    for (g1, g2) in cells:
        ob_off = FILLER
        nb_off = FILLER + len(old_block) + g1
        old_pos_ranges = [(ob_off + a, ob_off + b) for (a, b) in old_ranges]
        new_pos_ranges = [(nb_off + a, nb_off + b) for (a, b) in new_ranges]
        gap1_off = foff + len(old_block)
        gap2_off = foff + len(old_block) + g1 + len(new_block)

        seq = torch.cat([filler(FILLER, 0), old_block, filler(g1, gap1_off),
                         new_block, filler(g2, gap2_off)])
        cache = prefill(seq)
        cell = {"gap1": g1, "gap2": g2, "thread_len": int(len(seq)), "arms": {},
                "anatomy": None, "pairs": []}
        print(f"\ncell g1={g1} g2={g2} len={len(seq)}", flush=True)

        # ---- baseline (with per-fact anatomy capture) ----
        rows, anatomy = score_all(cache, old_pos_ranges, new_pos_ranges)
        cell["arms"]["baseline"] = {"summary": summarize(rows), "facts": rows}
        cell["anatomy"] = anatomy
        print(f"  baseline: new_wins={summarize(rows)['new_wins_share']:.3f} "
              f"margin={summarize(rows)['mean_margin']:+.3f}", flush=True)

        # per-fact slot key/value cosines (old statement vs new statement)
        for L in attn_layers:
            Kc = cache.key_cache[L][0]   # (H, T, d)
            Vc = cache.value_cache[L][0]
            kcos_f, vcos_f = [], []
            for i in range(n_facts):
                o0, o1 = old_pos_ranges[i]
                n0, n1 = new_pos_ranges[i]
                ok = Kc[:, o0:o1].reshape(-1, Kc.shape[-1]).mean(0)
                nk = Kc[:, n0:n1].reshape(-1, Kc.shape[-1]).mean(0)
                ov = Vc[:, o0:o1].reshape(-1, Vc.shape[-1]).mean(0)
                nv = Vc[:, n0:n1].reshape(-1, Vc.shape[-1]).mean(0)
                kcos_f.append(float(F.cosine_similarity(ok, nk, dim=0)))
                vcos_f.append(float(F.cosine_similarity(ov, nv, dim=0)))
            cell["pairs"].append({"layer": L,
                                  "mean_key_cos": float(sum(kcos_f) / n_facts),
                                  "mean_value_cos": float(sum(vcos_f) / n_facts),
                                  "per_fact_key_cos": kcos_f,
                                  "per_fact_value_cos": vcos_f})
        # attach the per-fact margin into the anatomy for the "logit gap" column
        for fa, row in zip(anatomy, rows):
            fa["margin_new_minus_old"] = row["margin_new_minus_old"]

        # ---- oracle arms: exact KV edits on cache clones ----
        def edit_cache(mode):
            cc = clone_cache(cache, config)
            all_old = set()
            for (a, b) in old_pos_ranges:
                all_old.update(range(a, b))
            for L in attn_layers:
                K, V = cc.key_cache[L], cc.value_cache[L]
                if mode == "retire":
                    keep = [j for j in range(K.shape[2]) if j not in all_old]
                    idx_t = torch.tensor(keep, device=K.device, dtype=torch.long)
                    cc.key_cache[L] = K.index_select(2, idx_t)
                    cc.value_cache[L] = V.index_select(2, idx_t)
                else:
                    # redirect/reverse operate per aligned fact on the value tokens'
                    # span; here we swap the whole statement spans (length-matched by
                    # truncating to the shorter statement per fact).
                    for i in range(n_facts):
                        o0, o1 = old_pos_ranges[i]
                        n0, n1 = new_pos_ranges[i]
                        n = min(o1 - o0, n1 - n0)
                        op = torch.arange(o0, o0 + n, device=K.device)
                        np_ = torch.arange(n0, n0 + n, device=K.device)
                        if mode == "redirect":   # old slots take new k/v
                            K[:, :, op] = K[:, :, np_]
                            V[:, :, op] = V[:, :, np_]
                        elif mode == "reverse":  # new slots take old k/v
                            K[:, :, np_] = K[:, :, op]
                            V[:, :, np_] = V[:, :, op]
            return cc

        for arm, mode in (("oracle_retire", "retire"), ("oracle_redirect", "redirect"),
                          ("oracle_reverse", "reverse")):
            rows, _ = score_all(edit_cache(mode))
            cell["arms"][arm] = {"summary": summarize(rows), "facts": rows}
            print(f"  {arm}: new_wins={summarize(rows)['new_wins_share']:.3f} "
                  f"margin={summarize(rows)['mean_margin']:+.3f}", flush=True)

        # ---- clear recurrent states ----
        cc = clone_cache(cache, config)
        for L in gdn_layers:
            if cc.recurrent_states[L] is not None:
                cc.recurrent_states[L] = torch.zeros_like(cc.recurrent_states[L])
        rows, _ = score_all(cc)
        cell["arms"]["clear_recurrent"] = {"summary": summarize(rows), "facts": rows}
        print(f"  clear_recurrent: new_wins={summarize(rows)['new_wins_share']:.3f} "
              f"margin={summarize(rows)['mean_margin']:+.3f}", flush=True)

        # ---- replay reference: mask the old block (filler), re-prefill ----
        seq_r = torch.cat([filler(FILLER, 0), filler(len(old_block), foff),
                           filler(g1, gap1_off), new_block, filler(g2, gap2_off)])
        cache_r = prefill(seq_r)
        rows, _ = score_all(cache_r)
        cell["arms"]["replay_no_old"] = {"summary": summarize(rows), "facts": rows,
                                         "thread_len": int(len(seq_r))}
        print(f"  replay_no_old: new_wins={summarize(rows)['new_wins_share']:.3f} "
              f"margin={summarize(rows)['mean_margin']:+.3f}", flush=True)
        del cache, cache_r
        torch.cuda.empty_cache()

        results["cells"].append(cell)
        with open(os.path.join(RESULTS, "exp19_u2_anatomy_oracle.json"), "w") as f:
            json.dump(results, f, indent=2)
        foff += 4096

    restore()

    # ---- decision summary ----
    def fmt(x):
        return "n/a" if x is None else f"{x:.2f}"

    summary = []
    for cell in results["cells"]:
        b = cell["arms"]["baseline"]["summary"]["mean_margin"]
        rp = cell["arms"]["replay_no_old"]["summary"]["mean_margin"]
        rec = {}
        for arm in ("oracle_retire", "oracle_redirect"):
            m = cell["arms"][arm]["summary"]["mean_margin"]
            rec[arm] = (m - b) / (rp - b) if abs(rp - b) > 1e-6 else None
        rev = cell["arms"]["oracle_reverse"]["summary"]
        clr = cell["arms"]["clear_recurrent"]["summary"]
        summary.append({
            "gap1": cell["gap1"], "gap2": cell["gap2"],
            "baseline_margin": b, "replay_margin": rp,
            "retire_margin": cell["arms"]["oracle_retire"]["summary"]["mean_margin"],
            "redirect_margin": cell["arms"]["oracle_redirect"]["summary"]["mean_margin"],
            "retire_recovery_of_replay": rec["oracle_retire"],
            "redirect_recovery_of_replay": rec["oracle_redirect"],
            "reverse_new_wins": rev["new_wins_share"], "reverse_margin": rev["mean_margin"],
            "clear_recurrent_margin": clr["mean_margin"],
            "clear_recurrent_new_wins": clr["new_wins_share"],
        })
    results["decision_summary"] = summary
    with open(os.path.join(RESULTS, "exp19_u2_anatomy_oracle.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== decision summary (margins are mean log P(new) - log P(old)) ===", flush=True)
    for s in summary:
        print(f"  g1={s['gap1']:6d} g2={s['gap2']:6d}: base={s['baseline_margin']:+.2f} "
              f"retire={s['retire_margin']:+.2f} redirect={s['redirect_margin']:+.2f} "
              f"replay={s['replay_margin']:+.2f} rev_newwins={s['reverse_new_wins']:.2f} "
              f"clrR_newwins={s['clear_recurrent_new_wins']:.2f} "
              f"| retire_rec={fmt(s['retire_recovery_of_replay'])} "
              f"redirect_rec={fmt(s['redirect_recovery_of_replay'])}", flush=True)
    print("wrote", os.path.join(RESULTS, "exp19_u2_anatomy_oracle.json"), flush=True)


if __name__ == "__main__":
    main()
