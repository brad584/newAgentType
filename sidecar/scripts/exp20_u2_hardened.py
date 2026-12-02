"""Experiment 20 (U2, hardened): answers the five qualifications raised on exp19.

1. BASELINE INSTABILITY. All 30 facts in an exp19 cell shared one thread and one
   filler text, so a cell was one trial, not thirty. Here every cell runs on
   THREADS=3 disjoint filler texts (wikitext TRAIN split; exps 18/19 used the
   validation split), so each cell reports a mean and spread over threads.
2. THE PROPOSED TABLE FORM. Exp19's redirect overwrote keys AND values, making
   the new statement appear twice. The table keeps the old keys and swaps only
   the values (read computes o = sum p_i v_sigma(i)). Arm `redirect_values`
   does exactly that; `redirect_kv` is kept for comparison.
3. WHY THE OLD ENTRY OUTSCORES THE NEW. Cold-vs-warm address check: capture the
   question's last query vector and score it against the NEW statement's slots
   in the baseline thread (written warm, with the old statement in view) and in
   the replay thread (written cold, old statement masked). If warm writing
   shifted the new entry's address, q.k is lower in the baseline thread.
4. RECURRENT-CLEAR CONTROL. Single-statement threads (one fact, close question):
   clearing the GDN states must not damage retrieval of the only stated value.
5. PER-FACT RETIREMENT. Exp19 retired all 30 old statements at once. Arm
   `retire_one` retires only the queried fact's old statement - the realistic
   case, and the test of whether a per-slot mask bit suffices.

Usage: exp20_u2_hardened.py [--quick]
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

CELLS = [(1024, 64), (64, 8192), (64, 32768), (1024, 8192), (1024, 32768),
         (8192, 32768), (32768, 32768), (1024, 1024)]
ARMS = ["baseline", "retire_all", "retire_one", "redirect_values", "redirect_kv",
        "replay_no_old"]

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
    eager_attention_forward (the registry returns this very default for
    'eager'; verified on transformers 5.15.1)."""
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
    n_ctrl = 5 if args.quick else 10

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
    ctrl_region = 1024 + n_ctrl * 16384 + 8192 + 512
    base = get_corpus(tok, threads * per_thread + ctrl_region)
    print(f"corpus: {len(base)} tokens (train split); {n_facts} facts; cells={cells}; "
          f"threads={threads}; attn layers={attn_layers}", flush=True)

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

    # ---- edit builders (exact KV surgery on a clone) ----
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

    def make_redirect(values_only):
        def edit(cc):
            for L in attn_layers:
                K, V = cc.key_cache[L], cc.value_cache[L]
                for i in range(n_facts):
                    o0, o1 = old_pos_ranges[i]
                    n0, n1 = new_pos_ranges[i]
                    n = min(o1 - o0, n1 - n0)
                    op = torch.arange(o0, o0 + n, device=K.device)
                    np_ = torch.arange(n0, n0 + n, device=K.device)
                    if not values_only:
                        K[:, :, op] = K[:, :, np_]
                    V[:, :, op] = V[:, :, np_]
        return edit

    results = {"cells": [], "single_statement": [],
               "meta": {"n_facts": n_facts, "cells": [list(c) for c in cells],
                        "threads": threads, "arms": ARMS, "dtype": "float32",
                        "quick": args.quick, "attn_layers": attn_layers,
                        "corpus": "wikitext-103-raw-v1 train"}}
    out_path = os.path.join(RESULTS, "exp20_u2_hardened.json")

    for (g1, g2) in cells:
        cell = {"gap1": g1, "gap2": g2, "threads": []}
        print(f"\ncell g1={g1} g2={g2}", flush=True)
        for t in range(threads):
            foff = t * per_thread + 1024  # corpus cursor for gap fillers this thread
            # KV-edit positions are SEQUENCE positions (independent of corpus offsets)
            ob_off = FILLER
            nb_off = FILLER + len(old_block) + g1
            old_pos_ranges = [(ob_off + a, ob_off + b) for (a, b) in old_ranges]
            new_pos_ranges = [(nb_off + a, nb_off + b) for (a, b) in new_ranges]
            gap1_off = foff + len(old_block)
            gap2_off = foff + len(old_block) + g1 + len(new_block)

            seq = torch.cat([filler(FILLER, foff - 1024), old_block, filler(g1, gap1_off),
                             new_block, filler(g2, gap2_off)])
            cache = prefill(seq)
            seq_r = torch.cat([filler(FILLER, foff - 1024), filler(len(old_block), foff),
                               filler(g1, gap1_off), new_block, filler(g2, gap2_off)])
            cache_r = prefill(seq_r)

            edits = {"baseline": None,
                     "retire_all": make_retire(old_pos_ranges),
                     "redirect_values": make_redirect(values_only=True),
                     "redirect_kv": make_redirect(values_only=False)}

            tr = {"thread": t, "thread_len": int(len(seq)), "arms": {}, "coldwarm": []}
            for arm in ("baseline", "retire_all", "redirect_values", "redirect_kv"):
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
                    # cold-vs-warm: score the captured question query against the
                    # NEW statement's slots in this thread vs the replay thread
                    if arm == "baseline" and cap is not None:
                        cw = {"fact": i, "layers": {}}
                        for L in attn_layers:
                            _, q = cap[L]
                            qlast = q[0, :, -1].float()          # (H, d)
                            kb = cache.key_cache[L][0]           # (H, T, d)
                            kr = cache_r.key_cache[L][0]
                            n0, n1 = new_pos_ranges[i]
                            sb = (qlast.unsqueeze(1) * kb[:, n0:n1].float()).sum(-1).mean(-1) * scaling
                            sr = (qlast.unsqueeze(1) * kr[:, n0:n1].float()).sum(-1).mean(-1) * scaling
                            cw["layers"][str(L)] = {"qk_new_baseline": [float(x) for x in sb],
                                                    "qk_new_replay": [float(x) for x in sr],
                                                    "mean_baseline": float(sb.mean()),
                                                    "mean_replay": float(sr.mean())}
                        tr["coldwarm"].append(cw)
                tr["arms"][arm] = {"summary": summarize(rows), "facts": rows}
                print(f"  t{t} {arm:16s}: new_wins={summarize(rows)['new_wins_share']:.3f} "
                      f"margin={summarize(rows)['mean_margin']:+.3f}", flush=True)

            # retire_one: per-fact retirement of only the queried fact's statement
            rows = []
            for i in range(n_facts):
                ed = make_retire([old_pos_ranges[i]])
                lp_old, r_old, _ = score_value(model, cache, config, q_prompt[i], old_val[i], edit=ed)
                lp_new, r_new, _ = score_value(model, cache, config, q_prompt[i], new_val[i], edit=ed)
                rows.append({"fact": i, "lp_old": lp_old, "lp_new": lp_new,
                             "rank_old": r_old, "rank_new": r_new,
                             "margin_new_minus_old": lp_new - lp_old,
                             "new_wins": bool(lp_new > lp_old)})
            tr["arms"]["retire_one"] = {"summary": summarize(rows), "facts": rows}
            print(f"  t{t} retire_one       : new_wins={summarize(rows)['new_wins_share']:.3f} "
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

    # ---- single-statement control for the recurrent-clear arm ----
    print("\n=== single-statement control (close question, gap2=64) ===", flush=True)
    for i in range(n_ctrl):
        foff = threads * per_thread + 1024 + i * 16384
        stmt = old_stmt[i]
        seq = torch.cat([filler(FILLER, foff), stmt, filler(1024, foff + 4096),
                         filler(64, foff + 8192)])
        cache = prefill(seq)
        cc = clone_cache(cache, config)
        for L in gdn_layers:
            if cc.recurrent_states[L] is not None:
                cc.recurrent_states[L] = torch.zeros_like(cc.recurrent_states[L])
        lp_b, r_b, _ = score_value(model, cache, config, q_prompt[i], old_val[i])
        lp_c, r_c, _ = score_value(model, cc, config, q_prompt[i], old_val[i])
        results["single_statement"].append(
            {"fact": i, "lp_baseline": lp_b, "rank_baseline": r_b,
             "lp_cleared": lp_c, "rank_cleared": r_c})
        print(f"  fact{i}: base lp={lp_b:7.2f} rank={r_b:5d} | cleared lp={lp_c:7.2f} "
              f"rank={r_c:5d}", flush=True)
        del cache, cc
        torch.cuda.empty_cache()

    restore()

    # ---- decision summary across threads ----
    summary = []
    for cell in results["cells"]:
        row = {"gap1": cell["gap1"], "gap2": cell["gap2"]}
        for arm in ARMS:
            vals = [tr["arms"][arm]["summary"]["new_wins_share"] for tr in cell["threads"]]
            row[arm + "_newwins_mean"] = sum(vals) / len(vals)
            row[arm + "_newwins_threads"] = vals
        # cold-vs-warm: mean (baseline - replay) q.k on the new slots
        d_all = []
        for tr in cell["threads"]:
            for cw in tr["coldwarm"]:
                for L, v in cw["layers"].items():
                    d_all.append(v["mean_baseline"] - v["mean_replay"])
        row["qk_new_warm_minus_cold_mean"] = sum(d_all) / len(d_all) if d_all else None
        summary.append(row)
    results["decision_summary"] = summary
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== decision summary (newer-wins, mean over threads; per-thread in JSON) ===",
          flush=True)
    for s in summary:
        print(f"  g1={s['gap1']:6d} g2={s['gap2']:6d}: "
              f"base={s['baseline_newwins_mean']:.2f} retAll={s['retire_all_newwins_mean']:.2f} "
              f"retOne={s['retire_one_newwins_mean']:.2f} "
              f"redirV={s['redirect_values_newwins_mean']:.2f} "
              f"redirKV={s['redirect_kv_newwins_mean']:.2f} "
              f"replay={s['replay_no_old_newwins_mean']:.2f} "
              f"| qk(warm-cold)={s['qk_new_warm_minus_cold_mean']:+.3f}", flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
