"""Experiment 22 (U2, layout + L9): is the address shift a repetition artefact,
and why does the L9 cold-key transplant hurt at short gap1?

PART A - REPETITION EFFECT. Exp21's new block repeats the old block's 30 prefixes
in the same order, so with short gap1 the model reads a near-copy of text it just
saw and copy-following heads could engage across the WHOLE block. That would
explain all three exp21 nulls (own ~ other, filler opposite, fade with gap1)
without any per-fact update detection. Layouts tested, each with its own disjoint
filler segments:
  ordered   - exp21 replication (new block = old block's prefixes, same order)
  shuffled  - new block's statement order permuted
  single    - ONE fact updated per thread; the other 29 statements restate the
              old values (also gives a restatement null for the shift)
  scattered - the 30 updates placed singly, evenly spaced, through the whole
              gap region (one sentence among unrelated text - the real-thread
              shape)
Per layout: baseline newer-wins, cold-vs-warm qk shift (own / other / filler),
and the L4 transplant arm (does the ~50% recovery survive a realistic layout?).
If the shift shrinks or becomes fact-specific under single/scattered, exp21's
"half the deficit" is partly a design artefact.

PART B - WHY L9 TRANSPLANT HURTS AT SHORT GAP1. Two hypotheses:
  1. DILUTION: mean q.k hides the softmax. Raising all 30 new statements' keys
     may pull the question's attention onto OTHER facts' new statements. Test:
     report attention mass on own_old / own_new / other_new / filler spans for
     every arm (last query row, mean over heads, per layer).
  2. BINDING MISMATCH: L9 keys and values were computed together from the same
     warm residual; key-only transplant breaks the pairing. Test: arm
     transplant_l9_kv transplants cold keys AND values together.
  Separation: transplant_l9_own / transplant_l9_own_kv transplant only the
  queried fact's slots. Own-only harmless + block harmful => dilution.
  Own-only also harmful => binding. kv arms stop the harm => binding.
At (32K,32K) the common-drift explanation predicts block-L9 transplant removes
a bonus every neighbour keeps: mass on own_new should fall relative to baseline
while neighbours hold theirs; the kv arm should not rescue it (drift, not
binding).

Usage: exp22_u2_layout_l9.py [--quick]
"""
import argparse
import json
import os
import random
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

LAYOUT_CELLS = [(64, 8192), (32768, 32768)]
DIAG_CELLS = [(64, 8192), (32768, 32768)]
DIAG_ARMS_SHORT = ["baseline", "transplant_l4", "transplant_l9", "transplant_l9_kv",
                   "transplant_l9_own", "transplant_l9_own_kv"]
DIAG_ARMS_LONG = ["baseline", "transplant_l9", "transplant_l9_kv"]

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

    threads = 1 if args.quick else THREADS
    facts = FACTS[:5] if args.quick else FACTS
    n_facts = len(facts)
    n_single = 2 if args.quick else 6          # single-update threads at short cell
    n_single_long = 1 if args.quick else 3     # ... and at long cell
    perm = list(range(n_facts))
    random.Random(0).shuffle(perm)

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
    shuffled_block, shuffled_ranges = build_block([new_stmt[j] for j in perm])
    assert len(shuffled_block) == lnb
    # single-update blocks: restate old values except one fact
    single_blocks, single_ranges = {}, {}
    for u in range(n_facts):
        stmts = [new_stmt[u] if j == u else old_stmt[j] for j in range(n_facts)]
        b, r = build_block(stmts)
        single_blocks[u], single_ranges[u] = b, r  # len(b) may differ from lnb;
        # the layout code absorbs the delta into the tail filler so every region
        # is exactly R = g1 + lnb + g2 tokens (positions stay comparable).

    # ---- thread specs: (cell, part, layout, thread_idx, upd_fact) ----
    specs = []
    for (g1, g2) in LAYOUT_CELLS:
        ns = n_single if g1 < 8192 else n_single_long
        layouts = (["ordered", "shuffled", "scattered"] if g1 < 8192
                   else ["ordered", "scattered"])
        for lay in layouts:
            for t in range(threads):
                specs.append((g1, g2, "layout", lay, t, None))
        for u in range(ns):
            specs.append((g1, g2, "layout", "single", u, u))
    for (g1, g2) in DIAG_CELLS:
        for t in range(threads):
            specs.append((g1, g2, "diag", "ordered", t, None))

    seg_len = {c: FILLER + lob + c[0] + lnb + c[1] + 512 for c in LAYOUT_CELLS}
    total = sum(seg_len[(g1, g2)] for (g1, g2, *_ ) in specs)
    base = get_corpus(tok, total)
    assert len(base) >= total, f"corpus shortfall: {len(base)} < {total}"
    print(f"corpus: {len(base)} tokens; {n_facts} facts; specs={len(specs)}; "
          f"perm={perm}", flush=True)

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
        return {"new_wins_share": sum(r["new_wins"] for r in rows) / len(rows),
                "mean_margin": sum(r["margin_new_minus_old"] for r in rows) / len(rows)}

    results = {"layout": [], "diag": [],
               "meta": {"n_facts": n_facts, "threads": threads, "perm": perm,
                        "dtype": "float32", "quick": args.quick,
                        "attn_layers": attn_layers, "n_single": n_single,
                        "n_single_long": n_single_long,
                        "corpus": "wikitext-103-raw-v1 train, disjoint per thread"}}
    out_path = os.path.join(RESULTS, "exp22_u2_layout_l9.json")

    cursor = 0
    for (g1, g2, part, layout, tidx, upd) in specs:
        seg0 = cursor
        cursor += seg_len[(g1, g2)]
        a_off = seg0
        b_off = a_off + FILLER          # old-block replacement (replay thread)
        c_off = b_off + lob             # gap-region filler source

        # ---- build the gap region (between old block and question) ----
        # sequence positions: old block at [FILLER, FILLER+lob); region starts at
        # reg_pos = FILLER + lob; question follows the region.
        reg_pos = FILLER + lob
        R = g1 + lnb + g2               # region length (same for every layout)
        if layout in ("ordered", "shuffled", "single"):
            # lazy selection: single_blocks[upd] must NOT be evaluated when
            # upd is None (ordered/shuffled threads)
            if layout == "ordered":
                blk, rng_src = new_block, new_ranges
            elif layout == "shuffled":
                blk, rng_src = shuffled_block, shuffled_ranges
            else:
                blk, rng_src = single_blocks[upd], single_ranges[upd]
            delta = len(blk) - lnb            # single blocks differ by a few tokens
            assert g2 - delta > 0
            region = torch.cat([filler(g1, c_off), blk,
                                filler(g2 - delta, c_off + g1 + len(blk))])
            fact_slots = {j: (reg_pos + g1 + x, reg_pos + g1 + y)
                          for j, (x, y) in enumerate(rng_src)}
            # for shuffled, slot j must map to the FACT placed at position j
            if layout == "shuffled":
                fact_slots = {perm[j]: (reg_pos + g1 + x, reg_pos + g1 + y)
                              for j, (x, y) in enumerate(rng_src)}
            null_spans = {"gap_filler": (reg_pos + 8, reg_pos + 8 + min(16, g1 - 16)),
                          "tail_filler": (reg_pos + g1 + lnb + 8,
                                          reg_pos + g1 + lnb + 24)}
        else:  # scattered
            spacing = R // n_facts
            assert spacing > 64, spacing
            parts, pos = [], 0
            fact_slots, null_spans = {}, {}
            for j in range(n_facts):
                s = new_stmt[j]
                chunk_len = spacing - len(s) - 1
                parts.append(s)
                parts.append(sep)
                parts.append(filler(chunk_len, c_off + pos + len(s) + 1))
                fact_slots[j] = (reg_pos + pos, reg_pos + pos + len(s))
                if j < n_facts - 1:
                    null_spans[f"mid{j}"] = (reg_pos + pos + len(s) + 9,
                                             reg_pos + pos + len(s) + 25)
                pos += spacing
            parts.append(filler(R - pos, c_off + pos))
            region = torch.cat(parts)
        assert len(region) == R, (len(region), R)

        old_pos_ranges = [(FILLER + x, FILLER + y) for (x, y) in old_ranges]
        seq = torch.cat([filler(FILLER, a_off), old_block, region])
        seq_r = torch.cat([filler(FILLER, a_off), filler(lob, b_off), region])
        assert len(seq) == len(seq_r) == FILLER + lob + R
        cache = prefill(seq)
        cache_r = prefill(seq_r)
        T = int(seq.shape[0])

        scored = [upd] if layout == "single" else list(range(n_facts))

        def other_slot(i):
            for j in scored:
                if j != i:
                    return fact_slots[j]
            return None

        def qk_shift(cap, i):
            """warm-minus-cold qk for own / other / filler spans, per layer."""
            out = {}
            L_i0, L_i1 = fact_slots[i]
            n = L_i1 - L_i0
            spans = {"own_new": (L_i0, L_i1)}
            oth = other_slot(i)
            if oth is not None:
                spans["other_new"] = (oth[0], oth[0] + min(n, oth[1] - oth[0]))
            for name, (s0, s1) in null_spans.items():
                if s1 - s0 >= 8:
                    spans[name] = (s0, min(s1, s0 + n))
            for L in attn_layers:
                _, q = cap[L]
                qlast = q[0, :, -1].float()
                kb = cache.key_cache[L][0]
                kr = cache_r.key_cache[L][0]
                per = {}
                for sname, (s0, s1) in spans.items():
                    sb = (qlast.unsqueeze(1) * kb[:, s0:s1].float()).sum(-1).mean(-1) * scaling
                    sr = (qlast.unsqueeze(1) * kr[:, s0:s1].float()).sum(-1).mean(-1) * scaling
                    per[sname] = float(sb.mean() - sr.mean())
                out[str(L)] = per
            return out

        def mass_from(cap, i):
            """attention mass (last query row, mean over heads) on spans."""
            spans = {"own_old": old_pos_ranges[i], "own_new": fact_slots[i]}
            oth = [fact_slots[j] for j in scored if j != i]
            out = {}
            for L in attn_layers:
                w, _ = cap[L]
                row = w[0, :, -1].float()          # (H, KV)
                per = {"own_old": float(row[:, spans["own_old"][0]:spans["own_old"][1]].sum(-1).mean()),
                       "own_new": float(row[:, spans["own_new"][0]:spans["own_new"][1]].sum(-1).mean())}
                if oth:
                    m = sum(float(row[:, s0:s1].sum(-1).mean()) for (s0, s1) in oth)
                    per["other_new_total"] = m
                per["prompt"] = float(row[:, T:].sum(-1).mean())
                out[str(L)] = per
            return out

        # ---- edits ----
        def make_transplant(layers, kv, own_only, i=None):
            def edit(cc):
                for L in layers:
                    K, Kr = cc.key_cache[L], cache_r.key_cache[L]
                    assert K.shape == Kr.shape
                    rngs = [fact_slots[i]] if own_only else [fact_slots[j] for j in scored]
                    for (n0, n1) in rngs:
                        K[:, :, n0:n1] = Kr[:, :, n0:n1]
                        if kv:
                            V, Vr = cc.value_cache[L], cache_r.value_cache[L]
                            V[:, :, n0:n1] = Vr[:, :, n0:n1]
            return edit

        def make_redirect_values():
            def edit(cc):
                for L in attn_layers:
                    V = cc.value_cache[L]
                    for i in scored:
                        o0, o1 = old_pos_ranges[i]
                        n0, n1 = fact_slots[i]
                        n = min(o1 - o0, n1 - n0)
                        V[:, :, o0:o0 + n] = V[:, :, n0:n0 + n]
            return edit

        if part == "layout":
            arms = {"baseline": None, "redirect_values": make_redirect_values(),
                    "transplant_l4": make_transplant([4], False, False)}
            rec = {"gap1": g1, "gap2": g2, "layout": layout, "thread": tidx,
                   "upd_fact": upd, "T": T, "arms": {}, "coldwarm": []}
            for arm, ed in arms.items():
                rows = []
                for i in scored:
                    cap_on = (arm == "baseline")
                    lp_old, r_old, cap = score_value(model, cache, config, q_prompt[i],
                                                     old_val[i], capture=cap_on, edit=ed)
                    lp_new, r_new, _ = score_value(model, cache, config, q_prompt[i],
                                                   new_val[i], edit=ed)
                    rows.append({"fact": i, "lp_old": lp_old, "lp_new": lp_new,
                                 "rank_old": r_old, "rank_new": r_new,
                                 "margin_new_minus_old": lp_new - lp_old,
                                 "new_wins": bool(lp_new > lp_old)})
                    if cap_on and cap is not None:
                        cw = qk_shift(cap, i)
                        cw["fact"] = i
                        rec["coldwarm"].append(cw)
                rec["arms"][arm] = {"summary": summarize(rows), "facts": rows}
                print(f"  [{part} {g1},{g2} {layout} t{tidx} u{upd}] {arm:16s}: "
                      f"wins={summarize(rows)['new_wins_share']:.3f} "
                      f"margin={summarize(rows)['mean_margin']:+.3f}", flush=True)
            results["layout"].append(rec)
        else:  # diag
            armspec = DIAG_ARMS_SHORT if g1 < 8192 else DIAG_ARMS_LONG
            rec = {"gap1": g1, "gap2": g2, "thread": tidx, "T": T, "arms": {}}
            for arm in armspec:
                if arm == "baseline":
                    ed_fn = lambda i: None
                elif arm == "transplant_l4":
                    ed_fn = lambda i: make_transplant([4], False, False)
                elif arm == "transplant_l9":
                    ed_fn = lambda i: make_transplant([9], False, False)
                elif arm == "transplant_l9_kv":
                    ed_fn = lambda i: make_transplant([9], True, False)
                elif arm == "transplant_l9_own":
                    ed_fn = lambda i: make_transplant([9], False, True, i)
                elif arm == "transplant_l9_own_kv":
                    ed_fn = lambda i: make_transplant([9], True, True, i)
                rows = []
                for i in scored:
                    ed = ed_fn(i)
                    lp_old, r_old, cap = score_value(model, cache, config, q_prompt[i],
                                                     old_val[i], capture=True, edit=ed)
                    lp_new, r_new, _ = score_value(model, cache, config, q_prompt[i],
                                                   new_val[i], edit=ed)
                    rows.append({"fact": i, "lp_old": lp_old, "lp_new": lp_new,
                                 "rank_old": r_old, "rank_new": r_new,
                                 "margin_new_minus_old": lp_new - lp_old,
                                 "new_wins": bool(lp_new > lp_old),
                                 "mass": mass_from(cap, i)})
                rec["arms"][arm] = {"summary": summarize(rows), "facts": rows}
                print(f"  [diag {g1},{g2} t{tidx}] {arm:20s}: "
                      f"wins={summarize(rows)['new_wins_share']:.3f} "
                      f"margin={summarize(rows)['mean_margin']:+.3f}", flush=True)
            results["diag"].append(rec)

        del cache, cache_r
        torch.cuda.empty_cache()
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    restore()

    # ---- decision summary ----
    print("\n=== PART A: layout summary (newer-wins mean over threads; per-thread in JSON) ===",
          flush=True)
    lay_sum = []
    for (g1, g2) in LAYOUT_CELLS:
        for layout in sorted({s[3] for s in specs if s[0] == g1 and s[2] == "layout"}):
            recs = [r for r in results["layout"]
                    if r["gap1"] == g1 and r["layout"] == layout]
            row = {"gap1": g1, "gap2": g2, "layout": layout, "n_threads": len(recs)}
            for arm in ("baseline", "redirect_values", "transplant_l4"):
                v = [r["arms"][arm]["summary"]["new_wins_share"] for r in recs]
                row[arm] = sum(v) / len(v)
                row[arm + "_threads"] = v
            # qk shift own/other, per layer
            for L in attn_layers:
                for sname in ("own_new", "other_new"):
                    vals = [cw[str(L)].get(sname) for r in recs for cw in r["coldwarm"]
                            if sname in cw[str(L)]]
                    row[f"qk_L{L}_{sname}"] = sum(vals) / len(vals) if vals else None
            lay_sum.append(row)
            print(f"  ({g1:5d},{g2:5d}) {layout:10s}: base={row['baseline']:.2f} "
                  f"redirV={row['redirect_values']:.2f} trL4={row['transplant_l4']:.2f} "
                  f"| qk L{attn_layers[0]} own={row[f'qk_L{attn_layers[0]}_own_new']} "
                  f"other={row[f'qk_L{attn_layers[0]}_other_new']}", flush=True)
    results["layout_summary"] = lay_sum

    print("\n=== PART B: diag summary (newer-wins + mass on own_new, per layer) ===", flush=True)
    diag_sum = []
    for (g1, g2) in DIAG_CELLS:
        recs = [r for r in results["diag"] if r["gap1"] == g1]
        for arm in (DIAG_ARMS_SHORT if g1 < 8192 else DIAG_ARMS_LONG):
            v = [r["arms"][arm]["summary"]["new_wins_share"] for r in recs]
            m9 = [f["mass"]["9"]["own_new"] for r in recs for f in r["arms"][arm]["facts"]]
            o9 = [f["mass"]["9"].get("other_new_total", 0.0) for r in recs
                  for f in r["arms"][arm]["facts"]]
            row = {"gap1": g1, "arm": arm, "newwins_mean": sum(v) / len(v),
                   "newwins_threads": v,
                   "mass_L9_own_new": sum(m9) / len(m9),
                   "mass_L9_other_new": sum(o9) / len(o9)}
            diag_sum.append(row)
            print(f"  ({g1:5d},{g2:5d}) {arm:20s}: wins={row['newwins_mean']:.2f} "
                  f"threads={[f'{x:.2f}' for x in v]} "
                  f"massL9 own={row['mass_L9_own_new']:.4f} "
                  f"other={row['mass_L9_other_new']:.4f}", flush=True)
    results["diag_summary"] = diag_sum
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
