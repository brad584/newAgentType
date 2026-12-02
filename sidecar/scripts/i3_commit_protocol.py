"""I3: per-sentence commit against whole-request prefill against re-prefill.

Test-plan item I3 (Sidecar management interface: research basis, verification
and test plan).  The design's motivating example: a request that says
"Bob moved to Hamburg. Where does Bob live?" prefilled whole computes the
question's tokens BEFORE the supersede is committed, so their keys, values and
recurrent states carry the old value's influence.  Three arms, one fact per
thread, oracle supersede (detection is I4's job), redirect overlay committed
after the update sentence (the mechanism I2 verified):

  A whole-request   prefill [update sentence + question] in one pass, no
                    overlay: the supersede arrives too late.  Shows the
                    contamination the protocol exists to avoid.
  B per-sentence    prefill the update sentence, commit the overlay, prefill
                    the question with the overlay active.  The design's
                    protocol.
  C whole + re-prefill
                    prefill the request whole (discarded), restore the
                    request-boundary checkpoint, re-prefill the update
                    sentence, commit, re-prefill the question.  The design's
                    stated alternative ("costs at most the rest of the
                    request").

Pass condition (I3): B == C on the question positions within fp32 tolerance;
cost of each arm reported (wall time per phase, cuda-synchronised).  Also
records A vs B (contamination size, newer-wins per arm).

Thread layout (single fact, scattered-style):
    filler(256) + old_stmt + "\n" + gap1 filler + [request: new_stmt + "\n" + q_prompt]

Cells: gap1 in {64, 1024, 8192}; question immediately after the update
(same request, the design's case).  10 facts per cell.

Usage: i3_commit_protocol.py [--quick]
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp18_u1_update_resolution import FACTS, FILLER  # noqa: E402
from i2_overlay_equivalence import (_OVERLAY, install_overlay_forward, load_hf_token,
                                    clone_cache)  # noqa: E402

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))

CHUNK = 2048
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GAPS1 = [64, 1024, 8192]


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

    gaps = GAPS1[:1] if args.quick else GAPS1
    facts = FACTS[:3] if args.quick else FACTS
    n_facts = len(facts)

    old_stmt, new_stmt, q_prompt, old_val, new_val = [], [], [], [], []
    for prefix, ov, nv in facts:
        old_stmt.append(tok(prefix + ov + ".", return_tensors="pt").input_ids[0])
        new_stmt.append(tok(prefix + nv + ".", return_tensors="pt").input_ids[0])
        q_prompt.append(tok(prefix, return_tensors="pt").input_ids[0])
        old_val.append(tok(ov, return_tensors="pt").input_ids[0])
        new_val.append(tok(nv, return_tensors="pt").input_ids[0])
    sep = tok("\n", return_tensors="pt").input_ids[0]

    max_g1 = max(gaps)
    per_fact = FILLER + 64 + max_g1 + 256   # generous per-fact corpus budget
    base_corpus = get_corpus(tok, n_facts * len(gaps) * per_fact + 1024)
    print(f"corpus: {len(base_corpus)} tokens; {n_facts} facts; gaps1={gaps}; "
          f"attn layers={attn_layers}", flush=True)

    def filler(n, off):
        seg = base_corpus[off:off + n]
        assert len(seg) == n, f"filler shortfall: wanted {n} at off {off}, got {len(seg)}"
        return seg

    def timed_forward(ids_seq, cache):
        """One forward pass, cuda-synchronised wall time. Returns (out, seconds)."""
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(ids_seq.unsqueeze(0).to(device), use_cache=True, past_key_values=cache)
        torch.cuda.synchronize()
        return out, time.perf_counter() - t0

    def prefill_timed(seq, cache=None):
        total = 0.0
        for s in range(0, len(seq), CHUNK):
            out, dt = timed_forward(seq[s:s + CHUNK], cache)
            cache = out.past_key_values
            total += dt
        return cache, total

    def margin_from_logits(lg, i):
        lsm = F.log_softmax(lg.float(), dim=-1)
        o0, n0 = int(old_val[i][0]), int(new_val[i][0])
        lp_old, lp_new = float(lsm[o0]), float(lsm[n0])
        rank_old = int((lg > lg[o0]).sum()) + 1
        rank_new = int((lg > lg[n0]).sum()) + 1
        return {"lp_old": lp_old, "lp_new": lp_new, "rank_old": rank_old,
                "rank_new": rank_new, "margin": lp_new - lp_old,
                "new_wins": bool(lp_new > lp_old)}

    results = {"cells": [], "meta": {"n_facts": n_facts, "gaps1": gaps, "arms": ["A_whole", "B_per_sentence", "C_reprefill"],
                                     "dtype": "float32", "quick": args.quick,
                                     "attn_layers": attn_layers,
                                     "corpus": "wikitext-103-raw-v1 train"}}
    out_path = os.path.join(RESULTS, "i3_commit_protocol.json")

    worst_bc = 0.0
    n_bc_bad = 0
    n_bc = 0

    for g1 in gaps:
        cell = {"gap1": g1, "facts": [], "time_totals": {}}
        print(f"\ncell gap1={g1}", flush=True)
        tA = tB = tC = 0.0
        for i in range(n_facts):
            foff = ((gaps.index(g1)) * n_facts + i) * per_fact
            old0 = FILLER
            base_len = FILLER + len(old_stmt[i]) + len(sep) + g1
            new0 = base_len                       # update sentence start
            stmt_end = new0 + len(new_stmt[i]) + len(sep)
            q0 = stmt_end                         # question start

            base_seq = torch.cat([filler(FILLER, foff), old_stmt[i], sep,
                                  filler(g1, foff + FILLER + 64)])
            assert len(base_seq) == base_len
            req_seq = torch.cat([new_stmt[i], sep, q_prompt[i]])

            # overlay: redirect old statement span -> new statement span (exp20 rule)
            n_red = min(len(old_stmt[i]), len(new_stmt[i]))
            def set_overlay():
                for L in attn_layers:
                    _OVERLAY["redirect"][L] = [(old0, n_red, new0)]
            def clear_overlay():
                _OVERLAY["bias"].clear(); _OVERLAY["redirect"].clear()

            # ---- base prefill + request-boundary checkpoint ----
            clear_overlay()
            cache_base, t_base = prefill_timed(base_seq)
            ckpt = clone_cache(cache_base, config)

            # ---- arm A / C step 1: whole-request prefill, no overlay ----
            clear_overlay()
            outA, tA1 = timed_forward(req_seq.to(device), clone_cache(ckpt, config))
            lgA = outA.logits[0, -1].float().cpu()
            qlogits_A = outA.logits[0, len(new_stmt[i]) + len(sep):].float().cpu()

            # ---- arm B: per-sentence commit ----
            clear_overlay()
            cacheB = clone_cache(ckpt, config)
            outB1, tB1 = timed_forward(torch.cat([new_stmt[i], sep]).to(device), cacheB)
            set_overlay()                          # commit after the update sentence
            outB2, tB2 = timed_forward(q_prompt[i].to(device), outB1.past_key_values)
            clear_overlay()
            lgB = outB2.logits[0, -1].float().cpu()
            qlogits_B = outB2.logits[0].float().cpu()

            # ---- arm C: restore, re-prefill sentence, commit, re-prefill question ----
            clear_overlay()
            cacheC = clone_cache(ckpt, config)     # whole-request pass already done (tA1)
            outC1, tC1 = timed_forward(torch.cat([new_stmt[i], sep]).to(device), cacheC)
            set_overlay()
            outC2, tC2 = timed_forward(q_prompt[i].to(device), outC1.past_key_values)
            clear_overlay()
            lgC = outC2.logits[0, -1].float().cpu()
            qlogits_C = outC2.logits[0].float().cpu()

            # ---- B vs C equivalence on question positions ----
            assert qlogits_B.shape == qlogits_C.shape
            d_bc = float((qlogits_B - qlogits_C).abs().max())
            top1_bc = float((qlogits_B.argmax(-1) == qlogits_C.argmax(-1)).float().mean())
            worst_bc = max(worst_bc, d_bc)
            n_bc += 1
            ok_bc = d_bc < 1e-3 and top1_bc == 1.0
            if not ok_bc:
                n_bc_bad += 1

            mA, mB, mC = margin_from_logits(lgA, i), margin_from_logits(lgB, i), margin_from_logits(lgC, i)
            d_ab = float((qlogits_A - qlogits_B).abs().max())

            tA += tA1; tB += t_base + tB1 + tB2; tC += t_base + tA1 + tC1 + tC2
            cell["facts"].append({
                "fact": i, "base_len": base_len, "q_len": int(len(q_prompt[i])),
                "B_vs_C": {"max_abs_logit_diff": d_bc, "top1_agreement": top1_bc, "ok": ok_bc},
                "A_vs_B_max_abs_logit_diff": d_ab,
                "margins": {"A_whole": mA, "B_per_sentence": mB, "C_reprefill": mC},
                "times_s": {"base_prefill": t_base, "A_request": tA1,
                            "B_stmt": tB1, "B_question": tB2,
                            "C_stmt": tC1, "C_question": tC2},
            })
            print(f"  fact {i}: B==C d={d_bc:.2e} top1={top1_bc:.3f} | A-vs-B d={d_ab:.2e} | "
                  f"new_wins A={mA['new_wins']} B={mB['new_wins']} C={mC['new_wins']} | "
                  f"margin A={mA['margin']:+.2f} B={mB['margin']:+.2f}", flush=True)

        cell["time_totals"] = {"A_whole": tA, "B_per_sentence": tB, "C_reprefill": tC}
        cell["summary"] = {
            "new_wins_share": {arm: sum(f["margins"][arm]["new_wins"] for f in cell["facts"]) / n_facts
                               for arm in ("A_whole", "B_per_sentence", "C_reprefill")},
            "mean_margin": {arm: sum(f["margins"][arm]["margin"] for f in cell["facts"]) / n_facts
                            for arm in ("A_whole", "B_per_sentence", "C_reprefill")},
        }
        results["cells"].append(cell)
        results["summary"] = {"worst_B_vs_C_diff": worst_bc, "n_compared": n_bc,
                              "n_B_vs_C_bad": n_bc_bad, "passed": n_bc_bad == 0}
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    restore_overlay()
    print(f"\n=== I3 summary ===")
    print(f"  B vs C: {n_bc} comparisons, {n_bc_bad} bad, worst max-abs logit diff {worst_bc:.3e}")
    print(f"  I3 PASS CONDITION (per-sentence commit matches re-prefill): "
          f"{'PASS' if n_bc_bad == 0 else 'FAIL'}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
