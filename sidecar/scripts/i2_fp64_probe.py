"""I2 root-cause probe: are the retire-arm mismatches pure fp32 rounding?

The full I2 run showed 20/960 mismatches, ALL on retire arms, all lp diffs
<=1.5e-3, all rank flips +-1-2 among thousands, new_wins equal everywhere;
baseline and redirect bit-exact.  Hypothesis: index_select (surgery) and the
-inf additive mask (overlay) are mathematically identical (check C1, float64)
but differ in fp32 summation order / memory layout.

First attempt ran the whole model in float64 — FAILED: the fla triton kernels
reject fp64 (RMSNorm 'fp_downcast_rounding ... destination type is fp64').
The model cannot run in fp64.

This probe instead isolates the mechanism on REAL model data:
  1. run the thread in fp32 as usual, capture the question's last query at
     layers 4 and 9 (patched eager_attention_forward), and take the cached
     K/V rows;
  2. compute the attention read BOTH ways in fp32 and in fp64:
       surgery : index_select the kept rows, softmax over them
       overlay : full rows + additive -inf mask, softmax over all
  3. if the fp64 read diff is ~1e-15 while the fp32 read diff is ~1e-6, the
     mechanisms are identical and the end-to-end lp diffs are fp32 rounding
     amplified through 10 layers + lm_head.

Usage: i2_fp64_probe.py
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp18_u1_update_resolution import FACTS, FILLER  # noqa: E402
from i2_overlay_equivalence import load_hf_token, clone_cache  # noqa: E402

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))

CHUNK = 2048
G1, G2 = 1024, 1024
FACT_I = 11          # the worst fp32 mismatch case (d=1.46e-3, retire_all)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_CAPTURED = {}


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


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True,
                                                 dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "eager"
    config = model.config
    attn_layers = [i for i, t in enumerate(config.layer_types) if t == "full_attention"]
    scaling = config.head_dim ** -0.5
    restore_capture = install_capture(model)

    facts = FACTS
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

    per_thread = 1024 + len(old_block) + len(new_block) + G1 + G2 + 512
    base = get_corpus(tok, per_thread + 1024)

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

    foff = 1024
    ob_off = FILLER
    nb_off = FILLER + len(old_block) + G1
    old_pos_ranges = [(ob_off + a, ob_off + b) for (a, b) in old_ranges]
    gap1_off = foff + len(old_block)
    gap2_off = foff + len(old_block) + G1 + len(new_block)
    seq = torch.cat([filler(FILLER, foff - 1024), old_block, filler(G1, gap1_off),
                     new_block, filler(G2, gap2_off)])
    print(f"thread: {len(seq)} tokens, model fp32; probe cell ({G1},{G2}) fact {FACT_I} retire_all",
          flush=True)
    cache = prefill(seq)

    # capture the question's last query with the retire_all surgery applied
    doomed = set()
    for (a, b) in old_pos_ranges:
        doomed.update(range(a, b))
    doomed_sorted = sorted(doomed)
    cc = clone_cache(cache, config)
    for L in attn_layers:
        K, V = cc.key_cache[L], cc.value_cache[L]
        keep = torch.tensor([j for j in range(K.shape[2]) if j not in doomed],
                            device=K.device, dtype=torch.long)
        cc.key_cache[L] = K.index_select(2, keep)
        cc.value_cache[L] = V.index_select(2, keep)
    _CAPTURED.clear()
    with torch.no_grad():
        model(q_prompt[FACT_I].unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
    restore_capture()

    out = {"cell": [G1, G2], "fact": FACT_I, "arm": "retire_all",
           "fp32_end_to_end_diff_this_case": 1.462e-03, "layers": {}}
    worst64, worst32 = 0.0, 0.0
    for L in attn_layers:
        _, q = _CAPTURED[L]
        qlast = q[0, :, -1].float()                       # (H, d) question's last query
        K_full = cache.key_cache[L][0].float()            # (H, T, d) UNEDITED cache
        V_full = cache.value_cache[L][0].float()
        keep = torch.tensor([j for j in range(K_full.shape[1]) if j not in doomed],
                            device=device, dtype=torch.long)

        # fp32 reads, both mechanisms
        s32_surg = torch.einsum("hd,hnd->hn", qlast, K_full.index_select(1, keep)) * scaling
        p32_surg = torch.softmax(s32_surg, dim=-1)
        o32_surg = torch.einsum("hn,hnd->hd", p32_surg, V_full.index_select(1, keep))
        s32_ovl = torch.einsum("hd,hnd->hn", qlast, K_full) * scaling
        s32_ovl[:, doomed_sorted] = float("-inf")
        p32_ovl = torch.softmax(s32_ovl, dim=-1)
        o32_ovl = torch.einsum("hn,hnd->hd", p32_ovl, V_full)
        d32 = (o32_surg - o32_ovl).abs().max().item()

        # fp64 reads, both mechanisms
        q64, K64, V64 = qlast.double(), K_full.double(), V_full.double()
        s64_surg = torch.einsum("hd,hnd->hn", q64, K64.index_select(1, keep)) * scaling
        p64_surg = torch.softmax(s64_surg, dim=-1)
        o64_surg = torch.einsum("hn,hnd->hd", p64_surg, V64.index_select(1, keep))
        s64_ovl = torch.einsum("hd,hnd->hn", q64, K64) * scaling
        s64_ovl[:, doomed_sorted] = float("-inf")
        p64_ovl = torch.softmax(s64_ovl, dim=-1)
        o64_ovl = torch.einsum("hn,hnd->hd", p64_ovl, V64)
        d64 = (o64_surg - o64_ovl).abs().max().item()

        worst32 = max(worst32, d32)
        worst64 = max(worst64, d64)
        out["layers"][str(L)] = {"fp32_read_diff": d32, "fp64_read_diff": d64,
                                 "n_slots": int(K_full.shape[1]), "n_doomed": len(doomed)}
        print(f"  layer {L}: fp32 read diff = {d32:.3e}   fp64 read diff = {d64:.3e}", flush=True)

    verdict = worst64 < 1e-12 and worst32 > worst64 * 1e3
    out["worst_fp32_read_diff"] = worst32
    out["worst_fp64_read_diff"] = worst64
    out["rounding_noise_confirmed"] = bool(verdict)
    print(f"\n  VERDICT: mechanisms identical in fp64 (diff {worst64:.2e}), fp32 diff {worst32:.2e} "
          f"is rounding = {'CONFIRMED' if verdict else 'REFUTED'}")
    print(f"  (end-to-end lp diff for this case in the fp32 full run: 1.46e-03 — "
          f"read-level rounding amplified through 10 layers + lm_head)")

    path = os.path.join(RESULTS, "i2_fp64_probe.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
