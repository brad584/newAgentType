"""Experiment 27 (U4, alignment refined): subject alignment on UNMATCHED tokens.

Exp26 showed the naive subject->early_subject span-mean does not separate update
from near-miss (pairwise ~chance), because a near-miss shares 4-7 of 8-10 subject
words with the early subject, so the tokens that actually differ (the entity
name) are averaged away. The refinement: split the test statement's subject
tokens into those that MATCH the early subject (token id present in the early
subject span) and those that are NOVEL. An update has zero novel subject tokens
(its subject is identical); a near-miss has 1-3 (the entity name). Two questions:
  1. Does the mere COUNT of novel subject tokens separate update from nearmiss?
     (If update always has 0 and nearmiss always >0, presence alone discriminates
     - but that is token equality, i.e. the answer key, so it is an upper bound.)
  2. For the novel tokens that exist (nearmiss, attr), do they attend to the
     early subject? If a near-miss's novel entity tokens do NOT attend to the
     early subject while matched tokens do, attention adds signal beyond presence.
We also check whether the novel-token attention fades with gap1.

Usage: exp27_u4_alignment_unmatched.py [--quick]
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp18_u1_update_resolution import FACTS  # noqa: E402
from exp25_u4_detection import VARIANTS  # noqa: E402

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
ENV_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
os.makedirs(RESULTS, exist_ok=True)

CHUNK = 2048
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GAPS1 = [64, 1024, 8192, 32768]
CLASSES = ["update", "restate", "attr", "nearmiss"]
N_FACTS = 10
HEAD_FILL = 1024
TAIL_FILL = 64

_CAPTURED = {}
_CAPTURE_ON = [False]


def load_hf_token():
    try:
        with open(ENV_FILE) as f:
            for line in f:
                if line.startswith("HF:"):
                    return line.strip().split(":", 1)[1]
    except FileNotFoundError:
        pass
    return None


def install_capture(model, attn_layers):
    keep = set(attn_layers)
    mm = sys.modules[type(model).__module__]
    orig = mm.eager_attention_forward

    def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        out, w = orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)
        if _CAPTURE_ON[0] and module.layer_idx in keep:
            _CAPTURED[module.layer_idx] = w.detach()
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
    restore = install_capture(model, attn_layers)

    n_facts = 3 if args.quick else N_FACTS
    gaps1 = GAPS1[:2] if args.quick else GAPS1

    def T_(s):
        return tok(s, return_tensors="pt").input_ids[0]

    def stmt(lead, value):
        pre, v, post = T_(lead), T_(value), T_(".")
        return torch.cat([pre, v, post]), len(pre), len(pre) + len(v)

    early, test = {}, {}
    for i in range(n_facts):
        prefix, ov, nv = FACTS[i]
        ap_, av_, np_, nv_ = VARIANTS[i]
        early[i] = stmt(prefix, ov)
        test[(i, "update")] = stmt(prefix, nv)
        test[(i, "restate")] = stmt(prefix, ov)
        test[(i, "attr")] = stmt(ap_, av_)
        test[(i, "nearmiss")] = stmt(np_, nv_)

    per_thread = HEAD_FILL + 64 + max(gaps1) + 64 + TAIL_FILL + 256
    total = n_facts * len(CLASSES) * len(gaps1) * per_thread
    base = get_corpus(tok, total)
    assert len(base) >= total, f"corpus shortfall: {len(base)} < {total}"
    print(f"corpus: {len(base)} tokens; facts={n_facts}; gaps1={gaps1}", flush=True)

    def filler(n, off):
        seg = base[off:off + n]
        assert len(seg) == n, f"filler shortfall: wanted {n} at off {off}, got {len(seg)}"
        return seg

    results = {"events": [],
               "meta": {"n_facts": n_facts, "gaps1": gaps1, "classes": CLASSES,
                        "dtype": "float32", "quick": args.quick,
                        "attn_layers": attn_layers,
                        "corpus": "wikitext-103-raw-v1 train, disjoint per thread"}}
    out_path = os.path.join(RESULTS, "exp27_u4_alignment_unmatched.json")

    cursor = 0
    n_done = 0
    for g1 in gaps1:
        for cls in CLASSES:
            for i in range(n_facts):
                seg0 = cursor
                cursor += per_thread
                e_ids, e_v0, e_v1 = early[i]
                t_ids, t_v0, t_v1 = test[(i, cls)]
                e_pos = HEAD_FILL
                t_pos = e_pos + len(e_ids) + 1 + g1
                seq = torch.cat([filler(HEAD_FILL, seg0), e_ids,
                                 T_("\n"), filler(g1, seg0 + HEAD_FILL + 64),
                                 t_ids, filler(TAIL_FILL, seg0 + HEAD_FILL + 64 + g1 + len(t_ids))])

                e_subj = (e_pos, e_pos + e_v0)
                t_subj_abs = list(range(t_pos, t_pos + t_v0))
                e_subj_ids = set(int(x) for x in e_ids[:e_v0])

                # classify test subject tokens as matched / novel vs early subject
                matched_pos, novel_pos = [], []
                for r in t_subj_abs:
                    if int(t_ids[r - t_pos]) in e_subj_ids:
                        matched_pos.append(r)
                    else:
                        novel_pos.append(r)

                acc_match = {L: [] for L in attn_layers}
                acc_novel = {L: [] for L in attn_layers}
                with torch.no_grad():
                    _CAPTURED.clear()
                    _CAPTURE_ON[0] = True
                    cache = None
                    for s in range(0, len(seq), CHUNK):
                        out = model(seq[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True,
                                    past_key_values=cache)
                        cache = out.past_key_values
                        m_rows = [r - s for r in matched_pos if s <= r < s + CHUNK]
                        nv_rows = [r - s for r in novel_pos if s <= r < s + CHUNK]
                        for L in attn_layers:
                            if L not in _CAPTURED:
                                continue
                            wr = _CAPTURED[L][0].float()
                            if m_rows:
                                acc_match[L].append(wr[:, m_rows])
                            if nv_rows:
                                acc_novel[L].append(wr[:, nv_rows])
                        _CAPTURED.clear()
                    _CAPTURE_ON[0] = False

                def dens(blocks, span):
                    if not blocks or span[1] <= span[0]:
                        return None
                    rows = torch.cat(blocks, dim=1)
                    m = rows[:, :, span[0]:span[1]].sum(-1)
                    return float(m.mean()) / (span[1] - span[0])

                rec = {"fact": i, "class": cls, "gap1": g1,
                       "n_subj": t_v0, "n_matched": len(matched_pos),
                       "n_novel": len(novel_pos), "layers": {}}
                for L in attn_layers:
                    rec["layers"][str(L)] = {
                        "matched_to_early_subj": dens(acc_match[L], e_subj),
                        "novel_to_early_subj": dens(acc_novel[L], e_subj)}
                results["events"].append(rec)
                n_done += 1
                del cache
                torch.cuda.empty_cache()
                if n_done % 20 == 0:
                    print(f"  [{n_done}] g1={g1} {cls} fact{i}: n_novel={len(novel_pos)} "
                          f"novel->eSubj L4={rec['layers']['4']['novel_to_early_subj']}", flush=True)
                    with open(out_path, "w") as f:
                        json.dump(results, f, indent=2)

    restore()
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # ================= analysis =================
    print("\n=== Q1: novel subject-token COUNT by class (the presence signal) ===", flush=True)
    for g1 in gaps1:
        for cls in CLASSES:
            ev = [e for e in results["events"] if e["gap1"] == g1 and e["class"] == cls]
            counts = [e["n_novel"] for e in ev]
            zero = sum(1 for c in counts if c == 0)
            print(f"  g1={g1:6d} {cls:9s}: novel counts={counts} "
                  f"({zero}/{len(counts)} have zero novel tokens)", flush=True)

    print("\n=== Q2: novel-token attention to early subject (where novel tokens exist) ===",
          flush=True)
    for g1 in gaps1:
        for cls in CLASSES:
            for L in attn_layers:
                Ls = str(L)
                ev = [e for e in results["events"]
                      if e["gap1"] == g1 and e["class"] == cls and e["n_novel"] > 0]
                if not ev:
                    continue
                nv = [e["layers"][Ls]["novel_to_early_subj"] for e in ev
                      if e["layers"][Ls]["novel_to_early_subj"] is not None]
                mt = [e["layers"][Ls]["matched_to_early_subj"] for e in ev
                      if e["layers"][Ls]["matched_to_early_subj"] is not None]
                if nv and mt:
                    print(f"  g1={g1:6d} {cls:9s} L{L}: novel->eSubj={sum(nv)/len(nv):.4f} "
                          f"matched->eSubj={sum(mt)/len(mt):.4f} (n={len(ev)})", flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
