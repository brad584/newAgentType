"""Experiment 26 (U4, alignment): the per-word subject-match proposal.

Exp25 showed near-misses are ambiguous with updates at the VALUE position
(they differ only in the subject). The proposal: check each part of the fact at
its own word. A fact is (who, what, value). An update lines up with the early
statement everywhere EXCEPT the value; a near miss lines up everywhere EXCEPT
the subject. So:
  - SAME WHO?  Do the new statement's SUBJECT tokens attend to the early
    statement's SUBJECT tokens? For a near miss they should NOT.
  - SAME WHAT? p_early already excludes the different-attribute case (exp25).
  - DIFFERENT VALUE? surprisal at the value word already excludes restatements.

This experiment measures the SUBJECT-token alignment directly. Mini-thread per
(fact, class, gap1): filler + early statement + filler(gap1) + test statement +
filler. Statements built by token concatenation so subject spans are exact:
  subject span = tokens before the value span (the shared opening, minus value).
For each class we record, at each SUBJECT token of the test statement, the
attention density onto:
  - the early statement's SUBJECT span   (the "same who" signal)
  - the early statement's VALUE span     (control)
  - a length-matched filler span         (null)
and the same three from the test statement's VALUE tokens (to confirm exp25's
value-position ambiguity persists here). If subject-span attention separates
update from nearmiss, the per-word alignment detector works and the near-miss
ceiling lifts. We also sweep gap1 to check the alignment signal does not fade
with distance (NoLiMa predicts literal-match retrieval degrades at long range,
which would weaken alignment under paraphrase; here statements are verbatim, so
this measures the distance dependence of the alignment signal itself).

Usage: exp26_u4_alignment.py [--quick]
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
    out_path = os.path.join(RESULTS, "exp26_u4_alignment.json")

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

                # absolute spans
                e_subj = (e_pos, e_pos + e_v0)                 # early subject span
                e_val = (e_pos + e_v0, e_pos + e_v1)           # early value span
                t_subj = (t_pos, t_pos + t_v0)                 # test subject span
                t_val = (t_pos + t_v0, t_pos + t_v1)           # test value span
                n_es = e_v0
                fill_span = (e_pos - n_es, e_pos)              # filler before early stmt

                # per-layer accumulation of attention rows for test subject & value tokens
                acc_subj = {L: [] for L in attn_layers}
                acc_val = {L: [] for L in attn_layers}
                with torch.no_grad():
                    _CAPTURED.clear()
                    _CAPTURE_ON[0] = True
                    cache = None
                    for s in range(0, len(seq), CHUNK):
                        out = model(seq[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True,
                                    past_key_values=cache)
                        cache = out.past_key_values
                        subj_rows = [r - s for r in range(t_subj[0], t_subj[1]) if s <= r < s + CHUNK]
                        val_rows = [r - s for r in range(t_val[0], t_val[1]) if s <= r < s + CHUNK]
                        for L in attn_layers:
                            if L not in _CAPTURED:
                                continue
                            wr = _CAPTURED[L][0].float()          # (H, chunk, KV)
                            if subj_rows:
                                acc_subj[L].append(wr[:, subj_rows])   # (H, n, KV)
                            if val_rows:
                                acc_val[L].append(wr[:, val_rows])
                        _CAPTURED.clear()
                    _CAPTURE_ON[0] = False

                def dens(blocks, span):
                    if not blocks or span[1] <= span[0]:
                        return 0.0
                    rows = torch.cat(blocks, dim=1)               # (H, n, KV)
                    m = rows[:, :, span[0]:span[1]].sum(-1)       # (H, n)
                    return float(m.mean()) / (span[1] - span[0])

                rec = {"fact": i, "class": cls, "gap1": g1,
                       "n_early_subj": n_es, "n_test_subj": t_v0, "n_test_val": t_v1 - t_v0,
                       "layers": {}}
                for L in attn_layers:
                    sb = acc_subj[L]
                    vb = acc_val[L]
                    rec["layers"][str(L)] = {
                        # from TEST SUBJECT tokens
                        "subj_to_early_subj": dens(sb, e_subj),
                        "subj_to_early_value": dens(sb, e_val),
                        "subj_to_filler": dens(sb, fill_span),
                        # from TEST VALUE tokens (exp25 control)
                        "val_to_early_subj": dens(vb, e_subj),
                        "val_to_early_value": dens(vb, e_val),
                        "val_to_filler": dens(vb, fill_span)}
                results["events"].append(rec)
                n_done += 1
                del cache
                torch.cuda.empty_cache()
                if n_done % 20 == 0:
                    r4 = rec["layers"]["4"]
                    print(f"  [{n_done}] g1={g1} {cls} fact{i}: "
                          f"subj->eSubj L4={r4['subj_to_early_subj']:.4f} "
                          f"subj->eVal={r4['subj_to_early_value']:.4f}", flush=True)
                    with open(out_path, "w") as f:
                        json.dump(results, f, indent=2)

    restore()
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # ================= analysis =================
    print("\n=== subject-alignment separation by class (mean over facts), per gap1 ===", flush=True)
    sep = []
    for g1 in gaps1:
        for cls in CLASSES:
            ev = [e for e in results["events"] if e["gap1"] == g1 and e["class"] == cls]
            for L in attn_layers:
                Ls = str(L)
                row = {"gap1": g1, "class": cls, "layer": L, "n": len(ev),
                       "subj_to_early_subj": sum(e["layers"][Ls]["subj_to_early_subj"] for e in ev) / len(ev),
                       "subj_to_early_value": sum(e["layers"][Ls]["subj_to_early_value"] for e in ev) / len(ev),
                       "subj_to_filler": sum(e["layers"][Ls]["subj_to_filler"] for e in ev) / len(ev),
                       "val_to_early_subj": sum(e["layers"][Ls]["val_to_early_subj"] for e in ev) / len(ev),
                       "val_to_early_value": sum(e["layers"][Ls]["val_to_early_value"] for e in ev) / len(ev)}
                sep.append(row)
            r = [x for x in sep if x["gap1"] == g1 and x["class"] == cls and x["layer"] == 4][0]
            print(f"  g1={g1:6d} {cls:9s} L4: subj->eSubj={r['subj_to_early_subj']:.4f} "
                  f"subj->eVal={r['subj_to_early_value']:.4f} subj->fill={r['subj_to_filler']:.4f} "
                  f"| val->eSubj={r['val_to_early_subj']:.4f} val->eVal={r['val_to_early_value']:.4f}",
                  flush=True)
    results["separation"] = sep

    # key discriminability: does subj_to_early_subj separate update from nearmiss?
    print("\n=== update vs nearmiss on subj->early_subj (the 'same who' signal) ===", flush=True)
    disc = []
    for g1 in gaps1:
        for L in attn_layers:
            Ls = str(L)
            upd = [e["layers"][Ls]["subj_to_early_subj"] for e in results["events"]
                   if e["gap1"] == g1 and e["class"] == "update"]
            nm = [e["layers"][Ls]["subj_to_early_subj"] for e in results["events"]
                  if e["gap1"] == g1 and e["class"] == "nearmiss"]
            attr = [e["layers"][Ls]["subj_to_early_subj"] for e in results["events"]
                    if e["gap1"] == g1 and e["class"] == "attr"]
            mu, mn, ma = sum(upd)/len(upd), sum(nm)/len(nm), sum(attr)/len(attr)
            # simple threshold separability: fraction of (update, nearmiss) pairs ordered correctly
            correct = sum(1 for u in upd for v in nm if u > v) / (len(upd)*len(nm))
            disc.append({"gap1": g1, "layer": L, "update": mu, "nearmiss": mn, "attr": ma,
                         "pairwise_separability_update_vs_nearmiss": correct})
            print(f"  g1={g1:6d} L{L}: update={mu:.4f} nearmiss={mn:.4f} attr={ma:.4f} "
                  f"| pairwise upd>nearmiss = {correct:.2f}", flush=True)
    results["discriminability"] = disc
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
