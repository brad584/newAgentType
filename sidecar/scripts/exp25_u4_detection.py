"""Experiment 25 (U4): can write-time signals tell an UPDATE from a restatement,
a different attribute, and a near miss?

Exp23 showed the write-time attention signal finds the matching earlier
statement (7-203x density separation). But that signal tells you WHERE, not
WHETHER: any statement sharing the prefix would find the old statement just as
well. Three negative classes must not trigger a retire:
  restate   - the same statement again, same value;
  attr      - a different attribute of the same entity ("Bob's office is in..."
              after "Bob lives in...");
  nearmiss  - a shared opening with a different subject.
The WHETHER signal is the value-token mismatch: how strongly the model predicted
the EARLY statement's value at the test statement's value position, against
what actually appeared.

Design: one mini-thread per (fact, class, gap1): filler(1024) + early statement
+ filler(gap1) + test statement + filler(64). All statements built by TOKEN
CONCATENATION so value spans are exact. During the single prefill, capture at
the test statement's value tokens:
  - surprisal of the actual value token (from the previous position's logits);
  - probability the model put on the EARLY value's first token there (p_early);
  - rank of the actual value token;
  - attention density (L4, L9) from each test value token onto the early
    statement's slots vs a length-matched filler span.
Then sweep detector rules over thresholds and report precision/recall per gap1
against the oracle (UPDATE = should fire and map to the early statement;
the three negative classes = should not fire).

Rules swept:
  attn      - attn_ratio > phi                       (WHERE only)
  mismatch  - p_early > psi                          (WHETHER only)
  surp      - surprisal > theta
  combined  - attn_ratio > phi AND p_early > psi AND surprisal > theta

Usage: exp25_u4_detection.py [--quick]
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

GAPS1 = [64, 1024, 8192, 32768]
CLASSES = ["update", "restate", "attr", "nearmiss"]
N_FACTS = 10
HEAD_FILL = 1024
TAIL_FILL = 64

# per-fact variants: (attr_prefix, attr_value, near_prefix, near_value).
# attr  = same entity, different attribute.
# near  = shared opening, different subject (one word altered).
VARIANTS = [
    ("The largest port of the Republic of Florin is", " Saltmere Quay",
     "The capital of the Republic of Floren is", " Verdant Hall"),
    ("In 1987 the mathematician Elara Voss published the", " coral monograph",
     "In 1987 the mathematician Elara Vos proved the", " jade conjecture"),
    ("The rare bird called the kestrel finch feeds mostly on", " silver marsh moths",
     "The rare bird called the kestrel wren nests only in", " woven cloud grass"),
    ("The ceremonial vessel of the Halvard court is", " the gilded nautilus cup",
     "The ceremonial drink of the Halvar court is", " smoked plum cider"),
    ("The home port of the Meridian fleet was", " Calder Bay",
     "The flagship of the Meridien fleet was named", " the Albatross Spear"),
    ("The founding charter of the town of Brackenmoor is", " the oak deed",
     "The patron saint of the town of Brackenmore is", " Saint Aldric of the Elm"),
    ("The oldest tree of the Lumen orchard is", " the weeping almond",
     "The forbidden fruit of the Luman orchard is", " golden quince"),
    ("The ancient script of the Tessarin monks is", " knotted cord writing",
     "The ancient language of the Tessarin nuns is", " High Serpentine"),
    ("The winning jockey of the 1923 Ashford cup was", " Martin Hale",
     "The winning horse of the 1923 Ashfield cup was", " Emberlight"),
    ("The secret technique in the Vellum pastry is", " triple lamination",
     "The secret ingredient in the Vellum pasty is", " smoked bog myrtle"),
]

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
    """Capture attention weights ONLY for attn_layers (storing all 10 layers'
    weights at 34K tokens would need ~23 GB)."""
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

    # build statements by token concatenation: (ids, value_start, value_end)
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

    # ---- corpus budget: disjoint filler per (fact, class, gap1) thread ----
    per_thread = HEAD_FILL + 64 + max(gaps1) + 64 + TAIL_FILL + 256
    total = n_facts * len(CLASSES) * len(gaps1) * per_thread
    base = get_corpus(tok, total)
    assert len(base) >= total, f"corpus shortfall: {len(base)} < {total}"
    print(f"corpus: {len(base)} tokens; facts={n_facts}; gaps1={gaps1}; "
          f"threads={n_facts * len(CLASSES) * len(gaps1)}", flush=True)

    def filler(n, off):
        seg = base[off:off + n]
        assert len(seg) == n, f"filler shortfall: wanted {n} at off {off}, got {len(seg)}"
        return seg

    results = {"events": [],
               "meta": {"n_facts": n_facts, "gaps1": gaps1, "classes": CLASSES,
                        "dtype": "float32", "quick": args.quick,
                        "attn_layers": attn_layers,
                        "corpus": "wikitext-103-raw-v1 train, disjoint per thread"}}
    out_path = os.path.join(RESULTS, "exp25_u4_detection.json")

    cursor = 0
    n_done = 0
    for g1 in gaps1:
        for cls in CLASSES:
            for i in range(n_facts):
                seg0 = cursor
                cursor += per_thread
                e_ids, e_v0, e_v1 = early[i]
                t_ids, t_v0, t_v1 = test[(i, cls)]
                # layout: [head filler][early stmt][sep][gap1 filler][test stmt][tail filler]
                e_pos = HEAD_FILL
                t_pos = e_pos + len(e_ids) + 1 + g1
                seq = torch.cat([filler(HEAD_FILL, seg0), e_ids,
                                 T_("\n"), filler(g1, seg0 + HEAD_FILL + 64),
                                 t_ids, filler(TAIL_FILL, seg0 + HEAD_FILL + 64 + g1 + len(t_ids))])
                v_abs = t_pos + t_v0                     # first test value token position
                ev0_abs = e_pos + e_v0                   # first early value token position

                with torch.no_grad():
                    _CAPTURED.clear()
                    _CAPTURE_ON[0] = True
                    logits_keep = None
                    cache = None
                    for s in range(0, len(seq), CHUNK):
                        out = model(seq[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True,
                                    past_key_values=cache)
                        cache = out.past_key_values
                        if s <= v_abs - 1 < s + CHUNK:
                            logits_keep = out.logits[0, v_abs - 1 - s].float().clone()
                        if s <= v_abs < s + CHUNK:
                            attn_rows = {L: w[0, :, v_abs - s].float().clone()
                                         for L, w in _CAPTURED.items() if L in attn_layers}
                    _CAPTURE_ON[0] = False
                assert logits_keep is not None and attn_rows is not None

                lsm = F.log_softmax(logits_keep, dim=-1)
                v_tok = int(t_ids[t_v0])
                e_tok = int(e_ids[e_v0])
                surprisal = float(-lsm[v_tok])
                p_early = float(lsm[e_tok].exp())
                rank_v = int((logits_keep > logits_keep[v_tok]).sum()) + 1
                rank_e = int((logits_keep > logits_keep[e_tok]).sum()) + 1

                # attention density: early stmt slots vs length-matched filler span
                n_e = len(e_ids)
                fill_span = (e_pos - n_e, e_pos)           # filler just before early stmt
                dens = {}
                for L, row in attn_rows.items():           # row: (H, KV)
                    d_e = float(row[:, e_pos:e_pos + n_e].sum(-1).mean()) / n_e
                    d_ev = float(row[:, ev0_abs:e_pos + e_v1].sum(-1).mean()) / max(e_v1 - e_v0, 1)
                    d_f = float(row[:, fill_span[0]:fill_span[1]].sum(-1).mean()) / n_e
                    dens[str(L)] = {"dens_early_stmt": d_e, "dens_early_value": d_ev,
                                    "dens_filler": d_f,
                                    "ratio_stmt": d_e / d_f if d_f > 0 else None,
                                    "ratio_value": d_ev / d_f if d_f > 0 else None}

                results["events"].append(
                    {"fact": i, "class": cls, "gap1": g1,
                     "surprisal": surprisal, "p_early": p_early,
                     "rank_value": rank_v, "rank_early": rank_e,
                     "v_tok": v_tok, "e_tok": e_tok, "attn": dens})
                n_done += 1
                del cache
                torch.cuda.empty_cache()
                if n_done % 20 == 0:
                    print(f"  [{n_done}] g1={g1} {cls} fact{i}: surp={surprisal:.2f} "
                          f"p_early={p_early:.4f} ratioL4={dens['4']['ratio_stmt']:.1f}",
                          flush=True)
                    with open(out_path, "w") as f:
                        json.dump(results, f, indent=2)

    restore()
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # ================= analysis: separation + rule sweep =================
    print("\n=== signal separation by class (mean over facts), per gap1 ===", flush=True)
    sep = []
    for g1 in gaps1:
        for cls in CLASSES:
            ev = [e for e in results["events"] if e["gap1"] == g1 and e["class"] == cls]
            row = {"gap1": g1, "class": cls, "n": len(ev),
                   "surprisal": sum(e["surprisal"] for e in ev) / len(ev),
                   "p_early": sum(e["p_early"] for e in ev) / len(ev),
                   "rank_value": sum(e["rank_value"] for e in ev) / len(ev),
                   "ratio_stmt_L4": sum(e["attn"]["4"]["ratio_stmt"] for e in ev) / len(ev),
                   "ratio_stmt_L9": sum(e["attn"]["9"]["ratio_stmt"] for e in ev) / len(ev),
                   "ratio_value_L4": sum(e["attn"]["4"]["ratio_value"] for e in ev) / len(ev)}
            sep.append(row)
            print(f"  g1={g1:6d} {cls:9s}: surp={row['surprisal']:6.2f} "
                  f"p_early={row['p_early']:.4f} rank_v={row['rank_value']:7.1f} "
                  f"ratioL4={row['ratio_stmt_L4']:7.1f} ratioL9={row['ratio_stmt_L9']:7.1f}",
                  flush=True)
    results["separation"] = sep

    print("\n=== rule sweep: precision/recall (oracle: update=fire) ===", flush=True)
    sweep = []
    for g1 in gaps1:
        ev = [e for e in results["events"] if e["gap1"] == g1]
        pos = [e for e in ev if e["class"] == "update"]
        neg = [e for e in ev if e["class"] != "update"]
        for rule in ("attn", "mismatch", "surp", "combined"):
            for th in ([2, 5, 10, 20, 50] if rule == "attn" else
                       [0.05, 0.1, 0.2, 0.4] if rule == "mismatch" else
                       [2, 4, 6, 8, 10] if rule == "surp" else
                       [(5, 0.1, 4), (5, 0.2, 4), (10, 0.1, 6), (10, 0.2, 6), (20, 0.2, 8)]):
                def fires(e):
                    r = e["attn"]["4"]["ratio_stmt"]
                    if rule == "attn":
                        return r > th
                    if rule == "mismatch":
                        return e["p_early"] > th
                    if rule == "surp":
                        return e["surprisal"] > th
                    phi, psi, theta = th
                    return r > phi and e["p_early"] > psi and e["surprisal"] > theta
                tp = sum(1 for e in pos if fires(e))
                fp = sum(1 for e in neg if fires(e))
                fn = len(pos) - tp
                prec = tp / (tp + fp) if tp + fp else None
                rec = tp / (tp + fn) if tp + fn else None
                # per-negative-class false positives
                fp_by = {c: sum(1 for e in neg if e["class"] == c and fires(e))
                         for c in ("restate", "attr", "nearmiss")}
                sweep.append({"gap1": g1, "rule": rule, "threshold": th,
                              "tp": tp, "fp": fp, "fn": fn,
                              "precision": prec, "recall": rec, "fp_by_class": fp_by})
                if prec is not None and rec is not None:
                    print(f"  g1={g1:6d} {rule:9s} th={th}: P={prec:.2f} R={rec:.2f} "
                          f"fp={fp_by}", flush=True)
    results["sweep"] = sweep
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
