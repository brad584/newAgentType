"""I4: detection signals on realistic threads.

Test-plan item I4 (Sidecar management interface: research basis, verification
and test plan).  Builds the detection pipeline's input measurements on threads
that look like the design's target: single-sentence statements scattered
through unrelated text (never copy blocks, exp22), multiple facts per thread,
prefix-collision distractors, every fact in both directions, five disjoint
filler texts per cell.

CLASSES (8).  Positive (should fire): update, paraphrase, pronoun, variant,
compound.  Negative (should not): restate, attr, nearmiss.
  update    - same prefix, new value                      (exp18 FACTS)
  restate   - same prefix, same value
  attr      - same entity, different attribute            (exp25 VARIANTS)
  nearmiss  - shared opening, different subject           (exp25 VARIANTS)
  paraphrase- reworded lead-in, new value                 (exp24 PARA_FACTS)
  pronoun   - "It is <new value>." (subject unresolved)
  variant   - same name written differently, new value    (adversarial)
  compound  - ONE sentence carrying two facts (two events)

THREAD LAYOUT (per gap1, direction, thread):
  filler(1024)
  + early region: the 10 true facts scattered with spacing 160 (value =
    direction's early value).  Stage 1 must disambiguate the candidate among
    these ten cross-fact confusables.
  + filler(gap1)
  + test region: 10 test sentences scattered with spacing 160, class of
    fact i = (i + thread) % 8
  + filler(tail)

NOTE on prefix collisions: an earlier draft also placed exp25's nearmiss
variants in the early region as collision distractors.  That made the nearmiss
TEST sentence a verbatim restate of its own distractor (surprisal collapsed to
~0.2), defeating the class, and made ground truth ambiguous (a test could be an
update of the distractor rather than a near-miss of the true fact).  The
prefix-collision adversarial case is therefore carried by the nearmiss and
variant TEST classes against the true early statements, which keeps the
candidate unambiguous.

SIGNALS captured per event (definitions copied from the scripts, per the
design's open item 1):
  stage 1 (WHERE): D_l(N->E) = mean over heads and N's rows of attention mass
    on E's slots, for every early span E (20 true+distractor) at L4 and L9;
    ratio vs the MEDIAN early span (the design's rule) and vs a length-matched
    filler span before the true early statement (exp25's baseline).
  stage 2 (WHETHER), at the first value token v (exp25's definitions):
    surprisal = -log p(x_v | x_<v);  p_early = p(e_val | x_<v) from the SAME
    logits row (position v-1);  rank of x_v;  c_v = attention density from v
    onto the early statement's value tokens (exp26's restatement signal).
  stage 3 (WHO), offline (no model): novel subject-token count (test subject
    tokens absent from the early subject, exp27's literal check) and MinHash
    Jaccard over character 3-grams with LSH banding r=4 b=16 (the design's
    variant-spelling candidate rule).

GAP2: detection is a write-time measurement, so by causality the gap before a
later question cannot change these signals.  A probe arm verifies this: the
gap1=1024/dir0/thread0 thread is rebuilt with tail 64 vs 8192 and every
signal compared (expected bit-identical).  The gap2 grid belongs to I7.

Staging: --gaps selects which gap1 cells to run (separate detached jobs;
each writes results/i4_signals_gap{g}.json).  --quick shakes out bugs.

Usage: i4_detection_signals.py [--quick] [--gaps 64,1024,8192,32768]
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
from exp25_u4_detection import VARIANTS  # noqa: E402
from exp24_accounting_counterbalance import PARA_FACTS  # noqa: E402

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
ENV_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
os.makedirs(RESULTS, exist_ok=True)

CHUNK = 2048
HEAD_FILL = 1024
EARLY_SPACING = 160
TEST_SPACING = 160
TAIL_FILL = 64
N_THREADS = 5
N_FACTS = 10
CLASSES = ["update", "restate", "attr", "nearmiss", "paraphrase", "pronoun", "variant", "compound"]
POSITIVE = {"update", "paraphrase", "pronoun", "variant", "compound"}
GAPS_ALL = [64, 1024, 8192, 32768]

# variant class: same entity+attribute, subject written differently (adversarial
# "same name written differently" from the test plan).  Lead-in rewrites of the
# first 10 FACTS prefixes.
VARIANT_LEADS = [
    "The capital city of the Florin Republic is",
    "In 1987 Elara Voss, the mathematician, proved the",
    "The rare bird known as the kestrel finch nests only in",
    "The Halvard court's ceremonial drink is",
    "The Meridian fleet's flagship was named",
    "The patron saint of Bracken Moor town is",
    "The fruit forbidden in the Lumen orchard is",
    "The Tessarin monks' ancient language is",
    "The winner of the 1923 Ashford cup horse race was",
    "The Vellum pastry's secret ingredient is",
]

PRONOUN_LEAD = "It is"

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
    assert len(ids) >= max_tokens, f"corpus shortfall: {len(ids)} < {max_tokens}"
    return ids[:max_tokens]


# ---------------------------------------------------------------- stage 3 (offline)
def minhash_sig(s, n_h=64, ngram=3, seed=0):
    """MinHash signature over character n-grams (design's stage-3 rule)."""
    import hashlib
    grams = {s[i:i + ngram] for i in range(max(len(s) - ngram + 1, 1))}
    sig = []
    for j in range(n_h):
        h = min(int(hashlib.md5(f"{j}:{g}".encode()).hexdigest(), 16) for g in grams)
        sig.append(h)
    return sig


def jaccard_sig(a, b):
    return sum(x == y for x, y in zip(a, b)) / len(a)


def lsh_candidate(a, b, r=4, b_bands=16):
    sig_a, sig_b = minhash_sig(a), minhash_sig(b)
    s = jaccard_sig(sig_a, sig_b)
    cand = any(sig_a[i * r:(i + 1) * r] == sig_b[i * r:(i + 1) * r] for i in range(b_bands))
    return s, cand


def subject_text(prefix):
    """Subject string for stage 3 = the lead-in text (spans given: upper bound,
    same caveat as exp27)."""
    return prefix.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gaps", default="")
    args = ap.parse_args()

    gaps = [int(x) for x in args.gaps.split(",")] if args.gaps else GAPS_ALL
    if args.quick:
        gaps = [64]
    n_threads = 2 if args.quick else N_THREADS
    n_facts = 4 if args.quick else N_FACTS

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True,
                                                 dtype=torch.float32).to(device := torch.device("cuda" if torch.cuda.is_available() else "cpu")).eval()
    model.config._attn_implementation = "eager"
    config = model.config
    attn_layers = [i for i, t in enumerate(config.layer_types) if t == "full_attention"]
    restore_capture = install_capture(model, attn_layers)

    def T_(s):
        return tok(s, return_tensors="pt", add_special_tokens=False).input_ids[0]

    sep = T_("\n")

    def stmt(lead, value, tail="."):
        """Token-concatenated statement; returns (ids, v0, v1) with exact value span."""
        pre, v, post = T_(lead), T_(value), T_(tail)
        return torch.cat([pre, v, post]), len(pre), len(pre) + len(v)

    # ---- statement inventory (per fact, per direction) ----
    # direction d: early value = ov if d==0 else nv; test 'new' value = the other.
    def early_stmt(i, d):
        prefix, ov, nv = FACTS[i]
        return stmt(prefix, ov if d == 0 else nv)

    def test_stmt(i, cls, d):
        prefix, ov, nv = FACTS[i]
        ap_, av_, np_, nv_ = VARIANTS[i]
        p_lead, p_ov, p_nv, p_l, p_t = PARA_FACTS[i]
        new_v = nv if d == 0 else ov
        old_v = ov if d == 0 else nv
        if cls == "update":
            return [stmt(prefix, new_v)]
        if cls == "restate":
            return [stmt(prefix, old_v)]
        if cls == "attr":
            return [stmt(ap_, av_)]
        if cls == "nearmiss":
            return [stmt(np_, nv_)]
        if cls == "paraphrase":
            return [stmt(p_l, new_v, p_t)]
        if cls == "pronoun":
            return [stmt(PRONOUN_LEAD, new_v)]
        if cls == "variant":
            return [stmt(VARIANT_LEADS[i], new_v)]
        if cls == "compound":
            j = (i + 1) % n_facts
            p2, ov2, nv2 = FACTS[j]
            new_v2 = nv2 if d == 0 else ov2
            s1, a1, b1 = stmt(prefix, new_v, " and")
            s2, a2, b2 = stmt(" " + p2[0].lower() + p2[1:], new_v2)
            return [(torch.cat([s1, s2]), [(a1, b1), (len(s1) + a2, len(s1) + b2)])]
        raise ValueError(cls)

    # ---- corpus budget ----
    early_span = n_facts * EARLY_SPACING
    test_span = n_facts * TEST_SPACING
    per_thread = HEAD_FILL + early_span + max(gaps) + test_span + 8192 + TAIL_FILL + 512
    total = len(gaps) * 2 * n_threads * per_thread + per_thread  # + probe thread
    base = get_corpus(tok, total)
    print(f"corpus: {len(base)} tokens; facts={n_facts}; gaps1={gaps}; threads={n_threads}; "
          f"classes={CLASSES}", flush=True)

    def filler(n, off):
        seg = base[off:off + n]
        assert len(seg) == n, f"filler shortfall: wanted {n} at off {off}, got {len(seg)} (corpus {len(base)})"
        return seg

    def build_thread(g1, d, t, tail, seg0):
        """Returns (seq, meta) with exact slot ranges for every statement."""
        parts, pos = [], 0
        meta = {"early_true": {}, "early_filler_before": {},
                "test": {}, "head": (0, HEAD_FILL)}
        parts.append(filler(HEAD_FILL, seg0)); pos += HEAD_FILL
        early_base = pos
        for i in range(n_facts):
            s, v0, v1 = early_stmt(i, d)
            meta["early_true"][i] = (pos, pos + len(s), v0, v1)
            # length-matched filler span immediately before (exp25's baseline)
            meta["early_filler_before"][i] = (pos - len(s), pos)
            parts.append(s); parts.append(sep)
            pad = EARLY_SPACING - len(s) - len(sep)
            parts.append(filler(pad, seg0 + pos + len(s) + len(sep)))
            pos += EARLY_SPACING
        gap_off = seg0 + pos
        parts.append(filler(g1, gap_off)); pos += g1
        test_base = pos
        for i in range(n_facts):
            cls = CLASSES[(i + t) % len(CLASSES)]
            built = test_stmt(i, cls, d)
            if cls == "compound":
                s, vspans = built[0]
            else:
                s, v0, v1 = built[0]
                vspans = [(v0, v1)]
            meta["test"][i] = {"cls": cls, "span": (pos, pos + len(s)), "vspans": vspans}
            parts.append(s); parts.append(sep)
            pad = TEST_SPACING - len(s) - len(sep)
            assert pad >= 0, f"test statement too long for spacing: {len(s)}"
            parts.append(filler(pad, seg0 + pos + len(s) + len(sep)))
            pos += TEST_SPACING
        parts.append(filler(tail, seg0 + pos))
        meta["early_base"] = early_base
        meta["test_base"] = test_base
        return torch.cat(parts), meta

    def run_thread(seq, meta, g1, d, t, tag):
        """Prefill with capture; extract per-event signals."""
        events = []
        # what to capture: rows of each test sentence + (v-1) logits rows
        need_rows = {}     # abs pos -> list of (event idx)
        for i, tm in meta["test"].items():
            a, b = tm["span"]
            for p in range(a - 1, b):     # include v-1 for logits
                need_rows.setdefault(p, []).append(i)
        row_store = {p: {} for p in need_rows}    # p -> {("attn", L): row, ("logits",): row}

        _CAPTURED.clear()
        _CAPTURE_ON[0] = True
        cache = None
        prev_last_logits = None      # logits row of the last position of the previous chunk
        t0 = time.perf_counter()
        with torch.no_grad():
            for s0 in range(0, len(seq), CHUNK):
                out = model(seq[s0:s0 + CHUNK].unsqueeze(0).to(device), use_cache=True,
                            past_key_values=cache)
                cache = out.past_key_values
                s1 = min(len(seq), s0 + CHUNK)
                for p in range(s0, s1):
                    if p not in need_rows:
                        continue
                    for L, w in _CAPTURED.items():
                        row_store[p][("attn", L)] = w[0, :, p - s0].float().cpu().clone()
                    if p - 1 >= s0:
                        row_store[p][("logits",)] = out.logits[0, p - 1 - s0].float().cpu().clone()
                    elif prev_last_logits is not None:
                        # v-1 is the previous chunk's last position
                        row_store[p][("logits",)] = prev_last_logits
                prev_last_logits = out.logits[0, -1].float().cpu().clone()
                _CAPTURED.clear()
        _CAPTURE_ON[0] = False
        prefill_s = time.perf_counter() - t0
        del cache
        torch.cuda.empty_cache()

        # ---- per-event signals ----
        for i, tm in meta["test"].items():
            cls = tm["cls"]
            a, b = tm["span"]
            prefix, ov, nv = FACTS[i]
            d_early_v = (ov if d == 0 else nv)
            e_tok = int(T_(d_early_v)[0])
            et0, et1, ev0, ev1 = meta["early_true"][i]
            for vi, (v0, v1) in enumerate(tm["vspans"]):
                v_abs = a + v0
                # stage 1: density from ALL test sentence rows onto each early span
                dens = {}
                for L in attn_layers:
                    attn_rows = torch.stack([row_store[p][("attn", L)] for p in range(a, b)
                                             if ("attn", L) in row_store.get(p, {})])  # (R, H, KV)
                    if attn_rows.numel() == 0:
                        continue
                    m = attn_rows.mean(dim=(0, 1))          # (KV,) mean mass per slot
                    per_span = {}
                    for j, (s0_, s1_, _, _) in meta["early_true"].items():
                        per_span[f"true{j}"] = float(m[s0_:s1_].sum()) / (s1_ - s0_)
                    fb0, fb1 = meta["early_filler_before"][i]
                    d_fill = float(m[fb0:fb1].sum()) / max(fb1 - fb0, 1)
                    vals = sorted(per_span.values())
                    med = vals[len(vals) // 2]
                    best = max(per_span, key=per_span.get)
                    dens[str(L)] = {"per_span": per_span, "median": med,
                                    "ratio_median": per_span[f"true{i}"] / med if med > 0 else None,
                                    "ratio_median_true": per_span[f"true{i}"] / med if med > 0 else None,
                                    "ratio_fill": per_span[f"true{i}"] / d_fill if d_fill > 0 else None,
                                    "best_span": best,
                                    "best_is_true": best == f"true{i}",
                                    "d_true": per_span[f"true{i}"], "d_fill": d_fill}
                # stage 2: surprisal / p_early / rank at v (exp25's definitions)
                lg = row_store[v_abs][("logits",)]
                lsm = F.log_softmax(lg, dim=-1)
                x_v = int(seq[v_abs])
                surprisal = float(-lsm[x_v])
                p_early = float(lsm[e_tok].exp())
                rank_v = int((lg > lg[x_v]).sum()) + 1
                rank_e = int((lg > lg[e_tok]).sum()) + 1
                # c_v: attention from v onto the early VALUE tokens (exp26)
                c_v = {}
                for L in attn_layers:
                    if ("attn", L) in row_store.get(v_abs, {}):
                        r = row_store[v_abs][("attn", L)]        # (H, KV)
                        c_v[str(L)] = float(r[:, et0 + ev0:et0 + ev1].sum(-1).mean()) / max(ev1 - ev0, 1)
                # stage 3 (offline): subject comparison
                if cls == "pronoun":
                    test_subj = PRONOUN_LEAD
                elif cls == "paraphrase":
                    test_subj = subject_text(PARA_FACTS[i][3])
                elif cls == "variant":
                    test_subj = subject_text(VARIANT_LEADS[i])
                elif cls == "attr":
                    test_subj = subject_text(VARIANTS[i][0])
                elif cls == "nearmiss":
                    test_subj = subject_text(VARIANTS[i][2])
                elif cls == "compound" and vi == 1:
                    j2 = (i + 1) % n_facts
                    test_subj = subject_text(FACTS[j2][0])
                else:
                    test_subj = subject_text(prefix)
                early_subj = subject_text(prefix)
                t_toks = set(test_subj.lower().split())
                e_toks = set(early_subj.lower().split())
                novel = len(t_toks - e_toks)
                mh, cand = lsh_candidate(early_subj.lower(), test_subj.lower())
                events.append({
                    "tag": tag, "gap1": g1, "dir": d, "thread": t, "fact": i, "cls": cls,
                    "value_idx": vi, "v_abs": v_abs, "stmt_span": [a, b],
                    "early_true_span": [et0, et1], "early_value_span": [et0 + ev0, et0 + ev1],
                    "stage1": dens,
                    "stage2": {"surprisal": surprisal, "p_early": p_early,
                               "rank_v": rank_v, "rank_e": rank_e, "c_v": c_v,
                               "x_v": x_v, "e_tok": e_tok},
                    "stage3": {"test_subj": test_subj, "early_subj": early_subj,
                               "novel_tokens": novel, "minhash_j": mh, "lsh_candidate": cand},
                    "positive": cls in POSITIVE,
                })
        return events, prefill_s

    results = {"events": [], "probe": None,
               "meta": {"n_facts": n_facts, "gaps1": gaps, "threads": n_threads,
                        "classes": CLASSES, "positive": sorted(POSITIVE),
                        "dtype": "float32", "quick": args.quick,
                        "attn_layers": attn_layers,
                        "corpus": "wikitext-103-raw-v1 train, disjoint per thread",
                        "layout": "scattered single sentences, 10 true early statements"}}
    out_path = os.path.join(RESULTS, f"i4_signals_gap{'_'.join(str(g) for g in gaps)}{'_quick' if args.quick else ''}.json")

    def save():
        with open(out_path, "w") as f:
            json.dump(results, f)

    cursor = 0
    n_done = 0
    for g1 in gaps:
        for d in (0, 1):
            for t in range(n_threads):
                seg0 = cursor
                cursor += per_thread
                seq, meta = build_thread(g1, d, t, TAIL_FILL, seg0)
                events, pf_s = run_thread(seq, meta, g1, d, t, f"g{g1}_d{d}_t{t}")
                results["events"].extend(events)
                n_done += 1
                print(f"[{n_done}] gap1={g1} dir={d} thread={t}: T={len(seq)} prefill={pf_s:.1f}s "
                      f"events={len(events)}", flush=True)
                save()
                del seq, meta, events

    # ---- gap2 causality probe: same thread, tail 64 vs 8192 ----
    print("\n=== gap2 causality probe (tail 64 vs 8192) ===", flush=True)
    seg0 = cursor
    g1p = 1024 if 1024 in gaps else gaps[0]
    seq_a, meta_a = build_thread(g1p, 0, 0, 64, seg0)
    ev_a, _ = run_thread(seq_a, meta_a, g1p, 0, 0, "probe64")
    seq_b, meta_b = build_thread(g1p, 0, 0, 8192, seg0)
    ev_b, _ = run_thread(seq_b, meta_b, g1p, 0, 0, "probe8192")
    assert len(ev_a) == len(ev_b)
    worst = {"surprisal": 0.0, "p_early": 0.0, "d_true": 0.0, "c_v": 0.0}
    for ea, eb in zip(ev_a, ev_b):
        assert ea["fact"] == eb["fact"] and ea["cls"] == eb["cls"]
        worst["surprisal"] = max(worst["surprisal"], abs(ea["stage2"]["surprisal"] - eb["stage2"]["surprisal"]))
        worst["p_early"] = max(worst["p_early"], abs(ea["stage2"]["p_early"] - eb["stage2"]["p_early"]))
        for L in attn_layers:
            sl = str(L)
            if sl in ea["stage1"] and sl in eb["stage1"]:
                worst["d_true"] = max(worst["d_true"],
                                      abs(ea["stage1"][sl]["d_true"] - eb["stage1"][sl]["d_true"]))
            if sl in ea["stage2"]["c_v"] and sl in eb["stage2"]["c_v"]:
                worst["c_v"] = max(worst["c_v"],
                                   abs(ea["stage2"]["c_v"][sl] - eb["stage2"]["c_v"][sl]))
    # Causality criterion, scale-aware: a real gap2 effect would be O(1) (the
    # tail is AFTER the test sentences; nothing it contains can change a
    # write-time signal except fp32 kernel noise from different chunk
    # splitting of the LAST chunk).  Noise level measured in I1/I2: ~1e-4 on
    # logits-derived scalars, ~1e-6 on attention masses.
    tol = {"surprisal": 5e-3, "p_early": 5e-3, "d_true": 1e-4, "c_v": 1e-4}
    identical = all(worst[k] < tol[k] for k in worst)
    results["probe"] = {"gap1": g1p, "tails": [64, 8192], "worst_abs_diff": worst,
                        "tolerance": tol, "identical_within_fp32_noise": identical}
    verdict = "IDENTICAL within fp32 chunk-kernel noise (causality holds)" if identical \
        else "DIFFER BEYOND NOISE - investigate"
    print(f"  worst |diff| tail64 vs tail8192: {worst} -> signals {verdict}", flush=True)
    save()

    restore_capture()
    print(f"\nwrote {out_path}: {len(results['events'])} events")


if __name__ == "__main__":
    main()
