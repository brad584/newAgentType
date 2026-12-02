"""I4 analysis: precision/recall per class and per stage from the captured signals.

Reads results/i4_signals_gap*.json (pure JSON + numpy; no model).  For each
stage alone and for the combined rule, sweeps thresholds and reports precision
and recall per class, with intervals from a two-way (pigeonhole) bootstrap that
resamples threads and facts independently — the crossed structure the test plan
requires (Owen 2007; Owen and Eckles 2012).

Rules evaluated (definitions from the design doc, thresholds swept):
  stage1  WHERE    : ratio_median_true(L4) > phi  AND best_span(L4) == true
  stage2  WHETHER  : surprisal > theta  AND p_early > psi
  stage3  WHO      : novel_tokens == 0  (literal, upper bound)
                     [+ variant arm: novel_tokens == 0 OR lsh_candidate]
  combined         : stage1 AND stage2 AND stage3

Per-class reporting: for POSITIVE classes, recall = share of events that fire;
for NEGATIVE classes, the false-positive rate = share that fire.  Overall
precision/recall treat all positives as one class.

Usage: i4_analyze.py [--glob results/i4_signals_gap*.json]
"""
import argparse
import glob
import json
import os

import numpy as np

RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
POSITIVE = {"update", "paraphrase", "pronoun", "variant", "compound"}
rng = np.random.default_rng(20261202)


def load_events(pattern):
    events = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            d = json.load(f)
        events.extend(d["events"])
        if d.get("probe"):
            print(f"probe ({os.path.basename(path)}): {d['probe']}")
    return events


def signal_arrays(events):
    """Flatten the per-event signals into numpy arrays aligned with events."""
    n = len(events)
    out = {
        "ratio_median_L4": np.full(n, np.nan), "ratio_median_L9": np.full(n, np.nan),
        "ratio_fill_L4": np.full(n, np.nan), "ratio_fill_L9": np.full(n, np.nan),
        "best_true_L4": np.zeros(n, bool),
        "best_true_L9": np.zeros(n, bool),
        "surprisal": np.zeros(n), "p_early": np.zeros(n),
        "c_v_L4": np.full(n, np.nan), "c_v_L9": np.full(n, np.nan),
        "novel": np.zeros(n, int), "lsh": np.zeros(n, bool),
        "positive": np.zeros(n, bool), "cls": [e["cls"] for e in events],
        "thread": np.zeros(n, int), "fact": np.zeros(n, int), "gap1": np.zeros(n, int),
        "dir": np.zeros(n, int),
    }
    for k, e in enumerate(events):
        for L, sl in (("4", "L4"), ("9", "L9")):
            if L in e["stage1"]:
                out[f"ratio_median_{sl}"][k] = e["stage1"][L]["ratio_median_true"]
                out[f"ratio_fill_{sl}"][k] = e["stage1"][L]["ratio_fill"]
                out[f"best_true_{sl}"][k] = e["stage1"][L]["best_is_true"]
            if L in e["stage2"]["c_v"]:
                out[f"c_v_{sl}"][k] = e["stage2"]["c_v"][L]
        out["surprisal"][k] = e["stage2"]["surprisal"]
        out["p_early"][k] = e["stage2"]["p_early"]
        out["novel"][k] = e["stage3"]["novel_tokens"]
        out["lsh"][k] = e["stage3"]["lsh_candidate"]
        out["positive"][k] = e["positive"]
        out["thread"][k] = e["thread"]
        out["fact"][k] = e["fact"]
        out["gap1"][k] = e["gap1"]
        out["dir"][k] = e["dir"]
    return out


def fire_masks(a, phi, theta, psi, use_lsh):
    """Boolean fire masks per rule at the given thresholds."""
    s1 = (np.nan_to_num(a["ratio_median_L4"], nan=-1) > phi) & a["best_true_L4"]
    s2 = (a["surprisal"] > theta) & (a["p_early"] > psi)
    s3 = (a["novel"] == 0) if not use_lsh else ((a["novel"] == 0) | a["lsh"])
    return {"stage1": s1, "stage2": s2, "stage3": s3, "combined": s1 & s2 & s3}


def prf(fire, positive):
    tp = int((fire & positive).sum())
    fp = int((fire & ~positive).sum())
    fn = int((~fire & positive).sum())
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return p, r, tp, fp, fn


def pigeonhole_ci(fire, positive, threads, facts, n_boot=2000):
    """Two-way bootstrap: resample thread ids and fact ids independently,
    recompute precision (and recall) on the crossed resample (Owen 2007)."""
    ut, uf = np.unique(threads), np.unique(facts)
    ps, rs = [], []
    for _ in range(n_boot):
        tb = rng.choice(ut, size=len(ut), replace=True)
        fb = rng.choice(uf, size=len(uf), replace=True)
        # build the resampled index set: for each (tb, fb) pair take one event
        idx = []
        for t_ in tb:
            for f_ in fb:
                m = np.where((threads == t_) & (facts == f_))[0]
                if len(m):
                    idx.append(m[0])
        idx = np.array(idx)
        if len(idx) == 0:
            continue
        fi, po = fire[idx], positive[idx]
        p, r, _, _, _ = prf(fi, po)
        ps.append(p); rs.append(r)
    return (float(np.percentile(ps, 2.5)), float(np.percentile(ps, 97.5)),
            float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=os.path.join(RESULTS, "i4_signals_gap*.json"))
    args = ap.parse_args()
    events = load_events(args.glob)
    if not events:
        print("no events found"); return
    a = signal_arrays(events)
    n = len(events)
    print(f"\n{n} events; classes: {sorted(set(a['cls']))}; gap1s: {sorted(set(a['gap1'].tolist()))}")

    # ---- per-class signal distributions (the calibration input for I5) ----
    print("\n=== per-class signal distributions (mean [min, max]) ===")
    hdr = f"{'class':11s} {'surprisal':>18s} {'p_early':>18s} {'ratioL4':>18s} {'bestT L4':>9s} {'novel':>6s} {'lsh':>6s} {'c_v L4':>16s}"
    print(hdr)
    for cls in sorted(set(a["cls"])):
        m = np.array([c == cls for c in a["cls"]])
        def rng_(x):
            x = x[m]
            x = x[np.isfinite(x)]
            return f"{x.mean():8.3f} [{x.min():7.3f},{x.max():7.3f}]" if len(x) else " " * 18
        print(f"{cls:11s} {rng_(a['surprisal']):>18s} {rng_(a['p_early']):>18s} "
              f"{rng_(a['ratio_median_L4']):>18s} {a['best_true_L4'][m].mean():9.2f} "
              f"{a['novel'][m].mean():6.2f} {a['lsh'][m].mean():6.2f} {rng_(a['c_v_L4']):>16s}")

    # ---- threshold sweeps ----
    print("\n=== rule sweeps (overall P/R over all positives vs all negatives) ===")
    best = None
    for phi in [2, 4, 8, 16]:
        for theta in [1, 2, 3, 4]:
            for psi in [0.1, 0.2, 0.3, 0.4, 0.5]:
                for use_lsh in (False, True):
                    masks = fire_masks(a, phi, theta, psi, use_lsh)
                    p, r, tp, fp, fn = prf(masks["combined"], a["positive"])
                    if best is None or (p + r) > (best[0] + best[1]):
                        best = (p, r, phi, theta, psi, use_lsh, tp, fp, fn)
    p, r, phi, theta, psi, use_lsh, tp, fp, fn = best
    print(f"best combined: phi={phi} theta={theta} psi={psi} lsh={use_lsh} -> P={p:.3f} R={r:.3f} "
          f"(tp={tp} fp={fp} fn={fn})")

    # ---- per-stage and per-class at the best thresholds ----
    masks = fire_masks(a, phi, theta, psi, use_lsh)
    print(f"\n=== per-stage overall (phi={phi}, theta={theta}, psi={psi}, lsh={use_lsh}) ===")
    for name, fire in masks.items():
        p_, r_, tp_, fp_, fn_ = prf(fire, a["positive"])
        print(f"  {name:9s}: P={p_:.3f} R={r_:.3f} (tp={tp_} fp={fp_} fn={fn_})")

    print("\n=== per-class fire rate at the best combined rule ===")
    for cls in sorted(set(a["cls"])):
        m = np.array([c == cls for c in a["cls"]])
        fr = masks["combined"][m].mean()
        kind = "recall" if cls in POSITIVE else "FP rate"
        print(f"  {cls:11s} ({kind}): {fr:.3f}  [{int(masks['combined'][m].sum())}/{int(m.sum())}]")

    # ---- per gap1 ----
    print("\n=== combined rule per gap1 ===")
    for g in sorted(set(a["gap1"].tolist())):
        mg = a["gap1"] == g
        p_, r_, tp_, fp_, fn_ = prf(masks["combined"][mg], a["positive"][mg])
        print(f"  gap1={g:6d}: P={p_:.3f} R={r_:.3f} (tp={tp_} fp={fp_} fn={fn_})")

    # ---- per direction (lexical-prior cancellation check) ----
    print("\n=== combined rule per direction ===")
    for d in (0, 1):
        md = a["dir"] == d
        p_, r_, tp_, fp_, fn_ = prf(masks["combined"][md], a["positive"][md])
        print(f"  dir={d}: P={p_:.3f} R={r_:.3f} (tp={tp_} fp={fp_} fn={fn_})")

    # ---- pigeonhole bootstrap CI on the best combined rule ----
    lo_p, hi_p, lo_r, hi_r = pigeonhole_ci(masks["combined"], a["positive"], a["thread"], a["fact"])
    print(f"\n=== two-way pigeonhole bootstrap (2000 resamples, threads x facts) ===")
    print(f"  precision 95% CI: [{lo_p:.3f}, {hi_p:.3f}]   recall 95% CI: [{lo_r:.3f}, {hi_r:.3f}]")

    # ---- save analysis ----
    out = {"n_events": n, "best_rule": {"phi": phi, "theta": theta, "psi": psi, "use_lsh": use_lsh,
                                        "precision": p, "recall": r, "tp": tp, "fp": fp, "fn": fn},
           "per_stage": {name: dict(zip(("P", "R", "tp", "fp", "fn"), prf(fire, a["positive"])))
                         for name, fire in masks.items()},
           "per_class_fire_rate": {cls: float(masks["combined"][np.array([c == cls for c in a["cls"]])].mean())
                                   for cls in sorted(set(a["cls"]))},
           "bootstrap_ci": {"precision": [lo_p, hi_p], "recall": [lo_r, hi_r]}}
    path = os.path.join(RESULTS, "i4_analysis.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
