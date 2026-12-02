"""Verify the external review's quantitative claims against the saved experiment JSON.

Claims checked:
  A. exp2 (alpha per head):
     - 28 of 64 heads have mean alpha < 0.92; 18 are >= 0.998
     - 25 heads have mean >= 0.99; of those 14 have min < 0.5
     - only 5 heads never drop below 0.9, all in layers 0-2
     - only 3 heads (L0h5, L1h4, L1h5) can collect nothing within 64K
       (i.e. mean alpha so high that weight never falls below 1e-3 in 64K tokens)
     - at mean alpha 0.9994, weight < 0.001 after ~12,000 tokens
  B. exp4 (top-K):
     - bound_max > 1 at K=64 and K=128 (empty bound)
     - bound/measured ratio ~11x at K=64, <3x at K=512
     - 'positions with nothing left out' = (K+W)/T: 12%, 19%, 31%, 56%
     - conditional flip rates 2.2% / 1.2% / 1.0% at K=64/128/256
"""
import json
import math
import os

RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))

with open(os.path.join(RESULTS, "exp2_alpha_per_head.json")) as f:
    exp2 = json.load(f)
with open(os.path.join(RESULTS, "exp4_acceptance.json")) as f:
    exp4 = json.load(f)

print("=== A. exp2 claims ===")
means, mins = [], []
for layer in sorted(exp2, key=int):
    for h, (m, mn) in enumerate(zip(exp2[layer]["mean_alpha_per_head"], exp2[layer]["min_alpha_per_head"])):
        means.append((int(layer), h, m))
        mins.append((int(layer), h, mn))
n = len(means)
print(f"total heads: {n} (claim: 64)")
lt092 = [x for x in means if x[2] < 0.92]
ge0998 = [x for x in means if x[2] >= 0.998]
print(f"mean < 0.92: {len(lt092)} (claim 28)")
print(f"mean >= 0.998: {len(ge0998)} (claim 18)")

ge099 = {(l, h): m for l, h, m in means if m >= 0.99}
minmap = {(l, h): mn for l, h, mn in mins}
flush = [k for k in ge099 if minmap[k] < 0.5]
print(f"mean >= 0.99: {len(ge099)} (claim 25); of those min < 0.5: {len(flush)} (claim 14)")

steady = [(l, h, minmap[(l, h)]) for (l, h) in ge099 if minmap[(l, h)] >= 0.9]
print(f"mean >= 0.99 AND min >= 0.9: {len(steady)} (claim 5, all layers 0-2):")
for l, h, mn in sorted(steady):
    print(f"    L{l}h{h}: min alpha = {mn:.4f}")

# collectable within 64K: weight exp(64000 * log(alpha)) < 1e-3  <=>  log(alpha) < ln(1e-3)/64000
thresh = math.exp(math.log(1e-3) / 64000)
uncollectable = [(l, h, m) for l, h, m in means if m >= thresh]
print(f"threshold mean-alpha for 'nothing collectable in 64K': {thresh:.6f}")
print(f"heads above it: {len(uncollectable)} (claim 3: L0h5, L1h4, L1h5):")
for l, h, m in sorted(uncollectable):
    print(f"    L{l}h{h}: mean alpha = {m:.6f}")

t = math.log(1e-3) / math.log(0.9994)
print(f"tokens for weight 1e-3 at mean alpha 0.9994: {t:.0f} (claim ~12,000)")

print("\n=== B. exp4 claims ===")
T = 1024
W = 64
for K in (64, 128, 256, 512):
    key = f"topk_K{K}_W{W}"
    r = exp4[key]
    st = r["attn_stats"]
    agree = r["logit_metrics"]["top1_agreement"]
    frac_nothing = (K + W) / T
    cond_flip = (1 - agree) / (1 - frac_nothing)
    print(f"K={K}: agreement={agree:.4f}  overall flip={1-agree:.4f}")
    print(f"   positions with nothing left out ~ (K+W)/T = {frac_nothing:.1%} (claim 12/19/31/56%)")
    print(f"   conditional flip rate = {cond_flip:.2%} (claim 2.2/1.2/1.0/-%)")
    for layer in sorted(st):
        s = st[layer]
        if s and s.get("bound_max") is not None:
            ratio = s["bound_max"] / s["p_D_max"] if s["p_D_max"] > 0 else float("inf")
            print(f"   attn layer {layer}: p_D_max={s['p_D_max']:.3f} bound_max={s['bound_max']:.3f} "
                  f"ratio={ratio:.1f}x  bound>1: {s['bound_max'] > 1}")
