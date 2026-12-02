# Sidecar experiments on Olmicro 275M — findings

Date: 2026-12-02 · Model: `allenai/olmicro-275m-base` (fp32, eager attention, repo's torch GDN kernel)
Text: wikitext-103-raw validation · Hardware: RTX 4050 6GB, fp32 model on GPU

Scripts in `../scripts/`, raw JSON in this folder.

## Exp 1 — Gate form CONFIRMED (closes the note's open question #1)

From the shipped `modeling_olmicro.py` (`OlmicroGatedDeltaNet.forward`):

```
beta = sigmoid(b_proj(x));  beta = beta * 2.0        # allow_neg_eigval=True
g    = -exp(A_log) * softplus(a_proj(x) + dt_bias)   # per v-head, per token
alpha = exp(g)
```

The recurrence (torch reference kernel) is
`S ← alpha·S + k ⊗ (beta·(v − Sᵀk))`, i.e. **erase a_t = beta_t, write b_t = beta_t,
with beta_t ∈ (0, 2)** — the original Gated DeltaNet form with Olmo-Hybrid-style
β scaling (negative eigenvalues allowed). The note's algebra covers this case
(a_t ∈ [0, 2]).

Additional facts the sidecar interface must carry (not in the note):
- **Short conv1d (kernel 4, SiLU) on q, k, v** before the recurrence — conv states
  are part of the per-thread state; "tokens" entering the slot table are conv-mixed.
- **q, k are L2-normalised inside the kernel** (`use_qk_l2norm_in_kernel=True`),
  and q is scaled by 1/sqrt(d_k) — matches the note's ||k_t|| = 1 assumption.
- **Gated output RMSNorm** (`g_proj`, eps 1e-5) after the read, then `o_proj`.
- State convention is (d_k × d_v), the transpose of the note's S.
- 275M config: 10 layers (8 GDN: 0-3, 5-8; 2 attention: 4, 9), 8 heads everywhere,
  d_k = 128, d_v = 256 (GDN), head_dim = 128 (attention), NoPE.

## Exp 2 — Per-head alpha on real text (8,192 tokens)

Full table in `exp2_alpha_per_head.json`. Headline: **alpha is strongly bimodal
per head** — every GDN layer mixes near-instant forgetters with near-perfect
retainers:

| Class | Mean alpha | Half-life | Examples |
|---|---|---|---|
| Fast forgetters | 0.26 – 0.92 | 0.5 – 8 tokens | L0h0 (0.285), L6h0 (0.637), L8h4 (0.432) |
| Medium | 0.92 – 0.99 | 8 – 80 tokens | L3h1 (0.991), L7h3 (0.993) |
| Slow retainers | 0.998 – 0.99999 | 300 – 124,000 tokens | L0h5 (0.999994), L1h4 (0.999938), L8h0 (0.999464) |

Consequences for the sidecar:
1. **Log collection is head-dependent, exactly as the note predicted.** Fast heads
   can drop almost their whole log at weight threshold 1e-3; slow heads (α ≥ 0.9994,
   half-life ≥ 1,300 tokens) can collect essentially nothing within 64K tokens.
2. **Error accumulation risk is concentrated in the slow heads** (sup bound
   ᾱ·ā·ε̄/(1−ᾱ) diverges as ᾱ→1). Any approximate write path must be exact for
   heads with mean α > ~0.999.
3. Per-head α varies with content (min α per head is far below mean α), so
   collection thresholds must use the actual decay clock G − g_i, not a per-head
   constant — which is what the design specifies.

## Exp 3 — Left-out softmax mass vs K (4,096 tokens, 512 queries, layers 4 & 9)

Full table in `exp3_topk_mass.json`. Median p_D per head:

| K | Layer 4 (best/worst head) | Layer 9 (best/worst head) |
|---|---|---|
| 8 | 0.29 / 0.85 | 0.65 / 0.74 |
| 32 | 0.13 / 0.68 | 0.41 / 0.53 |
| 64 | 0.08 / 0.56 | 0.29 / 0.42 |
| 128 | 0.05 / 0.41 | 0.18 / 0.29 |
| 256 | 0.03 / 0.26 | 0.09 / 0.18 |

**This is the most important negative result so far.** Olmicro's attention is far
flatter than the note's synthetic-gate intuition: at K=256 the worst heads still
leave out 18–26% of the softmax mass. The bound ||o − ô|| ≤ 2·p_D·V then permits
large read error on those heads. A pure top-K read at small K is NOT safe for this
model; either K must be large (≥512, and growing with the thread), or the hot tier
must carry most of the mass, or those flat heads need exact reads. Exp 4 measures
what this does to end-to-end logits.

## Exp 4 — Acceptance test (whole model through the sidecar, 1,024 tokens)

**A+B. Exact sidecar (slot recurrence + exact attention read): PASS.**
- max abs logit diff 5.2e-05, median rel diff 5.4e-07, top-1 agreement **1.000**,
  min cosine 0.999998, max KL 3.4e-07 — pure fp32 noise.
- **The note's central claim now holds on real weights**: S rebuilt from the slot
  log matches the recurrence's S to 1.7e-06 – 2.0e-05 relative error per GDN layer
  (fp32 accumulation noise over 1,024 tokens; the synthetic check was 7e-15 in fp64).
- The exact design is validated end-to-end: the unmodified model and the
  sidecar-driven model are the same function to numerical precision.

**C. Top-K attention reads (hot tier W=64), vs the exact reference:**

| K | top-1 agree | mean KL | max logit diff | min cos | p_D mean/max (L4) | p_D mean/max (L9) |
|---|---|---|---|---|---|---|
| 64 | 0.9805 | 1.9e-03 | 1.69 | 0.9966 | 0.062 / 0.55 | 0.130 / 0.59 |
| 128 | 0.9902 | 6.8e-04 | 1.22 | 0.9978 | 0.029 / 0.41 | 0.063 / 0.44 |
| 256 | 0.9932 | 1.4e-04 | 0.61 | 0.9992 | 0.009 / 0.22 | 0.021 / 0.25 |
| 512 | **1.0000** | 7.4e-06 | 0.21 | 0.9999 | 0.001 / 0.058 | 0.003 / 0.079 |

- The analytic bound p_D ≤ (N−K)·e^{s_(K)}/Σ_kept e^{s_i} held above the measured
  mass in every case (bound_max ≥ p_D_max everywhere), but it is loose by ~10x,
  matching the note's experience with the collection bound.
- Confirms Exp 3's warning end-to-end: at K=64 nearly 2% of positions change their
  top-1 token and worst-case p_D reaches 0.55–0.59. **K=512 (half the 1,024-token
  context) restores exact top-1 agreement.** K must scale with thread length, or
  flat heads must read exactly — a fixed small K is not viable for this model.
- Note the asymmetry with the recurrent heads: their reads are exact at O(d_k·d_v)
  cost regardless of thread length, while attention reads need K ~ hundreds and
  growing. The sidecar's cost story is dominated by the attention stores.

## Exp 5 — Position probe on attention keys (2 × 8,192 wikitext tokens)

Full data in `exp5_position_probe.json`. Ridge probe k_t → t/T, trained on a random
50% of text-A positions, tested on the held-out half and on a disjoint text B.

**1. Position IS linearly decodable from attention keys — strongly.**

| Store | R² within-text | Spearman | R² cross-text |
|---|---|---|---|
| attn layer 4 | **0.923** | 0.968 | −0.16 |
| attn layer 9 | **0.924** | 0.968 | −1.38 |
| GDN layers 0–8 | 0.09 – 0.51 | 0.30 – 0.73 | all negative |

- Every attention head, both layers: R² ≈ 0.92, uniform across heads. Position is
  a first-class linear feature of the post-QK-norm keys.
- GDN keys carry much less (increasing with depth: L0 0.09 → L8 0.51) — consistent
  with the conv1d mixing and the recurrence consuming position implicitly.
- **Cross-text R² is negative everywhere**: the encoding is *relative to the
  sequence*, not an absolute text-independent coordinate. The probe trained on
  text A does not transfer to text B. This matches the Haviv et al. mechanism
  (counting predecessors through the causal mask): the signal is "how far into
  THIS sequence", reset per document.

**2. Contiguity: attention key similarity decays smoothly with temporal distance.**

Mean key cosine by |Δt| (attention layers): d=1: +0.74 → d=16: +0.48 → d=256:
+0.35 → d=2048: +0.22 (layer 4); same shape in layer 9. A clean monotone
temporal-context gradient — exactly the TCM signature the note predicted.
GDN keys are nearly flat beyond d=2 (e.g. L8: 0.46 at d=4 vs 0.41 at d=2048);
their recency lives in the decay clock, not the keys, as the design assumes.

**Consequences for the sidecar (answers the note's "Open test"):**
1. **Retrieval by attention key inherits recency and contiguity for free** — a
   query at position t naturally scores nearby-position keys higher, without any
   added bias. The training-free design needs no position term, confirmed.
2. **The hot tier is doing real work**: since key similarity decays with distance,
   recent slots are already favoured by the softmax; the hot tier mainly protects
   the flat residual mass (Exp 3) rather than fighting a recency-blind index.
3. **Caution for cross-session restore**: the position signal is sequence-relative.
   A sidecar that splices slots from an old session into a new thread presents
   keys whose embedded "position" belongs to the old sequence. For attention
   reads this is benign (NoPE softmax is permutation-invariant; the position
   content in keys just acts as a soft recency prior keyed to the ORIGINAL
   sequence). But it means the prior will favour old-session neighbours over
   new-session ones at the splice boundary — worth measuring if threads are merged.
4. Wall-clock time still has to be given as text (recommendation 3 in the note
   stands): nothing in the keys encodes real elapsed time.

## Exp 6 — Past 64K tokens (72K-token prefill, bf16, chunked with hybrid cache)

Full data in `exp6_past64k.json`. Olmicro's long-context stage stops at 64K
(`max_position_embeddings = 65536`); this measures what happens beyond it.

**1. Windowed perplexity is flat across the horizon.** 4K-token windows from 0 to
~70K: ppl oscillates 8–21 with content (wikitext section boundaries) and shows
**no trend or break at 64K** — the 61–65K window (12.95) and the 65–70K window
(13.51) sit inside the mid-range of the whole curve. NoPE means there is no
positional table to run off the end of; the model does not fall apart past its
trained horizon.

**2. Needle recall: 7/7, all rank-1, including past 64K.**

| Needle depth | Total length | Rank | p(first answer token) |
|---|---|---|---|
| 1,000 | 2,521 | 1 | 0.84 |
| 16,000 | 17,532 | 1 | 0.98 |
| 32,000 | 33,532 | 1 | 0.99 |
| 48,000 | 49,521 | 1 | 0.57 |
| 62,000 | 63,532 | 1 | 0.97 |
| **66,000** | **67,532** | **1** | **0.98** |
| **70,000** | **71,521** | **1** | **0.59** |

The two needles placed beyond the 64K training horizon (66K, 70K) were retrieved
with rank-1 confidence comparable to in-horizon depths. Recall is carried by the
attention layers (the note's design keeps that store whole), and it works past 64K.

**3. Recurrent machinery is stable past 64K.**
- Per-head mean α drift between the <64K and >64K regions: ≤ 0.037 on every head
  of every GDN layer (largest: L8h4 0.436 → 0.473). The gates do not run away
  outside the trained range.
- GDN state norms ‖S‖ are flat from t=1 to t=65,537 (e.g. L7: 16.8 → 17.8, L0:
  8.7 → 9.0). No accumulation blow-up in the slow-α heads over 72K tokens.

**Consequences for the sidecar:** the exact design's core assumption — that a
persistent store can carry a thread arbitrarily far — survives first contact with
real weights past the training horizon. The 64K limit is a data-budget artifact,
not a mechanism failure: attention recall, gate behaviour and state norms all
continue smoothly. Caveats: one model size (275M), one corpus, needles are
single distinctive sentences (easy case for a flat-but-exact attention store);
the >64K region is only ~8K tokens long here. A sidecar thread at 1M tokens is
still untested territory, but nothing measured suggests a cliff at 64K.

## Status of the note's open questions

| # | Question | Status |
|---|---|---|
| 1 | Olmicro's exact gate form | **CLOSED** — a=b=β∈(0,2), α=exp(−exp(A_log)·softplus(a_proj+dt_bias)); conv1d + in-kernel L2norm + gated output norm are extra interface obligations |
| 2 | Per-head α on real text | **CLOSED** — bimodal; collection and error budgets must be per-head |
| 3 | Left-out mass vs K | **CLOSED (negative)** — flat heads leave 10–25% mass at K=256; small-K top reads unsafe |
| 4 | Whole model through sidecar | **CLOSED** — exact path passes at fp32 noise (top-1 = 1.000); top-K needs K≈512 at T=1024 for full agreement |
| 5 | Position decodable from attention keys | **CLOSED (positive)** — R²≈0.92 in both attention layers, sequence-relative (no cross-text transfer); key similarity decays with \|Δt\| (contiguity). Retrieval by key inherits recency for free |
| 6 | Beyond 64K tokens | **CLOSED (positive)** — ppl flat across 64K, needle recall 7/7 rank-1 (incl. depths 66K/70K), α drift ≤0.037, state norms flat to 72K |
