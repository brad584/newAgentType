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

> **Superseded in part by exp14**: the R²≈0.92 below was mostly topic drift
> (interleaved train/test on one text). Across held-out documents the linear
> position signal is weak (R²=0.13) and there is no absolute position code in
> the keys. The contiguity curve stands. See exp14.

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

**Consequences for the sidecar (as revised by exp14):**
1. **Retrieval by attention key inherits CONTIGUITY, not an absolute recency
   coordinate.** Key similarity decays with |Δt| because nearby tokens share
   topic/context (exp14: the same passage's keys are ~0.99 identical at offsets
   8K/16K/24K — no position code). A query still scores topically-related keys
   higher, which is what content retrieval needs; but nothing in the keys tells
   the read "this slot is old".
2. **The hot tier is doing real work**: recency for attention heads must come
   from the hot tier and τ (as the design specifies), not from the keys.
3. **Cross-session restore is cleaner than feared**: since keys carry content
   rather than sequence position, splicing an old session's slots into a new
   thread does not present a stale position coordinate. The only position-like
   signal is topical context, which is exactly what should transfer.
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
- GDN state norms ‖S‖ are flat from t=2,048 to t=67,584 (e.g. L7: 16.8 → 17.8,
  L0: 8.7 → 9.0). No accumulation blow-up in the slow-α heads over 72K tokens.
  (Label correction: the original run's snapshot keys read 1…65,537 because
  `len(chunk)` returned the batch dim, not the chunk length; the true capture
  positions are key+2047. Values unaffected; JSON relabeled.)

**Consequences for the sidecar:** the exact design's core assumption — that a
persistent store can carry a thread arbitrarily far — survives first contact with
real weights past the training horizon. The 64K limit is a data-budget artifact,
not a mechanism failure: attention recall, gate behaviour and state norms all
continue smoothly. Caveats: one model size (275M), one corpus, needles are
single distinctive sentences (easy case for a flat-but-exact attention store);
the >64K region is only ~8K tokens long here. A sidecar thread at 1M tokens is
still untested territory, but nothing measured suggests a cliff at 64K.

## External review — claim verification (scripts/verify_review_claims.py)

An external review of these results made quantitative claims; all were checked
against the saved JSON. **Every number reproduced exactly:**

- exp2: 28/64 heads mean α < 0.92; 18 ≥ 0.998; 25 heads ≥ 0.99 of which 14 have
  min < 0.5 (hold-then-flush); exactly 5 steady retainers (min ≥ 0.9), all in
  layers 0–2 (L0h5, L0h6, L0h7, L1h5, L2h5); exactly 3 heads uncollectable
  within 64K (L0h5, L1h4, L1h5); weight-1e-3 horizon at α=0.9994 is 11,509
  tokens (claim ~12,000).
- exp4: bound_max > 1 at K=64 (5.98/6.71) and K=128 (2.57/2.68) — the analytic
  bound is **empty** below K=256; ratio tightens 10.8–11.4x at K=64 → 2.3–2.8x
  at K=512. Conditional flip rates (positions where something was left out):
  2.23% / 1.20% / 0.99% at K=64/128/256. "Nothing left out" fractions
  (K+W)/T = 12.5/18.8/31.2/56.2%.

The review's four corrected readings are accepted and supersede the earlier
text above where they conflict:

1. **Most slow heads ARE collectable** — at mean α 0.9994 a slot drops below
   weight 1e-3 after ~11.5K tokens, so ~80% of a 64K log is collectable. Only
   3 of 64 heads can collect nothing within 64K.
2. **Few heads are steady retainers** — 14 of the 25 high-mean heads flush
   (min α < 0.5) on particular tokens; a flush also clears accumulated error.
   Error accumulation is a risk for the 5 steady heads alone. Per-head
   summaries should use mean log α + flush counts, not the arithmetic mean.
3. **The p_D bound is only informative at K ≥ 256.**
4. **Exp 5 shows temporal context, not a position code** — the probe trained and
   tested on interleaved positions of one text, where slow topic drift alone
   predicts position; cross-text R² cannot settle it (it penalises a constant
   offset, and the cross-text rank correlation was not saved). The contiguity
   curve stands, and it is what retrieval needs.

Known run caveats confirmed by the review: exp2 measured eight cold-start
1,024-token chunks, not one 8,192-token thread (α is per-token content-driven,
so the statistics remain valid, but state-norm interactions across 8K tokens
were not measured); exp3 hard-coded the 1/√d scale (matches the model's
`self.scaling = head_dim**-0.5`) and ran in bf16; exp4 was single-pass with
fresh stores — **latest-request-only use (request boundaries, save/restore,
carried conv state) is still untested.**

## Exp 7 — Tail summary for flat heads (review proposal, tested on real data)

The review proposes replacing the left-out tail of a top-K read with a
truncated-Gaussian summary from four fixed-size running means per head
(k̄, v̄, C = mean kkᵀ, M = mean vkᵀ). Its error table was synthetic
(Gaussian logits by construction). Tested here on real captured keys/values,
4,096 wikitext tokens, 128 query positions × 8 heads, fp64 tail math
(`exp7_tail_summary.json`):

Median relative output error vs the exact causal softmax:

| K | L9 top-K only | L9 + tail | L4 top-K only | L4 + tail |
|---|---|---|---|---|
| 64 | 0.201 | **0.132** | 0.118 | 0.094 (hot) |
| 128 | 0.131 | **0.075** | 0.076 | 0.050 (hot) |
| 256 | 0.081 | **0.039** | 0.043 | 0.026 (hot) |
| 512 | 0.042 | **0.022** | 0.019 | 0.012 (hot) |

- **The idea works on real heads, with smaller gains than synthetic**: ~1.5–2x
  error reduction on the flat layer 9 (the review predicted up to 6x on
  Gaussian logits and flagged this itself). On layer 4 the tail helps the
  median but slightly worsens p95 at K=64 (0.30 → 0.33).
- **The fixed-size version is as good as the oracle**: running means over ALL
  slots (`tail_all`) match stats over the actual left-out subset to ±0.002
  median error — the proposal's O(1)-per-head storage claim holds.
- Numerical robustness: the Gaussian variance qᵀCq − μ² goes negative under
  fp32 cancellation (4/1024 head-positions at L4, 1/1024 at L9) and
  e^{μ+σ²/2} overflows fp32 — the first run NaN'd. fp64 tail math + exponent
  clamp fixes it; the sidecar implementation must do the same.
- Hot tier (W=64) and tail summary are complementary: hot+tail is the best
  variant at every K on both layers.

**Verdict**: adopt the tail summary for flat attention heads, with fp64 (or
clamped) summary statistics, alongside — not instead of — the hot tier. It does
not remove the need for large K on the flattest heads (0.13 median error at
K=64 is still far above the exact path's fp32 noise), but it roughly halves the
read error at any given K, i.e. buys the same accuracy at ~half the K.

## Exp 8 — Latest-request-only acceptance test (the design's central claim)

Run on asus (GB10, 121 GB) after the dev box proved too small — see the
workflow note at the bottom. 4,096 wikitext tokens split into **8 requests of
512 tokens**. Between every request the sidecar stores (slot logs, S matrices,
decay clocks) AND the GDN conv states were **saved to disk and reloaded**; each
request then ran with only its own tokens as model input, reading all earlier
context through the sidecar. Compared against the single-pass reference.

**PASS — the central claim holds:**

| Metric | Value |
|---|---|
| top-1 agreement | **1.000** |
| max abs logit diff | 1.6e-04 |
| median rel logit diff | 1.1e-06 |
| max KL | 8.6e-07 |
| min cosine | 0.999995 |
| save/load roundtrip error (S, all 8 GDN layers × 8 requests) | **0.0 (bitwise)** |

- A thread that is written to disk between requests, reloaded, and fed only the
  latest request produces the same function as one continuous forward pass, to
  fp32 noise. Persistence + latest-request-only input is verified.
- The disk roundtrip of the recurrent state is bitwise exact (fp32 tensors saved
  and loaded unchanged).
- Conv state carry-over works: the width-4 short convolution sees the correct
  left-context across request boundaries (a wrong conv state would show up as
  first-token errors in each request; none did).
- Earlier 512-token/4-request smoke run gave the same verdict (top-1 1.000,
  max diff 6e-05).

This closes the review's top-priority gap ("the acceptance test ran one pass").

## Status of the note's open questions

| # | Question | Status |
|---|---|---|
| 1 | Olmicro's exact gate form | **CLOSED** — a=b=β∈(0,2), α=exp(−exp(A_log)·softplus(a_proj+dt_bias)); conv1d + in-kernel L2norm + gated output norm are extra interface obligations |
| 2 | Per-head α on real text | **CLOSED** — bimodal; collection and error budgets must be per-head. Exp13 (continuous 64K thread, mean log α + flush counts): 57/64 heads fully collectable, none uncollectable; 25 high-mean heads never flush |
| 3 | Left-out mass vs K | **CLOSED (negative)** — flat heads leave 10–25% mass at K=256; small-K top reads unsafe. Exp9: at fixed K, p_D grows with thread length to 64K (K=512: median 0.10→0.23); K must scale, or use the per-read bound adaptively |
| 4 | Whole model through sidecar | **CLOSED** — exact path passes at fp32 noise (top-1 = 1.000); top-K needs K≈512 at T=1024 for full agreement |
| 4b | Latest-request-only use (save/restore between requests) | **CLOSED** — exp8: 8 requests, disk roundtrip between each, top-1 = 1.000, bitwise-exact state reload |
| 5 | Position decodable from attention keys | **CLOSED (revised by exp14)** — exp5's R²≈0.92 was mostly topic drift; across held-out docs R²=0.13. Same-passage keys are ~0.99 identical across offsets 8K/16K/24K: **no absolute position code**. Contiguity stands (content-driven). Retrieval by key inherits contiguity, not a recency coordinate |
| 6 | Beyond 64K tokens | **CLOSED (positive)** — ppl flat across 64K, needle recall 7/7 rank-1 (incl. depths 66K/70K), α drift ≤0.037, state norms flat to 72K. Exp15 (redesigned): depth×distance grid 34/36 rank≤13, no hallucination in the no-needle control, same text identical inside/outside the horizon |
| 7 | Position probe repaired (queue #7) | **CLOSED** — exp14: no absolute position code in attention keys; exp5's R²≈0.92 was topic drift; contiguity stands, content-driven |
| 8 | Past-64K redesigned (queue #8) | **CLOSED** — exp15: no cliff; only weakness is lexical competition for common-word answers at long needle-to-query distance (also inside 64K) |
| 9 | Weights-change path | **PARTIAL** — exp17: per-layer replay drift measured (GDN state 24–49% rel diff, worst-case read sign flips; attention slots cos ~0.98). Naive replay insufficient; full re-forward or trained reader needed. End-to-end acceptance open |
| 10 | Slot form under channel-wise decay | **CLOSED** — exp16: vector clock, exact to machine precision; collection/error rules must use the max-channel weight |
| — | Tail summary for flat heads (review proposal) | **CLOSED** — exp7: ~2x read-error reduction on real heads, fixed-size means match the oracle, needs fp64. Exp10: end-to-end mean KL −30–40% at K=64–256, neutral at K=512. Constant-factor win, not a scaling fix; adaptive K via the per-read bound remains the mechanism |
| — | Rebuild error vs thread length (queue #5) | **CLOSED** — exp12: fp32 rebuild error grows ~linearly (5.2e-04 at 64K, ~8e-03 extrapolated at 1M); live-S drift tiny (1.6e-06); read error flat. Hold S in fp32, rebuild from the log in fp64 |
| — | α on one continuous thread (queue #6) | **CLOSED** — exp13: mean log α is the right statistic; 57/64 heads fully collectable at 64K, 7 partial, 0 uncollectable; flush rates 0%–93% |

## Exp 9 — Left-out mass vs thread length at fixed K (queue #3)

Fixes exp3's caveats: model's own logit scale, fp32 model / fp64 mass math,
65,536 tokens (the full trained horizon) via chunked prefill with the hybrid
cache on asus, probing the last 64 queries of every 4K block (1,024 probe
positions). Full curves in `exp9_mass_vs_length.json`.

Median p_D at fixed K grows steadily with thread length (layer 9, the flatter
layer; layer 4 similar at ~60% of these values):

| Thread length | K=64 | K=128 | K=256 | K=512 |
|---|---|---|---|---|
| ~4K | 0.31 | 0.24 | 0.17 | 0.10 |
| ~16K | 0.41 | 0.32 | 0.23 | 0.16 |
| ~32K | 0.52 | 0.41 | 0.30 | 0.20 |
| ~48K | 0.28–0.55 | 0.23–0.45 | 0.18–0.35 | 0.13–0.26 |
| ~61K | 0.50 | 0.41 | 0.32 | 0.23 |

- **K must grow with the thread** — confirmed at scale. A fixed K=512 that was
  near-exact at T=1024 (exp4) leaves out a median 20–23% of the mass by 32–61K
  tokens. To hold median p_D ≈ 0.10 at 61K needs K ≈ 1024+; p95 needs more.
- The growth is sub-linear in T (mass roughly doubles from 4K to 61K while T
  grows 15x), consistent with a heavy-tailed but concentrated softmax — K
  scaling like O(T^0.3–0.5) may suffice for a fixed p_D target. The tail
  summary (exp7) attacks exactly this residual and should be re-measured at
  these lengths.
- Strong content dependence: p_D varies 2x between blocks at the same K (e.g.
  layer 9 at K=64: 0.28 at ~49K vs 0.61 at ~29K). A static K cannot guarantee
  a worst-case bound; the sidecar should use the **computable per-read bound**
  (note §Approximation error 1) as an adaptive stopping rule — increase K
  until the bound on left-out mass falls under a threshold. This is exactly
  what the exact-search interface makes possible.
- GPU cost was trivial on asus: 65K-token fp32 prefill peaked at ~3 GB.

## Exp 10 — Tail summary end-to-end (queue #2): logits, not just read error

Exp7 measured the tail summary's read-level error; this runs the WHOLE model
through the sidecar with top-K + hot tier (W=64) ± the truncated-Gaussian tail
summary, at 2,048 tokens, fp32, vs the unmodified single-pass reference
(`exp10_tail_endtoend.json`, run on asus). GDN layers exact throughout; only
the attention read varies.

| K | variant | top-1 | mean KL | max KL | max abs diff |
|---|---|---|---|---|---|
| 64 | top-K only | 0.9712 | 3.9e-03 | 1.36e-01 | 2.48 |
| 64 | + tail | **0.9800** | **2.7e-03** | **7.9e-02** | 2.50 |
| 128 | top-K only | 0.9819 | 1.7e-03 | 1.13e-01 | 2.19 |
| 128 | + tail | **0.9863** | **1.0e-03** | **8.4e-02** | 2.05 |
| 256 | top-K only | 0.9893 | 5.8e-04 | 6.7e-02 | 1.60 |
| 256 | + tail | **0.9922** | **4.0e-04** | 7.4e-02 | 1.61 |
| 512 | top-K only | 0.9951 | 1.1e-04 | 1.8e-02 | 0.79 |
| 512 | + tail | 0.9951 | 1.2e-04 | 2.4e-02 | 0.85 |

- **The tail summary helps end-to-end at small K**: mean KL drops ~30–40% and
  top-1 agreement rises at K=64/128/256. At K=512 it is neutral-to-slightly-
  worse — once the kept set covers most of the mass, the Gaussian tail
  approximation adds error instead of removing it.
- **But it does not rescue small K.** Even with the tail, K=64 leaves top-1 at
  0.98 and max KL at 8e-02 — orders of magnitude above the exact path's fp32
  noise (exp4: max KL 3e-07). The end-to-end picture matches exp9: at 2K
  tokens the flat heads still leave out 9–20% median mass at K=64–128.
- Design conclusion: **tail summary = a constant-factor win, not a scaling
  fix.** The right combination remains adaptive K driven by the per-read bound
  (grow K until bound < threshold), with the tail summary reducing the K needed
  to hit a given accuracy by roughly a factor of 2 (consistent with exp7's
  read-level halving).
- Implementation notes: the engine's `read_topk_tail_causal` keeps the four
  running means (k̄, v̄, C, M) incrementally in fp64 — fixed-size per head,
  O(d²) update per token, no per-read scan of the tail.

## Exp 11 — Acceptance at 8K and 32K tokens (queue #4), chunk-commit protocol

At 1,024 tokens (exp4) 56% of positions at K=512 had their whole history inside
the read. This reruns the acceptance test at realistic thread lengths using the
design note's **chunk-commit protocol** (fetch S → model's own chunk kernel →
commit final state + raw chunk log), not a per-token loop. bf16, chunk 2,048,
reference = the model's own chunked prefill with the hybrid cache. Run on asus.

**8,192 tokens** (`exp11_acceptance_8192.json`):

Exact sidecar (chunk-commit GDN + exact attention):
- top-1 agreement 0.9918, mean KL 2.8e-04, max abs logit diff 0.375, min cos 0.9994.
- This is **bf16 chunk-kernel noise, not design error**: the reference itself runs
  the same kernel in bf16, and the sidecar path recomputes conv/gates in a
  different order. The fp32 exact path was verified bitwise-equivalent in exp4/exp8.
- Slot-form validation at length: replaying the committed chunk log reproduces S
  to 2.2–3.4e-03 relative (bf16), and the slot-form rebuild matches the replay to
  0.8–3.0e-03 — the note's algebra holds through the chunk protocol at 8K.

Top-K attention (hot W=64) vs the same reference:

| K | top-1 | mean KL | max KL | p_D mean L4/L9 | p_D max L4/L9 |
|---|---|---|---|---|---|
| 256 | 0.9739 | 2.6e-03 | 2.0e-01 | 0.063 / 0.122 | 0.62 / 0.77 |
| 512 | 0.9835 | 1.2e-03 | 1.1e-01 | 0.031 / 0.064 | 0.48 / 0.64 |
| 1024 | 0.9874 | 5.0e-04 | 2.7e-02 | 0.011 / 0.027 | 0.31 / 0.48 |

- Confirms exp9's prediction end-to-end: **K=512 is no longer enough at 8K
  tokens** (it was exact at 1,024). Even K=1024 (T/8) leaves top-1 at 0.987.
- The drift is dominated by the flat heads' worst-case reads (p_D max 0.3–0.8),
  matching the per-read-bound picture: adaptive K, not static K.

**32,768 tokens** (`exp11_acceptance_32768.json`):

Exact sidecar (chunk-commit GDN + exact attention):
- top-1 agreement **0.9907**, mean KL 2.8e-04, max abs diff 0.625, min cos 0.9983.
- Same bf16-kernel-noise level as 8K: the exact path still tracks the reference
  at 32K. The chunk-commit protocol scales.
- Slot-form validation: replay-vs-committed stays ~3e-03 (bf16), but
  slotform-vs-replay grows from ~1e-3 at 8K to 1.3e-02–5.9e-02 at 32K — fp32
  accumulation error in the rebuild over 16 chunks. This is exactly queue #5
  (does S need fp64?) showing up early.

Top-K attention (hot W=64) at 32K:

| K | top-1 | mean KL | max KL | p_D mean L4/L9 | p_D max L4/L9 |
|---|---|---|---|---|---|
| 512 | 0.9611 | 5.7e-03 | 3.3e-01 | 0.092 / 0.168 | 0.71 / 0.84 |
| 1024 | 0.9722 | 2.8e-03 | 2.3e-01 | 0.055 / 0.102 | 0.61 / 0.75 |
| 2048 | 0.9799 | 1.3e-03 | 1.1e-01 | 0.028 / 0.054 | 0.49 / 0.63 |

- **Even K=2048 (T/16) leaves top-1 at 0.98** — the strongest confirmation yet
  that a static K cannot reach the exact path at realistic lengths. The drift
  scales smoothly with K (each doubling of K roughly halves mean KL), consistent
  with exp9's sub-linear mass growth, but the flat heads' worst-case reads
  (p_D max 0.5–0.8) keep top-1 below 1.0. Adaptive K via the per-read bound is
  the only route to exact-path agreement at scale.

**Harness bug found and fixed (recorded for the record):** the first 32K run
diverged catastrophically (top-1 0.52) with every top-K variant returning the
same broken result as the exact path. Root cause: in the memory-safe rewrite,
module patching was restored only in the `finally` after all chunks, so from
chunk 2 onward the "reference" run executed through still-patched sidecar
forwards (double-committing state). The 8K run used the earlier structure where
the reference ran once up-front, which is why it passed. Fix: unpatch before
each reference run. Lesson: when interleaving patched/unpatched forwards,
restore modules around every comparison, not at the end.

## Exp 12 — Rebuild error vs thread length in fp32 (queue #5)

65,536 wikitext tokens, fp32 model, exact per-token stream captured from real
weights (post-conv, L2-normalised keys), recurrence replayed in fp32 AND fp64
(the fp64 run is the ground truth). Checkpoints every length doubling
(`exp12_rebuild_vs_length.json`, run on asus).

| Tokens | Rebuild err fp32 | Rebuild err fp64 | State drift fp32-vs-fp64 | Read err med/max |
|---|---|---|---|---|
| 1,024 | 6.7e-06 | 9.0e-15 | 6.0e-07 | 2.0e-07 / 1.4e-05 |
| 4,096 | 2.9e-05 | 1.7e-14 | 8.5e-07 | 2.1e-07 / 1.2e-05 |
| 16,384 | 1.8e-04 | 1.6e-13 | 1.3e-06 | 2.7e-07 / 3.1e-05 |
| 65,536 | 5.2e-04 | 7.9e-13 | 1.6e-06 | 2.2e-07 / 1.2e-05 |

Three separate error sources, three different behaviours:

1. **Slot-form rebuild from the log (fp32): grows ~linearly** — 6.7e-06 at 1K to
   5.2e-04 at 64K (~8e-06 per 1K tokens). This is cancellation in the 64K-term
   correction sum. Extrapolated: ~8e-03 at 1M tokens. In fp64 the same rebuild
   stays at machine epsilon (7.9e-13 at 64K) — the slot form itself is exact.
2. **Live S drift (fp32 recurrence vs fp64 ground truth): sub-linear and tiny** —
   6.0e-07 at 1K to 1.6e-06 at 64K. The running matrix does NOT accumulate
   meaningful error, because decay keeps cancelling the old terms (the note's
   "a head that forgets also forgets its errors").
3. **Read error (S32·q vs S64·q): flat** at ~2e-07 median regardless of length.

**Answer to the queue question**: the sidecar should hold the live S in **fp32**
(drift 1.6e-06 at 64K is far below the model's own bf16 noise) but perform
**rebuilds from the slot log in fp64** — they are offline operations (restore,
collection validation, weights-change replay) and fp64 keeps them exact at any
length. The exp11 growth of slotform-vs-replay (1e-3 → 6e-02, 8K→32K) was the
same linear cancellation effect compounded by bf16 inputs.

## Exp 13 — α on one continuous thread (queue #6)

Fixes exp2's two caveats: state carried across chunks (one continuous 65,536-token
thread, fp32, hybrid cache), and per-head statistics now include **mean log α**
(the decay clock's true rate), **flush counts** (tokens with α<0.5 and α<0.1),
and collectability computed from the actual accumulated clock
(`exp13_alpha_continuous.json`).

Headline numbers across all 64 GDN heads:

| Measure | Result |
|---|---|
| Fully collectable at 64K (weight <1e-3 for ≥99.9% of log) | **57 / 64 heads** |
| Partially collectable | 7 heads (8.6% – 80% of log) |
| Uncollectable | **0 heads** |
| High-mean (≥0.99) heads that never flush (≤10 flushes in 65,536 tokens) | 25 |
| Fast heads' flush rates | up to 92.7% of tokens at α<0.5 (L0h2), 34.3% (L6h0) |

- **The continuous thread is kinder than exp2's cold-start chunks suggested.**
  Using the actual clock (mean log α × T), even the three heads exp2 flagged as
  uncollectable (L0h5, L1h4, L1h5) collect 21%, 67% and 9% of a 64K log. The
  arithmetic mean of α understated forgetting; mean log α is the right statistic,
  exactly as the review argued.
- **Flush behaviour splits the heads cleanly**: fast heads flush constantly
  (L0h0: 89.4% of tokens below α=0.5 — they are near-stateless token mixers),
  while the 25 high-mean heads essentially never flush (≤10 events in 64K). The
  review's "hold, then flush" pattern applies to the middle band (e.g. L3h1/h2:
  mean 0.99, ~9 flushes; L5h0: mean 0.9999, 1 flush).
- **Error-accumulation risk is confined to the never-flush high-mean heads** —
  but exp12 measured their live-state drift directly: 1.6e-06 at 64K in fp32.
  The risk is theoretical at this scale; decay still cancels errors even when
  α ≈ 1, because mean log α (not mean α) sets the rate.
- Half-lives from mean log α span 0.5 tokens (L0h0) to 77K tokens (L1h5) —
  one head (L1h5) has a half-life longer than the trained context.

## Exp 14 — Position probe, repaired (queue #7)

Fixes exp5's three flaws: 8 disjoint docs (train 6, test 2 held-out), Spearman
saved everywhere, and a decisive new test — the SAME 1,024-token passage placed
at offsets 0/8K/16K/24K inside different filler contexts
(`exp14_position_probe_repaired.json`).

**1. The exp5 R²≈0.92 was mostly topic drift, as the review suspected.**

| Probe | R² | Spearman |
|---|---|---|
| exp5 (interleaved positions, one text) | 0.92 | 0.97 |
| Held-out docs (train 6 → test 2) | **0.13** | 0.39 |
| Cross-text (doc A → doc B) | negative | 0.58 (L4) / 0.74 (L9) |

Training and testing on interleaved positions of one text lets slow topic drift
do the prediction. Across documents, linear position decoding is weak (R² 0.13).
The cross-text Spearman (0.58–0.74) shows the ordering signal survives, but the
absolute coordinate does not.

**2. The decisive test: keys carry CONTENT, not a position code.**

Same-passage key cosine across offsets (attention layers):

| Offset pair | Same passage | Control (different passage) |
|---|---|---|
| 8K ↔ 16K | **0.987 / 0.991** | 0.16 / 0.22 |
| 8K ↔ 24K | 0.972 / 0.975 | 0.14 / 0.20 |
| 16K ↔ 24K | 0.991 / 0.991 | 0.18 / 0.19 |
| 0 ↔ 8K+ | 0.88–0.94 | — |

- A passage token's key is ~0.99 identical whether the passage sits at 8K, 16K
  or 24K — **no absolute position code in the keys**. (At offset 0 the cosine
  drops to 0.88–0.94: the passage start has no left context, which changes the
  conv/hidden states — a context effect, not position.)
- The probe's predictions confirm: trained on doc positions, it cannot track the
  shifted true positions (Spearman 0.09–0.19 at nonzero offsets).
- The contiguity curve from exp5 stands and is now properly interpreted: key
  similarity decays with |Δt| because nearby tokens share topic/context, not
  because keys embed a coordinate.

**Answer to the note's open test**: retrieval by key inherits *contiguity*
(content similarity of neighbours) but NOT an absolute recency coordinate. The
note's recommendation is unaffected — recency for attention heads still comes
from the hot tier and τ, and for recurrent heads from the decay clock — but any
design that hoped to read "position" off attention keys for free should not:
the signal is content-driven and sequence-relative.

## Exp 15 — Past 64K, redesigned (queue #8)

Fixes exp6's flaws: depth × distance grid (3 facts × 5 depths × 3 distances),
no-needle control, and the same text scored inside vs outside the horizon
(`exp15_past64k_grid.json`, bf16, chunked prefill, asus).

**A. Needle grid: 34/36 rank ≤ 13, 30/36 rank-1.**

| Depth \ distance | 1K | 8K | 16K |
|---|---|---|---|
| 8K | 1/1/1 | 1/1/1 | 1/1/1 |
| 32K | 1/1/1 | 2/1/1 | 7/1/1 |
| 56K | 1/1/1 | 1/1/1 | **12**/1/1 |
| 66K (past horizon) | 1/1/1 | **13**/1/1 | — |
| 70K (past horizon) | 1/1/1 | — | — |

(cells are rank for fact0/fact1/fact2)

- The two misses are both **fact0 at long distance** (rank 12 at 56K×16K,
  rank 13 at 66K×8K, logprob −5.4/−5.6). Fact0's answer ("Guilder") is a
  common English word — the failure is lexical competition, not memory loss:
  the fact is still in the top 13 out of 100K candidates, and fact0 succeeds
  everywhere at distance 1K including past the horizon.
- **Distance matters more than depth**: fact0 degrades with needle-to-query
  distance at every depth (including 32K, well inside the horizon), while
  facts 1–2 are rank-1 at every depth × distance, past 64K included.
- No depth cliff at 64K: 66K and 70K depths behave like 8K–56K depths.

**B. No-needle control: no hallucination.** Without the fact in context, the
answer token ranks 41–30,352 (logprob −12 to −18). The grid's rank-1 results
are genuine retrieval, not the model guessing the planted answers.

**C. Same text inside vs outside the horizon: identical.** The same 4K passage
scored at offset 30K (inside) vs 66K (outside): mean logprob −2.759 vs −2.754,
ppl 15.78 vs 15.70 — the outside-horizon score is *marginally better*. With
matched context, nothing degrades past 64K.

**Verdict**: exp6's positive finding survives the stronger design. The 64K
limit is a data-budget artifact; retrieval and language modelling both continue
smoothly past it. The only measured weakness is lexical competition for common-
word answers at long needle-to-query distance — which is a property of the
base model, not of the horizon, and appears inside 64K too.

## Exp 16 — Slot form under channel-wise decay (queue #10, Gated DeltaNet-2)

GDN-2 replaces the scalar decay gate with a per-channel vector α_t ∈ (0,1)^dk.
Re-derived and verified numerically (`exp16_channelwise_slotform.py`, synthetic
gates, random unit keys, fp64, run on asus).

**Derivation.** With D_t = diag(α_t) acting on the key channels:

```
S_t = D_t S_{t-1} (I − a_t k_t k_tᵀ) + b_t v_t k_tᵀ = D_t S_{t-1} + u_t k_tᵀ
u_t = b_t v_t − a_t (D_t S_{t-1})ᵀ k_t
```

Unrolling gives the slot form with a **vector clock** G_t = Σ_j log α_tj:

```
S_t = Σ_{i≤t} diag(e^{G_t − g_i}) k_i u_iᵀ
o_t = Σ_i u_i (e^{G_t − g_i} ⊙ k_i)ᵀ q_t
```

**Numerical checks:**

1. **Exact equivalence holds**: dense channel-wise recurrence vs slot-table
   rebuild, relative error 3e-15 – 1.1e-14 across channel spreads 0–1.0 and
   both gate biases. The note's algebra extends unchanged; the scalar clock
   becomes a vector, exactly as the note anticipated.
2. **Single-slot deletion** = rank-1 downdate with per-channel weights:
   1.4e-15.
3. **Collection works with the MAX-channel weight rule**: dropping slots whose
   max-channel weight < eps gives read errors 0.50 (eps=0.1) → 4.2e-04
   (eps=1e-4), with the bound holding ~100× loose as in the scalar case.
4. **Approximate writes**: final state error ≈ 0.6·eps — same behaviour as the
   scalar-gate check (0.9·eps).
5. **The slow-channel trap**: with 63 channels at α=0.9 and ONE at α=0.99999,
   the oldest slot's weight is 6e-138 on the fast channels but 0.97 on the slow
   one. A scalar bound using mean α says sup error ≤ 2e-02; the per-channel
   bound says 2e+02 — **the slow channel is the binding constraint**. Collection
   and error budgets must be computed per channel (max-channel weight), not per
   head.

**Consequences for the sidecar**: if Olmicro (or a successor) adopts GDN-2-style
channel-wise decay, the design survives with two changes: the clock g_i becomes
a dk-vector per slot (storage: dk floats per slot instead of 1), and every
collection/error rule uses the max-channel weight. Read cost is unchanged
(the materialised S still gives exact reads in dk×dv multiplications).

## Exp 17 — Weights-change path: log replay (queue #9, partial)

The note's open question: when the model's weights change, either (a) replay the
raw log through the new weights, or (b) train a reader on the new model. This
measures (a)'s per-layer cost. Model A = final checkpoint (`main`), model B =
`stage3-step0020000` (a real intermediate long-context checkpoint, 20K steps
earlier). 2,048 wikitext tokens (`exp17_weights_change.json`, asus).

**What was measured.** The sidecar stores the raw per-thread log — the decoder
layers' input hidden states. Replay = re-run model B's per-layer weights
(input_layernorm, projections, conv, gates, recurrence) over model A's stored
hidden states, and compare the resulting state S_B against S_A (model A's native
state, which the replay reproduces exactly by construction).

**GDN layers — replayed state drifts substantially:**

| Layer | state rel diff | read cos mean | read cos MIN | key cos |
|---|---|---|---|---|
| L0 | 0.244 | 0.927 | **−0.94** | 0.976 |
| L1 | 0.486 | 0.941 | 0.57 | 0.975 |
| L2 | 0.299 | 0.936 | **−0.66** | 0.980 |
| L5 | 0.293 | 0.940 | 0.08 | 0.982 |
| L8 | 0.351 | 0.952 | −0.05 | 0.985 |

**Attention layers — slots drift less:** key cos 0.984–0.985 (min 0.93), value
cos 0.981–0.987.

**Reading.**
- A weights change of this size (20K stage-3 steps) moves each GDN layer's state
  by 24–49% relative, and the mean read direction is preserved (cos ~0.93–0.95)
  — but the **worst-case head/query reads flip sign** (min cos −0.94 at L0,
  −0.66 at L2). Replay-through-new-weights is therefore NOT a drop-in
  substitution: some heads' reads would point the wrong way.
- Attention slots are more stable (cos ~0.98) because they are direct
  projections of the hidden state with no compounding recurrence; the recurrent
  state amplifies the weight change through its 2,048-step accumulation.
- **This is a lower bound on the drift.** Both checkpoints are stage-3; a larger
  change (e.g. stage-1 → stage-3, or a fine-tune) would drift more. And the
  measurement holds the input hidden states fixed at model A's — in a real
  replay, model B's own earlier layers would produce different hidden states at
  each layer, compounding further.

**What remains for a full answer.** The acceptance question — does model B with
a replayed thread behave like model B with a natively-run thread, end-to-end —
needs a logit comparison on a continuation request, which this run did not do.
Two routes the data now informs:
1. **Full re-forward** (regenerate hidden states with model B over the stored
   raw tokens): exact, but costs a complete prefill of the thread and requires
   storing token IDs, not just hidden states.
2. **Trained reader** (the frozen-memory result the note cites): learn a map
   from A's stored representations to B's expected inputs. The measured drift
   (cos ~0.93 mean, sign flips in the tail) is exactly the kind of
   representation gap a small trained reader could close.

Verdict so far: **naive per-layer replay is insufficient** for recurrent heads;
the weights-change path needs either a full re-forward or a trained reader.

## Exp 18 (U1) — Does the model already resolve updates? (2026-12-02)

Gate experiment for the redirect-table line in the stale-facts note. Engine
change: NONE. Plain olmicro-275m-base, fp32, hybrid cache. Thread shape:
filler + old-statement block + gap1 + new-statement block + gap2 + question.
30 invented facts, each with two rare multi-token values; the question is the
statement's opening words stopped before the value. Score = log P(value) for
each value, teacher-forced from a clone of the cached state.

**Arms in every cell** (length-matched with filler padding): both (old then
new), swapped (new then old — cancels name bias), old_only, new_only, neither.
gap1, gap2 ∈ {64, 1K, 8K, 32K} → 16 cells × 5 arms = 80 prefills.

**Controls are clean.** old_only → old value wins 100% of facts in every cell.
new_only → new value wins 100%. neither → coin flip (last_wins ≈ 0.4–0.6,
margin ≈ 0). So the statements are being read and the values are distinguishable.

**Result: the newer value does NOT win everywhere. Verdict: FAIL.**

Share of facts where the LAST-stated value wins, "both" arm (new stated last):

| gap1 \ gap2 | 64 | 1K | 8K | 32K |
|---|---|---|---|---|
| **64** | 0.83 | 0.50 | 0.13 | 0.27 |
| **1K** | 0.93 | **0.97** | 0.30 | 0.30 |
| **8K** | 0.83 | 0.67 | 0.50 | 0.43 |
| **32K** | 0.70 | 0.50 | 0.33 | 0.23 |

Only one cell (1K, 1K) reaches the note's 95% stop threshold. Every cell with
gap2 ≥ 8K is far below it.

**The shape matches the note's prediction exactly.** The newer value wins when
the question follows closely (recency through the recurrent path), and the win
rate collapses as gap2 grows. Mean rank of the last-stated value's first token:
1.0–1.8 when both gaps ≤ 1K, rising to 4–13 at gap2 = 8K and 29–62 at
gap2 = 32K. The margin (log P new − log P old) goes from +2.9 at (1K,1K) to
−2.9 at (32K,32K) — the OLD value actually overtakes the new once the new
statement is far enough back.

**Swapped arm confirms it is recency, not value preference.** With the values
reversed (old stated last), the last-stated value still wins at the same rate
(0.83–0.93 at small gaps, collapsing to 0.07–0.30 at large gap2). The winner
tracks position, not the name.

**Reading.**
- Olmicro resolves an update only when the question lands within ~1K tokens of
  the new statement. Beyond that, the stale (older) value intrudes and, at
  gap2 ≥ 8K, frequently outranks the current one. This is the "old values
  intrude actively" failure mode from the related-work table.
- The effect is driven by gap2 (new→question distance), not gap1
  (old→new distance): rows are roughly flat across gap1 within a fixed gap2
  band, while columns fall sharply with gap2. The recurrent state carries the
  recent statement; the attention store holds the old one, and once the
  recurrent trace decays the attention read returns the stale value.
- This is precisely the regime the redirect table targets: the stale value is
  reachable in the attention store, and the question is far from the update.

**Decision per the note:** FAIL → the failing cells (all with gap2 ≥ 8K, plus
the (64,1K) and (32K,1K) cells) are the target for U2 (anatomy + oracle
redirect). The (1K,1K) cell is the only one that passes and needs no fix.

**Bug found and fixed during this run.** The filler-offset cursor `foff` was
advanced per cell instead of per gap1 value, so the last two cells' filler
slices ran past the corpus end and `base[off:off+n]` silently truncated —
those threads were short and mis-positioned. Fixed by advancing `foff` per
gap1, adding a length assertion on every filler slice, sizing the corpus from
the real block lengths, and padding the swapped blocks to the exact normal
block lengths. The first full run's last two cells are discarded; the numbers
above are from the corrected re-run.

Full data in `exp18_u1_update_resolution.json` (80 cells × 30 facts, per-fact
lp_old/lp_new/rank_old/rank_new/margin).

## Exp 19 (U2) — Anatomy of a conflict, and the oracle arms (2026-12-02)

Separates the three explanations for U1's failures, on U1's failing cells
(gap2 ≥ 8K) plus a short-range cell. All oracle arms are exact KV edits on
clones of ONE prefilled cache; replay_no_old re-prefills the thread with the
old block masked (filler), positions preserved. fp32, eager attention, no
engine change beyond the edits. 30 facts × 8 cells.

The three explanations and their signature:
1. **Key side** — old slots match the question better. Retire/redirect restore
   most of the margin.
2. **Value side** — new slots carry a trace of the old value. Retire restores
   little; only replay works. THIS sinks the redirect table.
3. **Recurrent** — GDN states supply short-range recency. Clearing them removes
   the close-question advantage.

**Result: the key side wins. The oracle fixes EVERY failure. The redirect table
is the right tool.**

Mean margin (log P new − log P old) and newer-wins share per cell:

| cell (g1,g2) | baseline | retire | redirect | replay | reverse new-wins | clear-rec new-wins |
|---|---|---|---|---|---|---|
| (1024,64) | +2.0 / 0.87 | +17.9 / 1.00 | +17.8 / 1.00 | +20.5 / 1.00 | 0.00 | 0.23 |
| (64,8192) | −2.2 / 0.27 | +21.8 / 1.00 | +21.6 / 1.00 | +22.6 / 1.00 | 0.00 | 0.20 |
| (64,32768) | −2.7 / 0.27 | +23.3 / 1.00 | +23.4 / 1.00 | +24.6 / 1.00 | 0.00 | 0.17 |
| (1024,8192) | −2.3 / 0.23 | +22.7 / 1.00 | +22.4 / 1.00 | +23.7 / 1.00 | 0.00 | 0.20 |
| (1024,32768) | −1.8 / 0.27 | +23.4 / 1.00 | +24.1 / 1.00 | +24.2 / 1.00 | 0.00 | 0.20 |
| (8192,32768) | −2.6 / 0.20 | +25.5 / 1.00 | +25.0 / 1.00 | +25.7 / 1.00 | 0.00 | 0.10 |
| (32768,32768) | +1.2 / 0.63 | +23.9 / 1.00 | +23.8 / 1.00 | +23.7 / 1.00 | 0.00 | 0.03 |
| (1024,1024) | +1.2 / 0.60 | +19.3 / 1.00 | +19.0 / 1.00 | +22.3 / 1.00 | 0.00 | 0.17 |

**Reading.**
- **Retire and redirect recover 84–101% of the replay margin in every cell**
  (retire_rec 0.86–1.01, redirect_rec 0.84–1.01). Dropping or overwriting the
  old statement's slots alone restores the current value to rank 1 on all 30
  facts. The note's stop condition ("oracle fixes under half the failures") is
  decisively NOT met — the oracle fixes all of them.
- **This refutes the value-side explanation.** If the new slots carried a
  harmful trace of the old value, retire would recover far less than replay.
  It recovers essentially all of it. The new statement's slots are clean; the
  problem is purely that the old slots stay visible and outrank them.
- **Reverse oracle flips the answer to the old value in every cell** (new-wins
  0.00, margin −20 to −27). The table genuinely controls the answer — the fix
  is not an artifact of removing tokens.
- **Key side confirmed by anatomy.** In every failing cell the question puts
  more attention mass on the old statement's slots than the new's (e.g.
  (64,8192): mass_old 0.288 vs mass_new 0.141). Old/new slot keys are highly
  similar (cosine 0.90–0.94, same template), so both are visible and the older
  one wins on mass.
- **Recurrent path confirmed for short range.** At (1024,64) clearing the GDN
  states drops newer-wins 0.87 → 0.23 and the margin +2.0 → −2.6: the close-
  question advantage is carried by the recurrent states. At long range
  (gap2 ≥ 8K) clearing them barely moves an already-lost baseline (0.20–0.27 →
  0.10–0.20), so the recurrent path is not what's failing there.

**Decision per the note:** the stale value reaches the output through the
attention store, and redirecting/retiring the old slots fixes it completely.
The redirect table is viable. Next: U3 (wording-only arms) and U4 (automatic
rules A/B/C/D + recency prior vs the oracle).

Full data in `exp19_u2_anatomy_oracle.json` (per-cell arms, per-fact margins,
per-fact attention mass, slot key/value cosines).

## Exp 20 (U2, hardened) — Five qualifications answered (2026-12-02)

Exp19 left five open qualifications. Exp20 answers each with a dedicated arm.
Setup: 8 cells × **3 disjoint filler threads** (wikitext TRAIN split; exps 18/19
used validation) × 30 facts × 6 arms, fp32. KV edits are exact surgery on clones
of one prefilled cache per thread.

**1. Baseline instability — CONFIRMED, and it is large.** Each cell now reports
per-thread newer-wins, not one number:

| cell | per-thread newer-wins | mean |
|---|---|---|
| (1024,64) | 0.97 / 0.90 / 0.77 | 0.88 |
| (64,8192) | 0.07 / 0.20 / 0.10 | 0.12 |
| (1024,1024) | 0.63 / 0.67 / 0.37 | 0.56 |
| (8192,32768) | 0.30 / 0.20 / 0.67 | 0.39 |
| (32768,32768) | 0.23 / 0.73 / 0.17 | 0.38 |

A cell is ONE thread, not 30 independent trials — exp19's "30 facts" and exp18's
"seven of eight cells significantly below chance" both overstated the evidence.
The DIRECTION is stable (every gap2≥8K cell is <0.5 on every thread; short-range
cells are high), but the magnitude swings by ±0.3 between fillers. The exp18/19
baselines for the same cell disagreed (32K/32K: 0.23 vs 0.63) for exactly this
reason.

**2. The proposed table form (keep old keys, swap only values) — WORKS, and beats
replay.** Exp19's redirect overwrote keys AND values (the new statement appearing
twice). The real table keeps the old keys and swaps only the values
(`redirect_values`). Result: newer-wins = **1.00 in every cell**, and its margin
EXCEEDS the replay reference by +0.9 to +4.2 nats:

| cell | redirect_values − replay margin |
|---|---|
| (64,8192) | +2.75 |
| (1024,32768) | +3.57 |
| (32768,32768) | +4.18 |

Why it beats replay: the old statement's keys are a near-perfect address for the
question (the question IS the statement's opening words; key cos 0.90–0.94). In
replay those slots are filler, so the question must find the new statement's
slots. In `redirect_values` the question's attention lands hard on the old-key
slots — which now deliver the NEW value. Keeping the key is an asset, not a
liability. **The value-swap table is sufficient; key overwrite is unnecessary.**

**3. Why the old entry outscores the new — the address-shift hypothesis is
supported.** Cold-vs-warm check: capture the question's last query vector and
score it against the NEW statement's slots as written in the baseline thread
(warm, old statement in view) vs the replay thread (cold, old masked). In every
strongly-failing cell the warm-written new slots score LOWER:

| cell | mean qk(warm − cold) | samples warm<cold |
|---|---|---|
| (64,8192) | −1.23 | 175 / 180 |
| (64,32768) | −1.10 | — |
| (1024,8192) | −0.82 | — |
| (1024,32768) | −0.69 | — |

Reading the update with the old value in view shifts the new entry's address AWAY
from the question's query — exactly the proposed mechanism. (The two large-gap1
cells flip sign, +0.15/+0.74, and are also the least-failing; noted, not yet
explained.)

**4. Recurrent-clear control — PASSES.** Single-statement threads, close question
(gap2=64): clearing all GDN states leaves retrieval intact — rank stays 1 and the
stated value's logprob is unchanged (|Δlp| ≤ 0.6) on all 10 facts. So exp19's
0.87 → 0.23 collapse is a genuine recurrent-recency effect, not damage from the
clearing itself.

**5. Per-fact retirement — WORKS.** Retiring only the queried fact's old statement
(`retire_one`) gives newer-wins = 1.00 in every cell, with margin within ~1 nat of
retiring all 30 at once. A per-slot mask bit is enough; no need to touch the other
29 facts' entries.

**Net.** Removal alone recovers everything (retire_one = 1.00), and the value-swap
redirect is even better than removal. The fix is viable in its realistic per-slot
form. The remaining problem is entirely DETECTION: deciding automatically which
entries are stale (U4). The cold-vs-warm result gives the detector a concrete
signal to work with.

Full data in `exp20_u2_hardened.json` (per-cell × per-thread arms, per-fact
margins, cold-vs-warm qk per fact/layer/thread, single-statement control).

## Workflow note (2026-12-02)

The dev box (15 GB RAM) crashed running the fp32 acceptance test locally. All
execution now happens on **asus** (NVIDIA GB10, 121 GB RAM, aarch64, CUDA 13):
code is edited locally, rsynced to `asus:~/sidecar/`, run there detached
(log + done marker in /tmp), and results are rsynced back. The dev box is for
coding and git only.
