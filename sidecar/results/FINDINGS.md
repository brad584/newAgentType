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
The DIRECTION is stable on the MEAN (every gap2≥8K cell averages <0.5; short-range
cells are high), but the magnitude swings by ±0.3 between fillers, and it is NOT
stable per-thread: (32K,32K) has a thread at 0.73 and (8K,32K) one at 0.67, both
above chance. The exp18/19 baselines for the same cell disagreed (32K/32K: 0.23
vs 0.63) for exactly this reason.

**CAVEAT (post-hoc, 2026-12-02): the three threads are NOT independent across
cells.** `foff = t * per_thread + 1024` carries no cell index, so thread *t* uses
the SAME filler text in all eight cells (confirmed: thread_len is identical across
cells for each t). The `4096 * len(cells)` term in `per_thread` reserves room for
per-cell offsets that nothing consumes. The run therefore has **three filler draws
in total, not 24** — a cell's three threads are the same three fillers everywhere.
Thread 1 is the highest baseline in all three large-gap cells quoted above (0.73,
0.67, 0.20), which is consistent with a filler effect rather than three
independent samples. The per-thread spread is real but its effective sample size
is 3, not 24. Exp21 must index the filler cursor by (cell, thread).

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
from the question's query — exactly the proposed mechanism.

**The sign flip at large gap1 is now EXPLAINED — two mechanisms, split by layer.**
The two large-gap1 cells flip sign (+0.15/+0.74 pooled) and are also the
least-failing. Splitting `coldwarm` by attention layer (no rerun; the per-layer qk
was already stored) resolves it. Mean qk(warm − cold) per layer:

| cell | L4 shift | L4 warm<cold | L9 shift | L9 warm<cold |
|---|---|---|---|---|
| (64,8192) | −1.61 | 88/90 | −0.86 | 87/90 |
| (64,32768) | −1.37 | 87/90 | −0.83 | 85/90 |
| (1024,8192) | −0.97 | 89/90 | −0.66 | 85/90 |
| (1024,32768) | −0.82 | 89/90 | −0.56 | 77/90 |
| (8192,32768) | −0.06 | 66/90 | **+0.36** | 29/90 |
| (32768,32768) | −0.03 | 86/90 | **+1.52** | 0/90 |

Layer 4's shift collapses to ~0 as gap1 grows (−1.61 → −0.03); layer 9's goes
POSITIVE (+1.52 at (32K,32K), 0/90 samples warm<cold). This is the predicted
signature of two mechanisms:

- **Short gap1 — address shift (layer 4).** The recurrent layers (GDN 0–3) still
  hold the old statement when the new one is written, so layer 4 writes the new
  entry WARM and its keys move away from the question. A −1.23-nat shift cuts
  attention weight to ~0.29×, about the 2:1 old/new mass measured in exp19.
- **Long gap1 — plain competition (layer 9).** A head at α=0.998 retains ~1e-7
  after 8,192 tokens, so by gap1=32K the GDN layers have flushed the old statement
  and layer 4 writes the new entry nearly COLD — its shift vanishes (−0.03). Two
  equally-addressed entries then compete with no recency signal, which is why
  these cells fail LEAST but still fail. The positive layer-9 shift is consistent
  with layer 9's keys depending on layer 4's read of the old statement, a read
  that does not itself decay.

**CAVEAT: the cold-vs-warm check has no null.** It scores one query against the
new statement's slots in two threads — a clean key-side test, and the 175/180 is
persuasive because the comparison is PAIRED within a thread. But nothing shows
what the same subtraction gives on slots that should NOT move. Exp21 adds two
controls: the same query against an equal-length FILLER span, and against ANOTHER
fact's new statement. If the shift is specific to the queried fact's new entry,
both nulls should sit near zero.

**4. Recurrent-clear control — PASSES, but at the wrong distance.**
Single-statement threads, close question (gap2=64): clearing all GDN states leaves
retrieval intact — rank stays 1 and the stated value's logprob is unchanged
(|Δlp| ≤ 0.6) on all 10 facts. So exp19's 0.87 → 0.23 collapse is a genuine
recurrent-recency effect, not damage from the clearing itself.

**CAVEAT:** the control places the statement ~1,088 tokens before the question
(FILLER 256 + stmt + 1024 + 64), not 64. It shows clearing does not BREAK the
model; it does NOT show what clearing COSTS a statement at the distance where the
0.87→0.23 collapse was measured (gap2=64, statement immediately before the
question). Exp21 re-runs the clear control with the statement at gap2=64 so the
cost is measured at the collapse distance.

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

## Exp 21 (U2, causal) — transplant test, nulls, independent threads (2026-12-02)

Follow-up to the exp20 review. Four fixes/tests in one run: (1) the causal
key-transplant arm, (2) null controls for cold-vs-warm, (3) genuinely disjoint
filler per (cell, thread) — exp20 reused the same 3 fillers in every cell,
(4) the recurrent-clear control at the collapse distance (gap2=64), not ~1088.
4 cells × 3 threads × 30 facts × 6 arms, fp32, wikitext train.

**1. The transplant causal test CONFIRMS the two-mechanism reading.** Arm
`transplant_L`: copy the replay thread's cold-written keys into the baseline
thread's new-statement slots (positions align by construction), per layer.
Prediction: if the warm address shift causes the failure, newer-wins moves
TOWARDS 0.5 — not 1.0, because the old entry still competes.

| cell | baseline | transplant L4 | transplant L9 | transplant both |
|---|---|---|---|---|
| (64,8192) | 0.17 | **0.49** | 0.10 | 0.36 |
| (1024,8192) | 0.26 | **0.48** | 0.08 | 0.13 |
| (8192,32768) | 0.22 | 0.22 (no change) | 0.01 | 0.01 |
| (32768,32768) | 0.42 | 0.42 (no change) | 0.00 | 0.00 |

- Short gap1: L4 transplant moves newer-wins to ~0.5 (margin −3.3 → −0.2 at
  (64,8K)) — the address shift is CAUSAL for about half the deficit. It does not
  reach 1.0: the remaining half is competition the key fix cannot remove (the old
  entry keeps its own keys and mass). This is exactly the predicted signature.
- Long gap1: L4 transplant changes NOTHING (per-thread wins identical to
  baseline) — there is no L4 shift left to fix (exp20's −0.03). The residual
  failure is addressless competition, confirming mechanism 2.
- **L9 transplant is actively HARMFUL everywhere** (0.00–0.10; margins −4 to
  −10.5). At long gap1 this is consistent with the cold-vs-warm data: L9's warm
  keys score HIGHER (+1.9), so cold keys remove the new entry's only advantage.
  At short gap1 the mean qk says cold L9 keys score higher (−0.93) yet the
  transplant still hurts — mean qk is not a sufficient statistic for the softmax
  competition (a plausible factor: transplanted keys are mismatched with the
  baseline-written values in the same slots, corrupting the K–V binding). Flagged
  as a residual, not explained.
- `redirect_values` remains 1.00 in every cell (margin +27 to +30) — the fix side
  is unaffected by any of this.

**2. Cold-vs-warm nulls: the shift is content-specific but NOT fact-specific.**
Same captured question query, four spans, warm-minus-cold per layer (mean over
threads):

| cell | L4 own_new | L4 other_new | L4 gap1_filler | L4 gap2_filler |
|---|---|---|---|---|
| (64,8192) | −1.54 | −1.60 | **+2.05** | −0.24 |
| (1024,8192) | −0.97 | −1.03 | **+2.17** | −0.33 |
| (8192,32768) | −0.11 | −0.20 | **+2.20** | −0.20 |
| (32768,32768) | −0.03 | −0.05 | **+2.77** | −0.07 |

| cell | L9 own_new | L9 other_new | L9 gap1_filler | L9 gap2_filler |
|---|---|---|---|---|
| (64,8192) | −0.93 | −1.58 | +1.82 | −0.27 |
| (1024,8192) | −0.45 | −1.24 | +1.26 | −0.14 |
| (8192,32768) | +0.51 | −0.26 | +1.95 | +0.32 |
| (32768,32768) | **+1.93** | +1.30 | +2.52 | +0.76 |

Readings:
- The FILLER null passes in the strongest form: gap1 filler shifts POSITIVE
  (+2.1 to +2.8 at L4) while statement slots shift negative. The warm-context
  effect is not a uniform key-space drift; it is specific to statement content.
- `other_new` ≈ `own_new` at short gap1 (−1.60 vs −1.54). Caveat: every fact in
  the block is itself an update, so this null cannot separate fact-specific from
  block-general. What it does show: the shift is UNIFORM across the new block —
  writing statements with the old block in view shifts all of them, not a
  targeted per-fact overwrite response. **(Resolved by exp22: the uniformity is
  a repetition artefact of the copy-block layout — scattering the updates kills
  the shift entirely.)**
- At (32K,32K) L9, EVERYTHING is positive (own +1.93, other +1.30, filler +2.52)
  — the long-gap1 L9 sign flip is a general warm-context drift at L9, not
  fact-specific competition coding.

**3. Independent threads.** With disjoint fillers per (cell, thread), baselines
reproduce exp20's means within noise ((64,8K): 0.17 vs 0.12; (32K,32K): 0.42 vs
0.38) but the per-thread outliers move — exp20's (8K,32K) t2=0.67 becomes 0.20,
confirming it was a filler effect. The ±0.3 swing is between fillers, as claimed.

**4. Recurrent-clear at the collapse distance — PASSES.** Single-statement
threads with the statement 64 tokens before the question (the distance where
exp19 measured 0.87→0.23): clearing all GDN states leaves rank 1 on 10/10 facts,
mean Δlp +0.04 (at d=1024: 10/10, −0.03). Clearing costs nothing at the collapse
distance, so exp19's collapse is specifically the loss of the new statement's
recurrent recency advantage in the update competition — not general damage.

**Net.** Mechanism 1 (warm address shift, layer 4, short gap1) is now causally
confirmed and accounts for ~half the short-gap1 deficit; mechanism 2 (addressless
competition, long gap1) is confirmed by the transplant's null effect there. The
fix (value-swap redirect) is untouched. For the detector: the shift is uniform
across a written block, so write-time signals should be evaluated per-statement,
and the L9 warm drift at long gap1 means key-side counters are unreliable there —
favoring the attention-write-pattern and surprisal signals over key geometry.

Full data in `exp21_u2_causal.json` (per-cell × per-thread arms, per-fact rows,
four-span cold-vs-warm per fact/layer/thread, clear control at both distances).

## Exp 22 (U2, layout + L9) — the shift is a repetition artefact (2026-12-02)

Two questions from the exp21 review. PART A: exp21's new block repeats the old
block's 30 prefixes in the same order — is the "address shift" really
copy-following across a near-duplicate block rather than per-fact update
detection? PART B: why does the L9 cold-key transplant hurt at short gap1 —
dilution (mean q·k hides the softmax) or binding mismatch (K and V computed
together)? 4 layouts × 2 cells ((64,8K), (32K,32K)) × 3 disjoint threads, plus
6-arm L9 diagnostics, fp32.

**PART A — the shift IS mostly a layout artefact, and real-thread failure is
milder.** Newer-wins (mean over threads) and L4 qk(warm−cold) on own slots:

| cell | layout | baseline | transplant L4 | qk L4 own |
|---|---|---|---|---|
| (64,8192) | ordered (exp21 replication) | 0.18 | 0.52 | −1.51 |
| (64,8192) | shuffled | 0.24 | 0.60 | −1.52 |
| (64,8192) | scattered (updates singly through the gap) | **0.57** | 0.58 | **−0.05** |
| (64,8192) | single (1 update, 29 restatements) | **0.67** | 0.83 | −1.21 |
| (32768,32768) | ordered | 0.36 | 0.36 | −0.03 |
| (32768,32768) | scattered | 0.44 | 0.44 | −0.00 |
| (32768,32768) | single | **1.00** | 1.00 | −0.07 |

- **Scattered kills the shift** (−1.51 → −0.05 at short gap1) and the baseline
  failure with it (0.18 → 0.57). When updates arrive as single sentences among
  unrelated text — the real-thread shape — there is no measurable warm address
  shift and the model resolves about half the updates unaided.
- **Shuffling does NOT kill the shift** (−1.52, baseline 0.24). Order is
  irrelevant; the repetition of the 30 PREFIXES itself is what engages the
  copy mechanism. Consistent with copy-following heads keyed on prefix content.
- **Single keeps the shift** (−1.21) because the block still repeats all 30
  prefixes (29 as restatements) — but the baseline is 0.67 anyway, and at
  (32K,32K) a single update among restatements is resolved 100% unaided.
- Transplant L4 still recovers ~half the ordered-layout deficit (0.18→0.52,
  all three threads: 0.47/0.53/0.57 from 0.10/0.20/0.23 — exp21's "half" was
  not one filler carrying the mean), but under scattered there is nothing left
  to recover (0.57→0.58). **The exp21 "~50% from address shift" is a property
  of the copy-block design; real-thread failure is mostly competition, and
  competition alone fails less severely.**
- Per-fact failures survive in realistic layouts: single at (64,8K) fails on
  2/6 facts (u2 margin −0.7, u4 −6.8; transplant rescues u2 only) — fact-
  specific, not layout-specific. Scattered per-fact wins show no consistent
  distance gradient (corr(distance, margin) −0.41..+0.43 across threads).
- `redirect_values` = 1.00 in EVERY layout and cell (margins +26 to +36). The
  fix is layout-independent.

**PART B — L9 transplant harm: NEITHER dilution NOR binding.** Diag arms at
(64,8K), 3 threads × 30 facts:

| arm | newer-wins | lp_old (t0f0) | lp_new (t0f0) | L9 mass own_new |
|---|---|---|---|---|
| baseline | 0.11 | −1.6 | −0.6 | 0.1947 |
| transplant_l9 (block) | 0.04 | −0.6 | −2.4 | 0.1454 |
| transplant_l9_kv | 0.03 | −0.7 | −2.3 | 0.1454 |
| transplant_l9_own (queried fact only) | 0.03 | −0.6 | −2.4 | 0.1466 |
| transplant_l9_own_kv | 0.02 | −0.7 | −2.3 | 0.1466 |

- **Dilution refuted**: own-only transplant is exactly as harmful as block
  transplant (identical lp values to 0.1 nat; other-fact mass unchanged at
  0.067). Nothing is being pulled onto other facts' slots.
- **Binding mismatch refuted**: adding the cold values changes almost nothing
  (max |Δlp| 0.26 nats at (32K,32K); ~0.1 at short gap). The K–V pairing is
  not the issue.
- **What the decomposition shows instead**: the harm is two-sided — lp_old
  RISES ~1 nat and lp_new FALLS 2–13 nats, even though the old statement's
  slots are untouched.
- **RETRACTED (review, 2026-12-02): the "recomputed query" explanation is
  wrong.** L9 is the LAST layer: the question's L9 query is built by layers 0–8,
  none of which reads L9's cache (GDN states never see it; L4 never sees it;
  L9's own outputs at earlier question tokens go only to the logits). So in
  every L9 arm the L9 query is bit-identical to baseline — and the same holds
  for the edited layer generally (an L4 edit leaves L4's query fixed; only L9's
  query moves). The exp20/21 frozen-query counterfactual was EXACT for the
  layer being edited and overstated nothing there. That leaves a real
  contradiction at (64,8K): with the query fixed, mean q·k said cold keys score
  HIGHER on own_new (−0.86 warm−cold), yet lp_old gains ~1 nat and lp_new loses
  2–13. Suspect: the mean averages over slots and heads while the softmax mass
  sits in a few retrieval heads and specifically the value-token slots.
  **(RESOLVED by exp23 Part A: exactly this — the mean-qk rise lands on prefix
  and other-fact slots; L9's value-slot mass is flat under the transplant while
  L4's shifts old→new.)** At (32K,32K) the common-drift story stands
  independently: mass on
  own_new collapses 0.2625 → 0.0625 — the transplanted slots lose the +1.9-nat
  warm bonus every neighbour keeps.
- L4 transplant raises L9 mass on own_new (0.1947 → 0.2234) without touching
  L9. Reading (revised per review): NOT compensation — REINFORCEMENT. L4 now
  pulls in more of the new value; L9's query is built partly from that read, so
  L9 addresses the new slots better. One layer reinforces the next.

**Net for the detector.** The key-geometry shift is a block-level repetition
effect, not a per-fact update signal — DROP it as a detection signal, as the
review proposed. U4's default thread design must be single-update and
scattered layouts; a detector evaluated on ordered copy-blocks could learn to
spot repeated blocks instead of updated facts. The per-fact signals that
survive: the new statement's own attention pattern while being written, and
value-token surprisal — neither depends on the copy-block layout. The fix side
(value-swap redirect) is 1.00 in every layout, so none of this threatens the
table.

Full data in `exp22_u2_layout_l9.json` (per-thread layout arms with per-fact
rows and coldwarm; diag arms with per-fact attention mass on own_old/own_new/
other_new/prompt spans per layer).

## Exp 23 — exact softmax resolves the L9 contradiction; scattered reference grid (2026-12-02)

Four parts. The review correctly retracted exp22's "recomputed query" story: L9
is the last layer, so editing its cache cannot change its query. Part A verifies
this and resolves the resulting contradiction; Parts B–D rebuild the reference
numbers on the scattered layout the review asked for.

**PART A — the contradiction was the averaging, exactly as guessed.** Frozen
baseline query (bit-identical across L9 arms — asserted 30/30; L4 edit changes
only L9's query, 0/30, confirming the layer argument). Exact per-head softmax
mass, warm vs cold keys, with the VALUE-token slot split from the PREFIX slots
(value offset = common-prefix length of question and statement):

| layer | span | warm mass | cold mass | verdict |
|---|---|---|---|---|
| L4 | own_new_VALUE | 0.0545 | **0.1375** | rises 2.5× |
| L4 | own_old_VALUE | 0.1954 | 0.1332 | falls |
| L9 | own_new_VALUE | 0.1086 | **0.1069** | FLAT |
| L9 | own_new_PREFIX | 0.0175 | 0.0340 | rises (tiny) |
| L9 | other_new (block) | 0.0589 | 0.1562 | dilution |
| L9 | qk_own_new (mean) | 10.08 | 10.96 | **+0.88** |

The mean q·k that exp20/21 reported (+0.88 at L9, "cold scores higher") is real
but it lands on the PREFIX slots and, for the block transplant, on OTHER facts'
new slots — NOT on the value-token slot that carries the answer. The exact
value-slot mass at L9 is FLAT (0.1086 → 0.1069). At L4 the same transplant
DOES shift value mass old→new (own_new 0.055→0.138, own_old 0.195→0.133).
**That is why L4 transplant recovers ~half the deficit and L9 does nothing:**
the averaging over prefix-dominated slots and over heads hid it. Per-head, the
split is sharp — at L4 heads h2/h3/h5 each move +0.19/+0.19/+0.11 onto the new
value slot; at L9 only h6 shifts old→new (own_old 0.407→0.311, own_new
0.089→0.172) while the dominant old-retrieval heads h0/h2/h4 LOSE new-value
mass. The review's guess ("the mass sits in a few heads and a few slots; the
average hides it") is confirmed, refined to: it is specifically the value-token
slot vs the prefix slots. "Out of distribution" is now an explanation, not just
a description: the cold keys raise span-mean q·k but not value-slot mass at L9,
so the retrieval read does not move.

**PART B — there IS a strong lexical no-memory prior.** Old/new values scored
with neither statement in the thread (filler only) give large fact-specific
margins: fact0 +7.33, fact6 −7.28, fact10 +6.82, fact2 −5.81. So some raw
"wins"/"losses" are the model preferring one value word regardless of memory.
All Part D margins are reported prior-subtracted as well as raw. (u4 — the
single-layout fact that resisted transplant at −6.8 — has prior margin +0.72,
so its failure is NOT purely lexical; it is a genuine memory failure.)

**PART C — the write-time attention signal is STRONG in the scattered layout.**
During prefill, each new statement's own tokens attend to the OLD statement's
slots far more densely than to other facts' old slots. Separation =
density(own_old) / density(other_old), per fact:

| cell | L4 sep (mean, min, max) | L9 sep (mean, min, max) |
|---|---|---|
| (64,8192) | 51 (14, 127) | 35 (12, 97) |
| (32768,32768) | 77 (12, 203) | 41 (7, 148) |

Even the worst fact separates 7–20×. The new statement looks back at the exact
old statement it supersedes while being written, at BOTH attention layers, and
this does not depend on the copy-block layout (measured in scattered). **The
write-time attention signal is viable for the detector** — it does not have to
lean on surprisal alone. Separation is if anything larger at long gap1 (L4 77×
at 32K), so unlike rule D it does not fade with distance.

**PART D — scattered reference grid (replaces the U1 ordered grid).** 8 cells ×
5 disjoint filler threads, scattered layout, raw and prior-corrected newer-wins:

| cell | base raw | base corrected | redirV | per-thread base (raw) |
|---|---|---|---|---|
| (1024,64) | 0.78 | 0.59 | 1.00 | 0.90/0.90/0.77/0.63/0.70 |
| (64,8192) | 0.44 | 0.45 | 1.00 | 0.33/0.37/0.30/0.77/0.43 |
| (64,32768) | 0.50 | 0.48 | 1.00 | 0.27/0.83/0.40/0.67/0.33 |
| (1024,8192) | 0.49 | 0.50 | 1.00 | 0.37/0.57/0.30/0.50/0.70 |
| (1024,32768) | 0.35 | 0.43 | 1.00 | 0.37/0.27/0.20/0.73/0.17 |
| (8192,32768) | 0.29 | 0.36 | 1.00 | 0.20/0.33/0.17/0.50/0.23 |
| (32768,32768) | 0.29 | 0.37 | 1.00 | 0.37/0.13/0.50/0.17/0.30 |
| (1024,1024) | 0.78 | 0.55 | 1.00 | 0.80/0.77/0.87/0.83/0.63 |

- The prior matters most at SHORT gap2: (1024,64) and (1024,1024) drop from
  0.78 raw to 0.59/0.55 corrected — the raw short-gap2 success was partly
  lexical prior, not memory. Long-gap cells correct UP slightly (0.29→0.37).
- The honest memory-only picture: ~0.55–0.59 at short gap2, ~0.35–0.50 at long
  gap2. Still a 40–65% wrong-answer rate without the fix — competition is real
  and the table is still needed, but milder than the ordered-block U1 grid
  suggested (which bottomed at 0.07).
- `redirect_values` = 1.00 raw AND corrected in every cell. The fix is
  layout-independent and prior-independent.
- Per-thread spread persists (±0.3) even with 5 disjoint fillers — the baseline
  is genuinely filler-sensitive; report per-thread, never the mean alone.

**Net.** The L9 contradiction is resolved (averaging artifact; value-slot mass
flat at L9, rises at L4). The detector has a strong, distance-robust write-time
attention signal (Part C, 7–203× separation in the realistic scattered layout).
The scattered prior-corrected grid is the new reference. The fix is unchanged.

Full data in `exp23_u3_exactmass_prior_grid.json` (per-fact exact softmax
warm/cold/cold_own per head per layer; prior margins; per-fact write-time
attention densities; scattered grid per-thread per-fact raw + corrected).

## Exp 24 — L9 logit accounting; counterbalance; value-slot redirect; paraphrase (2026-12-02)

Closes the anatomy (Part A, done once as requested), replaces prior-subtraction
with direction counterbalance (Part B), and tests the fix under value-slot-only
mapping and paraphrased updates (Part C).

**PART A — the L9 accounting: the drop sits in the value slots, as predicted.**
L9 is the last layer, so its attention output → logits chain was replicated
manually (per-head p@V, elementwise gate, o_proj, post-attention norm +
residual, FFN block, final norm, unembedding) and asserted against the model's
logits (replication error < 0.05, top-1 identical; softmax replication < 1e-4).
The logit margin (new−old, first value token) was decomposed by head × span
group via one-at-a-time perturbation of the warm attention row with the
warm→cold mass difference, warm vs cold. Five facts were selected by largest
lp_new drop; two (fact19, fact12) proved degenerate — old and new share the
first value token (" the", " Queen"), so their first-token margin is
structurally 0 and they contribute nothing. The three informative facts:

| fact | full effect | own_new_value | own_old_value | all other spans | residual |
|---|---|---|---|---|---|
| 2 | −8.65 | **−6.82** | −2.61 | −0.32 | +1.10 |
| 1 | −5.44 | **−4.42** | −0.57 | −0.03 | −0.41 |
| 10 | −3.35 | **−2.75** | −0.46 | −0.14 | −0.11 |

own_new_value + own_old_value carry **90–95%** of the full effect; prefix,
filler, prompt and other statements together carry ≤0.3 nats. The heads vary by
fact (fact2: h2 −5.4, h4 −3.4, h0 −1.6; fact1: h6 −2.3, h0 −2.0; fact10: h5
−1.7, h0 −1.3) but are always the few heads that hold value-slot mass. **The
anatomy is complete: the transplant's harm is the loss of new-value-slot mass in
a handful of retrieval heads, exactly where exp23 said the mass lives.** (Done
once; the degenerate-fact selection is a known limitation — a rerun filtering
shared-first-token facts would only sharpen it.)

**PART B — direction counterbalance replaces prior subtraction.** Each cell runs
AB (old early / new scattered) and BA (new early / old scattered), 3 fillers ×
2 directions. The headline is P(late-position value wins) — the lexical prior
attaches to the value WORD, so it inflates new-wins in AB and deflates it in BA,
cancelling by construction. (The cancellation is visible: at (1024,64)
new_AB=0.78 but new_BA=0.09; P(late) is 0.84 in both directions.) Bootstrap CIs
are over THREADS (facts within a thread move together: pairwise agreement
0.58–0.85 vs 0.5 chance).

| cell | P(late) | 95% CI (threads) |
|---|---|---|
| (1024,64) | 0.84 | [0.74, 0.92] |
| (1024,1024) | 0.74 | [0.63, 0.83] |
| (64,8192) | 0.48 | [0.39, 0.58] |
| (1024,8192) | 0.51 | [0.37, 0.64] |
| (64,32768) | 0.54 | [0.39, 0.66] |
| (32768,32768) | 0.42 | [0.31, 0.53] |
| (1024,32768) | 0.35 | [0.22, 0.48] |
| (8192,32768) | 0.27 | [0.14, 0.41] |

Reading: short gap2 keeps genuine recency (0.74–0.84). Long gap2 sits at or
BELOW 0.5 — at (8192,32768) the FIRST statement wins 73% of the time, in line
with the first-wins result of Chattaraj & Raj. The prior-subtracted exp23
numbers and these agree in direction; the counterbalance is the cleaner
estimate and is now the reference.

**PART C — value-slot-only redirect is sufficient, and the fix survives
paraphrase.** C1 (verbatim scattered): redirecting ONLY the value-token slots
gives newer-wins 1.00 (rank-1 1.00/0.99), identical to full-span redirect and
retire_one. C2 (10 paraphrased updates, different wording and lengths, value
span exact by token concatenation): the model resolves paraphrased updates
**0.00–0.07 unaided** — paraphrase kills resolution entirely. Yet
redirect_full, redirect_vslots AND retire_one all reach 1.00 (rank-1
0.97–1.00). Full-span position-aligned redirect works on paraphrase even when
the value offsets do not align (5/10 facts misaligned): the question reads the
OLD slots, and overwriting them with the new statement's values delivers the
answer regardless of which new slot each old slot received. **The value-swap
table needs no wording match and no length match; value-slot-only mapping is
enough; retire_one remains the alignment-free fallback and also scores 1.00.**

Full data in `exp24_accounting_counterbalance.json` (per-fact accounting
components by head × span; counterbalanced grid per direction per thread with
bootstrap; value-slot and paraphrase arms per thread per fact).

## Exp 25 (U4) — write-time detection: WHERE works, WHETHER splits cleanly on two of three negatives (2026-12-02)

The detection question, measured at the natural point — the new statement's
value token. One mini-thread per (fact, class, gap1): filler + EARLY statement +
filler(gap1) + TEST statement + filler, all statements built by token
concatenation so value spans are exact. Four classes: **update** (same prefix,
new value — should fire), and three negatives that must NOT fire: **restate**
(same statement again), **attr** (different attribute of the same entity),
**nearmiss** (shared opening, different subject). At the test value token we
record surprisal of the actual token, p_early (probability the model put on the
EARLY value's first token there), the actual token's rank, and attention density
(L4/L9) from the value token onto the early statement's slots vs a length-matched
filler span. 10 facts × 4 classes × gap1 ∈ {64, 1K, 8K, 32K}, disjoint filler.

**The separability structure is clean for two of the three negatives:**

| gap1 | class | surprisal | p_early | rank_v | ratioL4 |
|---|---|---|---|---|---|
| 1024 | update | 7.09 | 0.878 | 1291 | 2986 |
| 1024 | restate | **0.18** | 0.858 | **1** | 4481 |
| 1024 | attr | 8.44 | **0.339** | 1937 | 972 |
| 1024 | nearmiss | 7.45 | 0.705 | 1470 | 3431 |

(The same pattern holds at every gap1.)

- **Surprisal cleanly excludes restate.** Restate is the only class with low
  surprisal (0.10–0.19 vs 6.9–8.7 for the rest) and rank 1 — the value is
  exactly expected. A surprisal threshold ≥ 2 gives **zero restate false
  positives at every gap1**. This is the value-token mismatch doing its job:
  the model read the early entry, predicted the early value, and a restatement
  delivers exactly that.
- **p_early cleanly excludes attr.** Attr is the only class with low p_early
  (0.28–0.43 vs 0.71–0.92 for the rest): a different attribute means the model
  did NOT predict the early statement's value at this position. p_early > 0.5
  excludes attr.
- **Nearmiss is NOT excluded by either signal.** It overlaps update on both
  surprisal (7.4–8.2) and p_early (0.71–0.87), because it differs from update
  only in the SUBJECT (prefix), and we are measuring at the VALUE position.
  From the value token's point of view, "Florin's capital changed" and "Floren's
  capital was stated" look identical: high surprisal, high p_early, strong
  attention to the early statement (ratioL4 1257–13335, comparable to update).

**Rule sweep (oracle: update = fire).** Attention alone is useless as a WHETHER
signal (P = 0.25 at R = 1.0 — it fires on everything that shares the prefix,
which is exactly the WHERE property). The combined rule (attn_ratio > φ AND
p_early > ψ AND surprisal > θ) reaches:

| gap1 | best combined | P | R | FPs by class |
|---|---|---|---|---|
| 64 | (5, 0.1, 4) | 0.39 | 0.70 | restate 0, attr 4, nearmiss 7 |
| 1024 | (5, 0.2, 4) | **0.44** | 0.70 | restate 0, attr 3, nearmiss 6 |
| 8192 | (5, 0.1, 4) | 0.39 | 0.70 | restate 0, attr 4, nearmiss 7 |
| 32768 | (5, 0.1, 4) | 0.39 | 0.70 | restate 0, attr 4, nearmiss 7 |

**Reading.** The write-time attention signal finds the candidate (WHERE) and is
distance-robust, as exp23 showed. The value-token mismatch decides WHETHER, and
it separates restate (via surprisal) and attr (via p_early) perfectly. The
precision ceiling (~0.4) is set entirely by **nearmiss**, which is ambiguous
with update at the value position — the distinguishing feature (the subject) is
in the prefix, not the value. **The fix is a subject-match check, not a better
value signal:** fire only if the test statement's prefix matches the early
statement's prefix (same entity), in addition to the value-token mismatch. That
check is cheap, needs no model, and is exactly the structure the MemStrata clue
pointed to ("detect by the part that stays the same"). Attr is excluded by
p_early but would also be caught by a stricter subject+relation match; the two
negatives that survive to a prefix-match detector are attr (different relation)
and nearmiss (different subject), both resolvable by comparing the shared prefix
span rather than the value.

**The prefix-match gate, verified on the stored definitions (no model).** Exact
token-prefix comparison of test vs early statement: it fires on update and
restate, and blocks attr and nearmiss on all 10 facts. Combined with the
surprisal threshold (which blocks restate), the pipeline — write-time attention
finds the candidate, value-token mismatch confirms a change, exact prefix match
confirms the same subject — fires on update and only update: **precision 1.0,
recall 1.0 on this verbatim dataset**.

One tension to record: the nearmiss prefixes deliberately share 4–7 of 8–10
words with the early prefix (e.g. "The capital of the Republic of Floren" vs
"...Florin"). So the gate must be exact-or-near-exact; a fuzzy prefix matcher
tuned for paraphrase robustness would let nearmiss through. Exact match is the
right gate for verbatim threads but is precisely what breaks under paraphrase
(exp24 Part C changed the prefix entirely), where the subject must be matched
semantically/structurally instead of literally.

**Net.** WHERE (write-time attention) is solved and distance-robust. WHETHER
(value-token mismatch) cleanly rejects restatements and different-attribute
statements. The remaining false positives are near-misses, which require a
prefix/subject-match gate on top of the value signal — a structural check, not a
learned one. U4's next step is to add that prefix-match gate and re-measure
precision, and to test it under paraphrase (where the prefix itself changes).

Full data in `exp25_u4_detection.json` (per-event surprisal, p_early, ranks,
per-layer attention densities; full rule sweep with per-class false positives).

## Corrections from review (2026-12-02) — four points confirmed against the data

**1. Prior subtraction distorted the short-gap2 headline; counterbalance is right.**
Exp23 (scattered grid, prior subtracted) gave 0.55–0.59 at short gap2; exp24
(direction counterbalance, same scattered layout) gives P(late) = 0.74–0.84.
Since both use the identical layout `[filler][old_block][scattered new]`, the gap
is the correction method, not the data. Checking exp23's (1024,64) cell per fact:
in **18/30 facts the prior margin is larger in magnitude than the raw memory
margin**, so the "corrected" number is dominated by −prior, not by memory — e.g.
fact26 has prior +11.27 but raw margin +2.18, and subtraction yields −9.08 for a
fact that WINS on every thread. Subtraction also assumes prior and memory add in
log space, which breaks once the winning value saturates (winning lp mean −1.26,
min −2.90 — near-certain, so a 7-nat prior cannot move it much). **The realistic
short-gap2 failure rate is ~20% (P(late) 0.74–0.84), not ~40%.** Long gap2 is
unchanged by the method (0.27–0.54 either way). The counterbalanced P(late) is now
the reference; prior-subtracted numbers are retained only for continuity.

**2. "Facts move together" is two effects; use the pigeonhole bootstrap.**
Agreement of a fact's winner ACROSS threads (0.58–0.85 vs 0.5 chance) is a FACT
effect (some facts fail whatever the filler); co-success of facts WITHIN a thread
is a THREAD effect. Thread-only bootstrap handles only the second. Implemented
Owen's pigeonhole bootstrap (resample thread-indices and fact-indices
independently) on the exp24 grid: CIs widen 1.21–1.67× over thread-only, and no
conclusion flips. Short-gap2 P(late) 0.84 [0.70, 0.95]; long-gap2 (8192,32768)
0.27 [0.12, 0.44]. All later intervals should use the two-way resample; it errs
slightly toward overestimating variance, which is the safe direction.

**3. The degenerate facts are a measurement problem, not a model one.** Where old
and new values share their first token (" the", " Queen"), the first-token margin
is zero by construction. exp24 Part A selected 2 such facts (19, 12) and they
contributed nothing. The fix is to score the whole answer (as exp20 does) or
filter shared-first-token facts when selecting. Recorded as a lesson.

**4. The P 1.0 / R 1.0 prefix-match result used the answer key.** The exact
prefix comparison was checked against the stored fact definitions, so it knew
where each statement starts and what its prefix is. A live thread has neither.
Read 1.0/1.0 as an UPPER BOUND on the subject-match gate, not an achieved
operating point. The live detector must find statement boundaries and subjects
from the thread alone (the write-time attention signal is the candidate for
finding boundaries; subject extraction is open).

## Exp 26 (U4, alignment) — the naive subject-alignment signal does NOT separate update from near-miss (2026-12-02)

Test of the per-word proposal: at each SUBJECT token of the test statement,
attention density onto the early statement's SUBJECT span vs its VALUE span vs a
length-matched filler span (and the same from the test VALUE tokens). 10 facts ×
4 classes × gap1 ∈ {64, 1K, 8K, 32K}, disjoint filler.

**The "same who" signal as proposed does not work.** subj→early_subject density:

| gap1 | update | nearmiss | attr | pairwise upd>nearmiss |
|---|---|---|---|---|
| 64 | 0.0475 | 0.0450 | 0.0349 | 0.54 (L4), 0.50 (L9) |
| 1024 | 0.0396 | 0.0388 | 0.0268 | 0.48, 0.59 |
| 8192 | 0.0276 | 0.0253 | 0.0216 | 0.57, 0.56 |
| 32768 | 0.0241 | 0.0200 | 0.0139 | 0.67, 0.46 |

Pairwise separability of update vs nearmiss is ~chance (0.46–0.67) at every gap1
and both layers. The reason is structural and exactly the NoLiMa/alignment
prediction in reverse: the near-miss subject shares 4–7 of 8–10 WORDS with the
early subject, so most of its subject tokens are literally the early subject
tokens and attend to them just as strongly. The difference between update and
near-miss lives in 1–3 tokens (the entity name), which the span-mean washes out.
attr DOES separate (lower everywhere — different relation wording), and the
filler null is clean (≤0.0006). Distance dependence: all densities fall ~2× from
gap1=64 to 32K (0.048→0.024), so the alignment signal fades with distance even
verbatim, consistent with the literal-match degradation caveat.

**One signal in the data DOES separate restate:** val→early_value density is
0.08–0.13 for restate vs 0.02–0.05 for update/nearmiss and 0.004–0.02 for attr
(the identical value token attends hard to its earlier copy) — an alternative
restatement detector to surprisal. But nothing here separates update from
nearmiss.

**The refinement this implies (exp27):** split the test subject tokens into
those that MATCH the early subject token-for-token and those that don't. An
update has zero unmatched tokens; a near-miss has 1–3 (the entity name). The
discriminator is the alignment of the UNMATCHED tokens: near-zero for an update
(nothing to measure / nothing misaligned), positive for a near-miss whose novel
subject tokens should not attend to the early subject. This is still an
upper-bound construction (it uses token equality with the early statement, i.e.
the answer key, to define "matched") — the live version must derive the match
from the thread itself.

Full data in `exp26_u4_alignment.json` (per-event per-layer subject/value
attention densities onto early subject/value/filler spans; separation and
pairwise discriminability tables).

## Exp 27 (U4, alignment refined) — novel subject tokens: presence separates, attention does not (2026-12-02)

Exp26's refinement, tested directly. Each test statement's subject tokens are
split into MATCHED (token id present in the early statement's subject span) and
NOVEL. 10 facts × 4 classes × gap1 ∈ {64, 1K, 8K, 32K}.

**Q1 — novel-token COUNT separates perfectly, at every gap1.** update and
restate have **0 novel subject tokens on 10/10 facts**; attr and nearmiss have
1–3 novel tokens on 10/10 facts (never zero). The counts are identical across
gap1 (they are a property of the token sequences, not the thread). So the mere
PRESENCE of a novel subject token separates {update, restate} from {attr,
nearmiss} with no errors — but that is token equality against the early
statement, i.e. the answer key, so it is an upper bound exactly like exp25's
exact prefix match. Within {update, restate} the count cannot separate (both 0);
surprisal still does that. Within {attr, nearmiss} the count cannot separate
(both 1–3); only attention could.

**Q2 — novel-token attention does NOT separate attr from nearmiss; it points the
WRONG way.** Where novel tokens exist, their attention to the early subject vs
the matched tokens' attention:

| gap1 | class | novel→eSubj (L4) | matched→eSubj (L4) |
|---|---|---|---|
| 64 | attr | 0.0171 | 0.0383 |
| 64 | nearmiss | **0.0450** | 0.0453 |
| 32768 | attr | 0.0030 | 0.0160 |
| 32768 | nearmiss | **0.0150** | 0.0211 |

For attr, the novel (different-relation) tokens attend to the early subject
~2–5× LESS than the matched tokens — sensible, the relation changed. For
nearmiss, the novel (different-entity) tokens attend to the early subject just
as much as the matched tokens (0.045 vs 0.045 at gap1=64; 0.015 vs 0.021 at
32K). **The model does not use attention to flag that the entity changed**: the
novel entity name in a near-miss still routes attention to the early statement's
subject, because the surrounding words are nearly identical. So attention gives
no signal to separate attr from nearmiss at the novel tokens — the two classes
that the count cannot tell apart. (L9 shows the same pattern, slightly stronger
for nearmiss.)

**Net.** The per-word decomposition confirms the structure: who/what/value each
has a natural check, and two of the three work — surprisal (value ≠ predicted →
not a restatement) and p_early (early value not predicted → not the same
attribute). The subject check works as PRESENCE (novel-token count) but only via
token equality (answer key), and the hoped-for attention-based subject check
fails: novel entity tokens do not reduce attention to the early subject. **The
near-miss problem reduces to entity matching, and no measured internal signal
does it; it needs either literal/structural subject comparison (upper bound) or
a semantic matcher.** This is consistent with the review's NoLiMa caveat
(literal-match retrieval is what works) and its pronoun caveat (attention is one
route, not a reliable one).

Full data in `exp27_u4_alignment_unmatched.json` (per-event matched/novel
subject-token counts and per-layer attention densities onto the early subject).

## I1 (interface test plan) — per-sentence commit + single-token decode acceptance (2026-12-02)

First experiment of the management-interface test plan (`docs/resources/Sidecar
management interface research basis, verification and test plan.md`). Closes the
exp8 caveat "prefill only; single-token decode through the sidecar not yet
tested" and the design's open item 7 (per-sentence commit).

**Setup.** 1,531 wikitext tokens: 1,019 prefill tokens split into 53 sentences
across 4 requests (per-sentence commit — each sentence's forward reads the
stores the previous sentence committed), then 512 single-token decode steps
(one-token forwards through the reloaded stores, conv states carried in memory).
Stores saved to disk and reloaded at every request boundary (exp8 protocol).
Reference: one unmodified single-pass forward over the whole sequence, fp32,
eager, repo torch kernels. No overlay exists yet — the engine's exact path IS
the overlay-at-defaults read (bias 0, σ identity).

**Result: PASS.**

| Segment | top-1 | max rel logit-norm diff | mean KL | min cosine |
|---|---|---|---|---|
| ALL (1,531) | **1.000** | 4.9e-6 | 1.2e-9 | 0.999996 |
| PREFILL (1,019) | **1.000** | 2.7e-6 | 2.9e-9 | 0.999997 |
| DECODE (512) | **1.000** | 4.9e-6 | −2.4e-9 | 0.999996 |

All within fp32 noise, same regime as exp4/exp8. Save/load roundtrip exact
(GDN S rel err 0.0, attn slot counts match).

**Conclusions.**
1. R1 holds under the design's commit protocol: per-sentence commit and
   single-token decode through the sidecar reproduce the unmodified model.
2. The engine's write-then-read path works at S=1 (decode) with conv state
   carried — the design's step-6 "decode with the overlay as committed" is
   mechanically sound at defaults.
3. Cost note (feeds I3): 53 sentence commits + 512 decode steps ran in ~1 min
   on the GB10 at 1.5K tokens; per-sentence commit overhead is not yet measured
   against whole-request prefill (I3's job).

Script: `scripts/i1_decode_acceptance.py`; data: `results/i1_decode_acceptance.json`.

## I2 (interface test plan) — overlay mechanism == exp20's KV surgery, in the real model (2026-12-02)

Test-plan item I2. The design implements control operations without touching
stored rows: **retire** = per-slot additive −∞ score bias (float attention mask
added before the softmax), **redirect** = value overlay on a working copy of V
(σ read, keys and stored values untouched). Exp20 measured the same operations
as exact KV surgery on cache clones (row deletion via `index_select`, in-place
value overwrite). Checks C1/C2 proved the forms identical in float64 on random
data; I2 verifies it in the real model, fp32, on the full exp20 grid: 8 cells ×
30 facts × 4 arms (baseline, retire_all, retire_one, redirect_values), both
mechanisms, 960 comparisons.

**Result: PASS.**

| Arm | median \|lp diff\| | p95 | max | verdict |
|---|---|---|---|---|
| baseline | 0.0 | 0.0 | 0.0 | **bit-exact** (patched forward transparent) |
| redirect_values | 0.0 | 0.0 | 0.0 | **bit-exact** (σ read == value overwrite) |
| retire_all | 1.6e-4 | 6.6e-4 | 1.46e-3 | fp32 rounding (see probe) |
| retire_one | 1.4e-4 | 5.7e-4 | 1.36e-3 | fp32 rounding (see probe) |

new_wins identical on all 960 comparisons; rank flips ±1–2 among thousands on
20 retire comparisons, all near ties.

**Root cause of the retire-arm diffs — measured, not assumed.** The first full
run "failed" a naive 1e-3 gate on 20/960 comparisons, all retire arms. A
whole-model fp64 rerun is impossible (fla triton kernels reject fp64:
RMSNorm `fp_downcast_rounding` error), so the probe
(`scripts/i2_fp64_probe.py`) isolated the read on real captured data: the
question's last query at layers 4/9 against the unedited cached K/V, computed
both ways in fp32 and fp64. Result: **fp64 read diff 4.4e-16 / 2.2e-16**
(machine epsilon — the mechanisms are identical, confirming C1 on real data);
fp32 read diff 2.4e-7 / 1.2e-7, amplified through 10 layers + lm_head into the
≤1.5e-3 lp diffs. The gate was then set from this measurement: exact arms must
be bit-exact, retire arms < 2e-3 with new_wins equal. Rerun: 0/960 mismatches.

**Conclusions.**
1. The interface's read path (bias mask + value overlay through the existing
   eager/SDPA float-mask mechanism) reproduces exp20's surgery on every arm and
   cell — the design's assumption "a per-slot bias and value overlay reproduce
   exp20 exactly" holds up to fp32 rounding, and exactly in fp64.
2. Redirect is bit-exact even in fp32: the σ read touches only which value each
   weight multiplies, no softmax re-normalisation, so no rounding path differs.
3. Retire via −∞ mask re-normalises the softmax over a different memory layout
   than index_select; the difference is pure fp32 summation order.

Scripts: `scripts/i2_overlay_equivalence.py`, `scripts/i2_fp64_probe.py`; data:
`results/i2_overlay_equivalence.json`, `results/i2_fp64_probe.json`.

## I3 (interface test plan) — per-sentence commit == re-prefill, and beats whole-request (2026-12-02)

Test-plan item I3, the design's commit protocol on its motivating case: a
request containing [update sentence + question] in ONE pass. Three arms per
fact, oracle supersede (redirect overlay, exp20's truncation rule, committed
after the update sentence):

- **A whole-request**: prefill the request in one pass, no overlay — the
  supersede arrives too late; the question's tokens are computed with the old
  value live.
- **B per-sentence**: prefill the update sentence, commit the overlay, prefill
  the question with the overlay active. The design's protocol.
- **C whole + re-prefill**: prefill whole (discarded), restore the
  request-boundary checkpoint, re-prefill sentence, commit, re-prefill
  question. The design's stated alternative.

Grid: gap1 ∈ {64, 1024, 8192} × 30 facts, single fact per thread, scattered
layout (filler + old statement + gap + request).

**Result: PASS.**

1. **B == C bit-exact**: max-abs logit diff 0.000e+00, top-1 1.000 on all 90
   comparisons. Per-sentence commit and re-prefill produce identical question
   logits — the two protocols are the same function; only cost differs.
2. **Contamination is real and the protocol fixes it.** 54/90 facts are
   degenerate (old/new share the first value token → margin structurally 0,
   the exp24 lesson). On the 36 non-degenerate facts per cell:

   | gap1 | new_wins A | new_wins B | margin A | margin B | B > A |
   |---|---|---|---|---|---|
   | 64 | 0.83 | **1.00** | +1.08 | **+5.24** | 12/12 |
   | 1024 | 0.92 | **1.00** | +2.33 | **+8.68** | 12/12 |
   | 8192 | 1.00 | **1.00** | +6.92 | **+10.87** | 12/12 |

   Whole-request prefill loses the update on 1–5 facts per cell and its margin
   is smaller on every fact; A-vs-B question-logit diffs run 1.7–14.4 nats.
   The contamination shrinks with gap1 (at 8192 the old statement is already
   flushed from short-range state, so A mostly wins too — but B's margin is
   still +4 nats larger everywhere).
3. **Cost** (wall time, cuda-synced, GB10): per cell of 30 facts — A 0.33 s,
   B 1.8–17.7 s, C 2.1–18.1 s. B and C are dominated by the base prefill
   (shared); the protocol overhead itself is the extra small forwards:
   B ≈ C − (one discarded whole-request pass). At these sizes per-sentence
   commit costs ~2 small forwards per request vs 1; C pays one extra
   whole-request pass on top. **B is the cheaper of the two exact options**,
   confirming the design's choice; the "many small prefill chunks may be
   slower" worry did not materialise at sentence granularity (the per-forward
   overhead is ~9 ms, small against the base prefill).

Note: the run's exit code was 134 — a `PyGILState_Release` fatal error during
interpreter finalisation, after the summary printed and the JSON was written
(a known fla/triton teardown issue, triggered while a background HF download
thread was still alive). All 90 comparisons completed; the saved JSON is
authoritative.

Script: `scripts/i3_commit_protocol.py`; data: `results/i3_commit_protocol.json`.

## Workflow note (2026-12-02)

The dev box (15 GB RAM) crashed running the fp32 acceptance test locally. All
execution now happens on **asus** (NVIDIA GB10, 121 GB RAM, aarch64, CUDA 13):
code is edited locally, rsynced to `asus:~/sidecar/`, run there detached
(log + done marker in /tmp), and results are rsynced back. The dev box is for
coding and git only.
