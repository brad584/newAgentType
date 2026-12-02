# Layer-managed memory sidecar — results report

**2 December 2026 · Olmicro 275M (`allenai/olmicro-275m-base`) · wikitext-103-raw validation**

Companion to the design note (`../../docs/resources/Layer-managed memory sidecar
maths and design note.md`). This report consolidates every experiment run against
real Olmicro weights, in verdict-first order. Per-experiment detail lives in
`FINDINGS.md`; raw data in the JSON files beside it; scripts in `../scripts/`.

Execution: asus (NVIDIA GB10, 121 GB, aarch64) — the dev box is coding-only.
Exps 1–7 ran on an RTX 4050 before that rule; exps 8–11 on asus.

---

## Verdict

**The exact design is validated end-to-end on real weights, including its central
persistence claim.** A thread whose stores are written to disk between requests,
reloaded, and fed only the latest request is the same function as one continuous
forward pass, to fp32 noise. The one design parameter that does not survive
contact with real weights is the small fixed top-K attention read: Olmicro's
attention is far flatter than the note assumed, K must grow with the thread, and
the fix is the note's own per-read bound used adaptively — optionally with the
review's tail summary, which buys a ~2× constant factor.

A second problem is now open. The stale-facts note's gate experiment (U1, §18)
shows the model does **not** resolve in-context updates: when the question sits
≥8K tokens after the newer statement, the older value wins as often as or more
often than the current one (newer-wins falls from 0.97 at (1K,1K) to 0.23 at
(32K,32K)). U2 (§19) then located the cause: the stale value reaches the output
through the **attention store** — oracle retire/redirect of the old statement's
slots recover 84–101% of the replay margin in every failing cell, and the
reverse oracle flips the answer, so the table genuinely controls it. The
value-trace explanation (which would sink the table) is refuted. The
redirect-table line is warranted and workable; U3 (wording) and U4 (automatic
rules vs the oracle) are next.

The hardened re-run (§20) confirms this in the realistic per-slot form: keeping
the old keys and swapping only the values restores the current value everywhere
(and even beats a full replay by up to 4 nats, because the old key is the
question's natural address), retiring a single fact's old slots is enough, and
the cold-vs-warm comparison supports the address-shift mechanism. Baselines are
thread-dependent (±0.3 newer-wins between fillers), so all later runs report
per-thread numbers. The remaining problem is detection.

## Scoreboard

| Question (design note) | Verdict | Evidence |
|---|---|---|
| 1. Olmicro's exact gate form | **CLOSED** | a=b=β∈(0,2); α=exp(−exp(A_log)·softplus(a_proj+dt_bias)); covered by the note's algebra. Extras: conv1d(4, SiLU) on q/k/v, in-kernel L2norm, gated output RMSNorm — all become per-thread state (§1) |
| 2. Per-head α on real text | **CLOSED** | Bimodal: half-lives 0.5 → 124K tokens. 28/64 heads mean α<0.92; 18 ≥0.998. Only 5 steady retainers (min α≥0.9); 14 of 25 high-mean heads flush. Only 3 heads uncollectable within 64K (§2) |
| 3. Left-out softmax mass vs K | **CLOSED (negative)** | Flat attention: worst heads leave 18–26% mass at K=256 (4K tokens). At fixed K=512, median p_D grows 0.10→0.23 from 4K→61K tokens. Small fixed K is unsafe; K must scale (§3, §9) |
| 4. Whole model through the sidecar | **CLOSED (pass)** | Exact path: top-1 = 1.000, max KL 3.4e-07 at 1,024 tokens (fp32). Slot-form rebuild of S matches the recurrence to ~1e-5 (§4). At 8K and 32K via the chunk-commit protocol: exact path tracks the bf16 reference (top-1 0.991/0.991, mean KL 2.8e-04 = kernel noise); slot form holds through the protocol (§11) |
| 4b. Latest-request-only use | **CLOSED (pass)** | 8 requests, disk save/reload between each (stores + conv state): top-1 = 1.000, max KL 8.6e-07, S roundtrip bitwise exact (§8) |
| 5. Position in attention keys | **CLOSED (revised)** | Exp5's R²≈0.92 was mostly topic drift (interleaved train/test). Repaired probe (exp14): held-out-doc R²=0.13; the SAME passage at offsets 8K/16K/24K has key cosine ~0.99 — **no absolute position code**; keys carry content. Contiguity stands, content-driven (§5, §14) |
| 6. Beyond 64K tokens | **CLOSED (positive)** | 72K prefill: ppl flat across the horizon, needle recall 7/7 rank-1 (incl. depths 66K/70K), α drift ≤0.037, state norms flat (§6). Redesigned (exp15): depth×distance grid 34/36 rank≤13, no-needle control shows no hallucination, same text scores identically inside vs outside the horizon. The 64K limit is a data-budget artifact; the only weakness is lexical competition for common-word answers at long distance, which appears inside 64K too (§15) |
| 7. Weights-change path | **PARTIAL** | Log replay through new weights (stage3-step0020000 vs final): GDN state drifts 24–49% relative, mean read cos ~0.93–0.95 but worst-case head reads flip sign (min cos −0.94). Attention slots more stable (cos ~0.98). Naive per-layer replay is insufficient for recurrent heads; needs full re-forward or a trained reader. End-to-end logit acceptance still open (§17) |
| 8. Channel-wise decay (GDN-2) | open | — |
| Tail summary for flat heads (review) | **CLOSED** | Real-data read error ~2× lower at every K; fixed-size all-slot means match the oracle tail; end-to-end mean KL −30–40% at K=64–256, neutral at K=512. Constant-factor win, not a scaling fix (§7, §10) |
| 5. Rebuild error vs length (fp32 vs fp64) | **CLOSED** | Slot-form rebuild error grows ~linearly in fp32 (6.7e-06 at 1K → 5.2e-04 at 64K; ~8e-03 extrapolated at 1M) but stays at machine epsilon in fp64. Live-S drift is sub-linear and tiny (1.6e-06 at 64K); read error flat ~2e-07. **Hold S in fp32, rebuild from the log in fp64** (§12) |
| 6. α on one continuous thread | **CLOSED** | With the actual clock (mean log α), 57/64 heads are fully collectable at 64K and none uncollectable — the continuous thread is kinder than cold-start chunks suggested. 25 high-mean heads never flush; fast heads flush on up to 93% of tokens (§13) |
| 8. Slot form under channel-wise decay (GDN-2) | **CLOSED** | Re-derived with a vector clock G_t = Σ log α_tj; verified exact to 3e-15–1.1e-14 across channel spreads. Deletion, collection and approximate-write rules all extend, but must use the MAX-channel weight: one slow channel (α=0.99999 among 0.9s) makes the per-channel error bound 10^4× the scalar-mean bound (§16) |
| U1. Does the model already resolve updates? (stale-facts note) | **FAIL — redirect line warranted** | 30 invented facts × 16 gap cells × 5 arms, fp32, no engine change. The newer value wins ≥95% in only 1 of 16 cells ((1K,1K): 0.97). Win rate is driven by gap2 (new→question distance): ~0.83–0.97 at gap2 ≤ 1K, collapsing to 0.07–0.30 at gap2 ≥ 8K, where the OLD value overtakes the new (margin −2.9 at (32K,32K)). Swapped arm shows the winner tracks position, not name. Failing cells target U2 (§18) |
| U2. Which slots carry each value; does redirect fix it? | **PASS — key side; redirect table viable** | On U1's failing cells, oracle retire/redirect (exact KV edits) recover 84–101% of the replay margin and restore the current value to rank 1 on all 30 facts in every cell. Reverse oracle flips the answer to the old value (the table controls the answer). Anatomy: the question puts more mass on the OLD slots (0.29 vs 0.14 at (64,8K)); old/new keys are near-identical (cos 0.90–0.94). Clearing GDN states kills the short-range advantage (0.87→0.23 at (1K,64)) but barely moves long-range failures. Value-trace explanation refuted (§19) |
| U2-hardened. Five qualifications on U2 | **ALL FIVE ANSWERED** | (1) Baseline instability confirmed: a cell is one filler thread, not 30 trials; per-thread newer-wins swing ±0.3 though direction is stable. (2) The REAL table form (keep old keys, swap only values) works: newer-wins 1.00 everywhere and beats replay by +0.9 to +4.2 nats — the old key is the question's natural address. (3) Cold-vs-warm check supports the address-shift mechanism: warm-written new slots score −0.7 to −1.2 nats lower against the question query than cold-written ones (175/180 samples at (64,8K)). (4) Recurrent-clear control passes: clearing leaves single-statement retrieval at rank 1. (5) Per-fact retirement works: newer-wins 1.00, margin within ~1 nat of retiring all 30. The remaining problem is detection (§20) |

## What the sidecar must carry (beyond the note)

Measured from the shipped code and confirmed by the acceptance runs:

1. **Conv states.** A width-4 short convolution (SiLU) runs over q/k/v before the
   recurrence. Each GDN layer's last 3 inputs are per-thread state; exp8 verified
   carry-over across request boundaries.
2. **The gate form.** β = 2·sigmoid(b_proj(x)) serves as both erase and write
   strength (negative eigenvalues allowed); α from A_log/dt_bias/softplus.
3. **fp64 (or clamped) tail statistics** if the tail summary is used: fp32
   cancellation makes the Gaussian variance negative and its exponent overflow
   (measured NaN source).
4. **fp32 is enough for everything else**: the exact path's disk roundtrip is
   bitwise; drift at 4K tokens stays ~1e-5 relative.

## The attention-read problem, and the answer

The measurements that matter for the design's cost story:

- **Flatness** (§3): at 4K tokens, median p_D per head at K=256 is 3–26%; worst
  heads at K=64 reach 0.56–0.85.
- **Growth** (§9): at fixed K=512, median p_D roughly doubles from 4K to 61K
  tokens (0.10→0.23, layer 9), with 2× content variance between blocks.
- **End-to-end consequence** (§4): at T=1024, K=64 flips 2% of top-1 tokens
  (2.2% of positions where anything was left out); K=512 restores 1.000.
- **At 8K tokens K=512 is no longer enough** (§11): top-1 0.9835, and even
  K=1024 (T/8) leaves 0.9874 — the flat heads' worst-case reads (p_D up to 0.8)
  dominate the drift.
- **At 32K tokens even K=2048 (T/16) leaves top-1 at 0.98** (§11): each doubling
  of K roughly halves mean KL (5.7e-03 → 2.8e-03 → 1.3e-03), but the exact path
  is never reached at static K. The drift scales smoothly with K, confirming
  exp9's sub-linear mass growth.
- **The bound is only informative at K≥256** (§4, review-verified): it exceeds 1
  at K=64/128 and is ~10× loose at K=256, tightening to ~2.5× at K=512.

**Design conclusion**: the sidecar should not use a static K. Use the note's
computable per-read bound as an adaptive stopping rule — grow K until the bound
falls under a threshold — and add the tail summary (§7, §10) to halve the K
needed for a given accuracy. Recurrent heads are unaffected: their reads stay
exact at O(d_k·d_v) regardless of thread length.

## Forgetting and collection (updated by measurement)

- Collection viability is per-head and better than the note feared: at mean
  α=0.9994 a slot's weight falls below 1e-3 after ~11.5K tokens, so ~80% of a
  64K log is collectable. Only 3 of 64 heads (L0h5, L1h4, L1h5) can collect
  nothing within 64K (§2, review-verified).
- **Superseded by §13 (continuous thread, actual clock)**: 57/64 heads fully
  collectable at 64K, 7 partial (8.6–80%), none uncollectable. Mean log α, not
  mean α, is the right per-head statistic.
- Error accumulation is a risk only for the 5 steady retainers (mean α≥0.99,
  min α≥0.9, all in layers 0–2); the 14 flush heads clear their own errors (§2).
  §12 measured the risk directly: live-S drift is 1.6e-06 at 64K in fp32 —
  theoretical at this scale.
- Per-head summaries should record mean log α and flush counts, not the
  arithmetic mean of α (§13 confirms: flush rates span 0% to 93% of tokens).

## Numerical precision (queue #5 answer)

Three error sources behave differently with thread length (§12):

| Source | 1K tokens | 64K tokens | Growth |
|---|---|---|---|
| Slot-form rebuild, fp32 | 6.7e-06 | 5.2e-04 | ~linear (~8e-06/1K) |
| Slot-form rebuild, fp64 | 9.0e-15 | 7.9e-13 | machine epsilon |
| Live-S drift fp32-vs-fp64 | 6.0e-07 | 1.6e-06 | sub-linear, tiny |
| Read error (S·q) | 2.0e-07 | 2.2e-07 | flat |

**Rule: hold the live S in fp32; do rebuilds from the slot log (restore,
collection validation, weights-change replay) in fp64.** They are offline
operations, and fp64 keeps them exact at any length.

## Experiment index

| § | Experiment | Script | Data |
|---|---|---|---|
| 1 | Gate form from shipped code | exp1_gate_form.py | (console) |
| 2 | Per-head α, 8,192 tokens | exp2_alpha_per_head.py | exp2_alpha_per_head.json |
| 3 | Left-out mass vs K, 4,096 tokens | exp3_topk_mass.py | exp3_topk_mass.json |
| 4 | Acceptance test, 1,024 tokens | exp4_acceptance.py | exp4_acceptance.json |
| 5 | Position probe + contiguity | exp5_position_probe.py | exp5_position_probe.json |
| 6 | Past 64K: ppl, needles, α drift | exp6_past64k.py | exp6_past64k.json |
| 7 | Tail summary, read-level error | exp7_tail_summary.py | exp7_tail_summary.json |
| 8 | Latest-request-only, 8 requests | exp8_latest_request_only.py | exp8_latest_request_only.json |
| 9 | p_D vs thread length to 64K | exp9_mass_vs_length.py | exp9_mass_vs_length.json |
| 10 | Tail summary, end-to-end logits | exp10_tail_endtoend.py | exp10_tail_endtoend.json |
| 11 | Acceptance at 8K/32K (chunk protocol) | exp11_acceptance_long.py | exp11_acceptance_*.json |
| 12 | Rebuild error vs length, fp32/fp64 | exp12_rebuild_vs_length.py | exp12_rebuild_vs_length.json |
| 13 | α on one continuous 64K thread | exp13_alpha_continuous.py | exp13_alpha_continuous.json |
| 14 | Position probe, repaired + shift test | exp14_position_probe_repaired.py | exp14_position_probe_repaired.json |
| 15 | Past-64K grid: depth×distance, control, horizon | exp15_past64k_grid.py | exp15_past64k_grid.json |
| 16 | Slot form under channel-wise decay (GDN-2) | exp16_channelwise_slotform.py | (console; synthetic) |
| 17 | Weights-change: log replay drift | exp17_weights_change.py | exp17_weights_change.json |
| — | Review claim verification | verify_review_claims.py | (console) |

## Known caveats

- One model size (275M), one corpus (wikitext validation), synthetic gates in the
  note's original checks. Error figures from real weights are flagged as such.
- Exp2 measured eight cold-start 1,024-token chunks, not one continuous thread
  — superseded by §13 (continuous 64K thread, mean log α + flush counts).
- Exp5's probe design cannot separate a position code from topic drift; only the
  contiguity curve is load-bearing (queue #7 will repair the probe).
- Exp6's needles are single distinctive sentences — the easy case for an exact
  attention store; >64K region only ~8K tokens long.
- Exp3 ran in bf16 with a hard-coded logit scale (matches the model's); exp9
  superseded it in fp32 with the model's own scale.

## Next (design-note queue)

4. Acceptance at 8K/32K — **DONE** (§11)
5. Rebuild error vs thread length — **DONE** (§12): S in fp32, rebuilds in fp64
6. α on one continuous thread — **DONE** (§13)
7. Position probe, repaired — **DONE** (§14): no absolute position code; keys
   carry content; exp5's high R² was topic drift
8. Past-64K redesigned — **DONE** (§15): depth×distance grid, no-needle control,
   same-text inside/outside horizon — no cliff at 64K confirmed
9. Weights-change path — **PARTIAL** (§17): per-layer replay drift measured;
   naive replay insufficient for recurrent heads; end-to-end acceptance open
10. Slot form under channel-wise decay — **DONE** (§16): vector clock, exact;
    collection/error rules must use the max-channel weight
