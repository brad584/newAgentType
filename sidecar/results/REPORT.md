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

## Scoreboard

| Question (design note) | Verdict | Evidence |
|---|---|---|
| 1. Olmicro's exact gate form | **CLOSED** | a=b=β∈(0,2); α=exp(−exp(A_log)·softplus(a_proj+dt_bias)); covered by the note's algebra. Extras: conv1d(4, SiLU) on q/k/v, in-kernel L2norm, gated output RMSNorm — all become per-thread state (§1) |
| 2. Per-head α on real text | **CLOSED** | Bimodal: half-lives 0.5 → 124K tokens. 28/64 heads mean α<0.92; 18 ≥0.998. Only 5 steady retainers (min α≥0.9); 14 of 25 high-mean heads flush. Only 3 heads uncollectable within 64K (§2) |
| 3. Left-out softmax mass vs K | **CLOSED (negative)** | Flat attention: worst heads leave 18–26% mass at K=256 (4K tokens). At fixed K=512, median p_D grows 0.10→0.23 from 4K→61K tokens. Small fixed K is unsafe; K must scale (§3, §9) |
| 4. Whole model through the sidecar | **CLOSED (pass)** | Exact path: top-1 = 1.000, max KL 3.4e-07 at 1,024 tokens (fp32). Slot-form rebuild of S matches the recurrence to ~1e-5 (§4). At 8K and 32K via the chunk-commit protocol: exact path tracks the bf16 reference (top-1 0.991/0.991, mean KL 2.8e-04 = kernel noise); slot form holds through the protocol (§11) |
| 4b. Latest-request-only use | **CLOSED (pass)** | 8 requests, disk save/reload between each (stores + conv state): top-1 = 1.000, max KL 8.6e-07, S roundtrip bitwise exact (§8) |
| 5. Position in attention keys | **CLOSED (positive, qualified)** | R²≈0.92 linear probe, all heads, both attention layers — but sequence-relative (no cross-text transfer) and interleaved train/test cannot separate position from topic drift. Contiguity is solid: key cosine decays monotonically with \|Δt\| (§5) |
| 6. Beyond 64K tokens | **CLOSED (positive)** | 72K prefill: ppl flat across the horizon, needle recall 7/7 rank-1 (incl. depths 66K/70K), α drift ≤0.037, state norms flat. The 64K limit is a data-budget artifact (§6) |
| 7. Weights-change path | open | — |
| 8. Channel-wise decay (GDN-2) | open | — |
| Tail summary for flat heads (review) | **CLOSED** | Real-data read error ~2× lower at every K; fixed-size all-slot means match the oracle tail; end-to-end mean KL −30–40% at K=64–256, neutral at K=512. Constant-factor win, not a scaling fix (§7, §10) |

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
- Error accumulation is a risk only for the 5 steady retainers (mean α≥0.99,
  min α≥0.9, all in layers 0–2); the 14 flush heads clear their own errors (§2).
- Per-head summaries should record mean log α and flush counts, not the
  arithmetic mean of α.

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
| — | Review claim verification | verify_review_claims.py | (console) |

## Known caveats

- One model size (275M), one corpus (wikitext validation), synthetic gates in the
  note's original checks. Error figures from real weights are flagged as such.
- Exp2 measured eight cold-start 1,024-token chunks, not one continuous thread
  (queue #6 will redo it with carried state).
- Exp5's probe design cannot separate a position code from topic drift; only the
  contiguity curve is load-bearing (queue #7 will repair the probe).
- Exp6's needles are single distinctive sentences — the easy case for an exact
  attention store; >64K region only ~8K tokens long.
- Exp3 ran in bf16 with a hard-coded logit scale (matches the model's); exp9
  superseded it in fp32 with the model's own scale.

## Next (design-note queue)

4. Acceptance at 8K/32K — **DONE** (exp11, chunk-commit protocol; exact path
   passes at kernel noise at both lengths; top-K drift confirms adaptive-K need)
5. Rebuild error vs thread length (does S need fp64?)
6. α on one continuous thread (mean log α + flush counts)
7. Position probe, repaired (cross-text rank correlation, many texts)
8. Past-64K redesigned (needle distance × depth grid, no-needle control)
9. Weights-change path (log replay vs trained reader)
10. Slot form under channel-wise decay (Gated DeltaNet-2)
