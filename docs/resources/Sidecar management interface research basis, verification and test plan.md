# Sidecar management interface: research basis, verification and test plan

Dec 2, 2026 · @Brad Powar

## Summary

Every claim in the [design document](https://claude.ai/artifact/1GBAt8KTtgnPxHnZQg2KFv) rests on one of four kinds of support, and this document says which. The design's maths passes 16 of 16 numerical checks. Its core mechanism is the user's measured result. Its architecture follows published systems. Its detection thresholds, judge and per-sentence commit are still untested.

| Support | What it covers |
| --- | --- |
| Published work (section 2) | separating recall from control; calling an LLM only when changing memory; explicit scope and entity decisions; keeping history and invalidating rather than deleting; exact erasure needing a suffix recompute; eviction failing on later retrieval |
| Numerical checks (section 3) | retire, redirect, soft bias, top-K bound, event-log undo, the recurrent slot identity, why naive recurrent deletion fails, the decision thresholds, MinHash and LSH, memory overheads |
| The user's experiments (section 4) | exactness of the sidecar, attention-only fixes, value redirect, detection signals, the near-miss limit |
| Not yet tested (section 6) | thresholds, the judge, paraphrase and pronoun handling, per-sentence commit, as-of triggering, compaction |

The test plan (section 5) turns each untested part into an experiment on the existing Olmicro 275M setup.

## How published work handles each design decision

Each design decision has at least one published precedent. None of these papers studies a layer-managed sidecar, so each row is support by analogy, not proof for this model.

| Design decision | Precedent | What it found or does |
| --- | --- | --- |
| Separate the recall plane from the control plane; call an LLM only when memory is about to change | [ForgetEval](https://arxiv.org/html/2606.15903) (Yang, 2026) | Thirteen configurations on 385 adversarial cases. Deterministic primitives: 62.9–68.3% overall, 5% on obfuscated identifiers, 0% cross-lingual. A write-time LLM fixed canonicalisation but scored 0% on prefix collisions. A mutation-time LLM hook: 91.7–93.2% overall, 78–85% on intent-aware deletion, about 2.3 s per case against 64–191 ms. Caveats: 253 cases were drafted by the hook's own model; on the 77 externally written cases the gain was +11.7 and +18.1 points. |
| An explicit "does this edit apply?" decision | [SERAC](https://arxiv.org/abs/2206.06520) (Mitchell et al., 2022) | Wraps a frozen model with an edit memory, a scope classifier and a counterfactual model; the classifier decides whether an input falls inside an edit's scope. |
| A per-entry radius as the near-miss guard | [GRACE](https://arxiv.org/pdf/2211.11031v5) (Hartvigsen et al.) | A codebook of key, value and radius at one layer. A query takes the nearest key's value only within that key's radius. A conflicting edit inside a radius shrinks both radii to half the distance between them. |
| Test with hard negatives | [INLAY negative result](https://arxiv.org/pdf/2608.26292) (2026) | Standard editing benchmarks contain no cases where rejecting is correct: rejecting was never the best action in 1,689 queries. Same-subject, different-relation queries in RippleEdits act as partial negatives. |
| Resolve entities explicitly | [Zep](https://arxiv.org/html/2501.13956) (Rasmussen et al., 2025); [Graphiti blog](https://blog.getzep.com/graphiti-hits-20k-stars-mcp-server-1-0/) | Candidates by embedding similarity and full-text search, then an LLM decides using names and summaries. Later, MinHash and LSH generate candidates to cut LLM calls. |
| Keep history; close a version rather than delete it | Zep | Two timelines: when a fact was true (t\_valid, t\_invalid) and when the system recorded it. A contradicting edge sets the old edge's t\_invalid to the new edge's t\_valid. Raw episodes are a non-lossy store with links back from every fact. |
| Exact erasure needs a suffix recompute | [KVEraser](https://arxiv.org/abs/2606.17034) (Li et al., 2026) | A processed span's influence reaches every later cached state, so exact erasing recomputes the whole suffix. Learned replacement states: +29.6% latency against 17.6× for recomputation, approximate, and needs training. |
| No eviction-based recall | [PACE](https://arxiv.org/abs/2611.10240) (2026) | 100K-token agent sessions, same budget: H2O 42% and SnapKV 3% of hidden tests passed. Keeping 99.6% of needed tokens resident still let accuracy fall from 93% to 64% as the definition-to-use gap grew from 2K to 90K. |
| Surprise as the signal for a write | [Titans](https://arxiv.org/abs/2501.00663) (Behrouz et al.) | Builds its memory so that a surprising event is more memorable; decay generalises recurrent forget gates. |
| A dedicated memory controller | [MemGPT](https://arxiv.org/abs/2310.08560), [MemOS](https://arxiv.org/abs/2507.03724), [Larimar](https://arxiv.org/abs/2403.11901) | MemGPT pages context between tiers by function calls. MemOS has API, scheduling and storage layers, with provenance and versions per memory unit. Larimar adds an episodic memory controller with one-shot updates and selective forgetting. |
| LLM-chosen memory operations | [Mem0 and Memory-R1](https://arxiv.org/pdf/2508.19828) | Retrieve similar entries, then choose ADD, UPDATE, DELETE or NOOP; Memory-R1 learns the choice by reinforcement learning. ForgetEval measured Mem0's write-time router at 0% on prefix collisions. |
| Store keys and values for later search | [Memorizing Transformers](https://arxiv.org/abs/2203.08913) (Wu et al., 2022) | Approximate kNN over stored (key, value) pairs; results improved with memory size up to 262K tokens. |
| The problem is real and general | [Transformers Remember First, Forget Last](https://arxiv.org/abs/2603.00270) (Chattaraj and Raj, 2026) | All 39 models tested let earlier information interfere with later more than the reverse; the earlier value actively intrudes. |
| Pronouns need more than attention | [Clark et al., 2019](https://arxiv.org/pdf/1906.04341); [pronoun fidelity, 2026](https://arxiv.org/abs/2606.16407) | Some heads track antecedents, but which heads varies by model, and models largely fail with several referents. |

Read in full text: ForgetEval, Zep, GRACE, INLAY. Read from abstracts, documentation or search excerpts: the rest.

## Maths verification

All 16 checks in interface\_check.py pass. The script uses numpy in float64 with a fixed seed and runs in seconds; it checks formulas, not the model. Random keys and values stand in for real ones, so C1–C5 prove identities that hold for any inputs, while C6b–C6c show behaviour on random data only.

| Check | What it tests | Result |
| --- | --- | --- |
| C1 retire | Bias −∞ equals the renormalised softmax and equals deleting the rows (experiment 20's method) | difference 0.0; zero mass on retired slots |
| C2 redirect | σ read equals overwriting value rows (experiment 20's redirect\_values); weights unchanged; restore exact | difference 0.0; weights change 0.0; restore bit-exact |
| C2b mass | After a redirect the new value carries the old span's mass plus its own | 0.0295 = 0.0005 + 0.0290 |
| C3 soft bias | Closed forms for M'\_R and for the ratio M'\_R / M'\_W after adding β | max error 1.2 × 10⁻¹⁵ over 200 random queries |
| C3b | β for experiment 19's masses (old 0.29, new 0.14) | equal at β = −0.728; 1:10 at β = −3.031 |
| C4 top-K | o − ô = p\_D (o\_D − ô) and the 2 p\_D max‖v‖ bound | residual 4.0 × 10⁻¹⁵; bound never exceeded in 300 trials |
| C5 event log | Undo in reverse restores the overlay; a retire overrides a redirect on the same slot | both true, bit-exact |
| C6 slot identity | Gated DeltaNet state equals the sum of decayed slot terms (Olmicro gate form) | max error 1.5 × 10⁻¹⁴ |
| C6b purge | Deleting a span's slot terms against replaying without the span (slow-decay heads) | naive deletion misses by 126× the span's true effect (0.112 on a state of norm 30.5); replay cost 400 tokens, not 12 |
| C6c fade | The same span on fast-decay heads | effect 4.2 × 10⁻⁷ of the state after 388 tokens |
| C7 act threshold | Brute-force cost minimum against C\_FA / (C\_FA + C\_miss) | 0.8334 against 0.8333 |
| C7b judge band | Brute-force band against (c\_J / C\_miss, 1 − c\_J / C\_FA) | (0.1001, 0.9799) against (0.1000, 0.9800) |
| C8 MinHash | P\[one hash equal\] against Jaccard | 0.408 against 0.408, 4,000 permutations |
| C8b LSH | Candidate probability against 1 − (1 − s^r)^b, r = 4, b = 16 | s = 0.3: 0.126 against 0.122; s = 0.5: 0.650 against 0.644; s = 0.8: 1.000 against 1.000 |
| C9 overhead | Key and value bytes per token; bias overlay share | 16,384 B per token, 15.26 GiB per million (measured 15.3); overlay 0.049% |
| C9b checkpoint | Recurrent state per checkpoint | 8.0 MiB, equal to 512 tokens of keys and values |

**One check failed first, and the fix is recorded.** C6b's first version used fast-decay heads, where the span's effect had already faded to nothing, so the test could not tell naive deletion from replay. It now uses slow-decay heads, the kind experiment 2 measured with mean α at or above 0.998, and measures the error against the span's true effect. The fast-decay case became C6c.

**Where each formula comes from.**

- The recurrence is the published [Gated DeltaNet](https://arxiv.org/pdf/2412.06464) rule.
- The decision threshold is [Elkan's](https://ijcai.org/proceedings/2001/133) cost-sensitive threshold.
- MinHash equalling Jaccard similarity and the banding formula are standard results from Mining of Massive Datasets.
- The judge band, the soft-bias closed forms, the redirect mass and the top-K identity are derived in the design document. Each is checked here, not taken from a source.

## Measured evidence the design relies on

All measurements are the user's, on Olmicro 275M on the asus machine, as reported in FINDINGS and REPORT. Statistical caveats found along the way are kept beside each result.

| Exp | Result used | Design part | Caveat |
| --- | --- | --- | --- |
| 8 | Latest-request-only through the sidecar, with save and reload, matches the full model (top-1 1.000) | R1: overlay defaults must be exact | prefill only; single-token decode through the sidecar not yet tested |
| 2, 3, 4, 9 | Attention is flat; a fixed top-K never reaches the exact path; 18 recurrent heads keep mean α at or above 0.998 | exact read by default; slow heads in C6b | — |
| 18 | Unaided, the first version often wins at distance | the need for the interface | 30 facts per cell were one trial, not thirty; superseded by later grids |
| 19 | Retiring old slots recovers 84–101% of replay margin; the question puts 0.29 of its mass on the old statement and 0.14 on the new; clearing recurrent state drops newer-wins 0.87 → 0.23 at (1K, 64) | retire; soft-bias example; never clear recurrent state | one filler per cell |
| 20 | Value-only redirect 1.00 everywhere, above replay by +0.9 to +4.2 nats; per-fact retire 1.00 | supersede by redirect; per-slot mask | threads shared fillers across cells: three draws, not 24 |
| 21 | Moving cold keys into layer 4 recovers about half the deficit; clearing recurrent state at gap 64 is harmless (Δ log-prob +0.04) | attention-only changes | copy-block layout |
| 22 | The key-address shift was a repetition artefact; scattered updates do not show it; redirect 1.00 in every layout | single-sentence test layouts | single layout used 6 facts |
| 23 | Retrieval runs through the value-token slot; write-time attention to the own old statement is 51–77× (layer 4) and 35–46× (layer 9) that of other facts' statements | value-slot redirect; stage 1 candidates | verbatim statements |
| 24 | Counterbalanced P(late wins) 0.74–0.84 at short gap, 0.27–0.54 at long gap; value-slot redirect 1.00, including paraphrased updates and misaligned offsets | supersede on value slots; paraphrase needs the interface | bootstrap over threads only; facts also vary |
| 25 | Attention alone: precision 0.25; surprisal excludes restatements; p\_early excludes other attributes; near misses cap precision near 0.4; an exact prefix match reaches P 1.0 / R 1.0 | stages 2 and 3 | 10 facts × 4 classes; prefix match used the stored definitions |
| 26 | Value-copy attention 0.08–0.13 for restatements against 0.02–0.05 otherwise | second restatement signal | — |
| 27 | New subject tokens separate update and restate from attribute and near miss perfectly; a near miss's new name tokens attend to the old subject as strongly as matching tokens | stage 3 must compare subjects explicitly | subject spans given: an upper bound |

## Test plan

Ten experiments turn the design's open items into measurements, in the order they unblock each other. I1 and I2 confirm the mechanics; I3–I6 build and calibrate detection; I7–I10 test the full loop.

| # | Experiment | Pass condition | Unblocks |
| --- | --- | --- | --- |
| I1 | Overlay at defaults, per-sentence commit, no changes: rerun exp 8, including single-token decode | top-1 agreement 1.000 with the full model | everything |
| I2 | Retire through an SDPA float mask and redirect through a value overlay, against exp 20's row deletion and overwrite | identical within fp32 tolerance on every arm and cell | the read path |
| I3 | "Update, then question" in one request: per-sentence commit against whole-request prefill against re-prefill | per-sentence commit matches re-prefill; cost reported | commit protocol |
| I4 | Detection signals on realistic threads (detailed below) | precision and recall per class with intervals | thresholds |
| I5 | Calibrate p: fit on training threads, test calibration on held-out threads | reliability curve within a set tolerance | stage 4 |
| I6 | Judge on the uncertain band: near miss, pronoun, paraphrase | precision on near misses at or above the target; latency per call | stage 3 |
| I7 | End to end: detect, supersede, then answer, over many turns | newer-wins and margin against unaided and oracle retire | phase 1 sign-off |
| I8 | Purge by replay against a fresh prefill of the thread without the span | top-1 1.000; cost against suffix length | purge |
| I9 | As-of reads for history questions after a supersede | old value returned for "before" questions, new value otherwise | recall |
| I10 | Phase 2 compaction: retire spans by the rule, then measure task results | within the set margin of phase 1 | phase 2 |

**I4 in detail.** Every cell uses single-sentence statements scattered through unrelated text, never copy blocks (exp 22).

- **Classes:** update, restatement, other attribute, near-miss subject, paraphrased update, pronoun update ("He moved to…"), and one sentence carrying two facts.
- **Grid:** gap before the update 64, 1K, 8K and 32K tokens; gap before the question 64, 8K and 32K.
- **Direction:** every fact run both ways (A then B, B then A), so the lexical prior cancels (exp 24).
- **Adversarial cases** adapted from ForgetEval: prefix collisions (shared name starts), compound facts, and the same name written differently.
- **Metrics:** precision and recall per class for each stage alone and combined; the share of judge calls.

**Statistics for every experiment.**

1. At least five disjoint filler texts per cell, a different corpus segment per (cell, thread).
2. Report per-thread values, not only means.
3. Intervals by a two-way bootstrap that resamples threads and facts independently: [Owen's pigeonhole bootstrap](https://arxiv.org/pdf/0712.1111) is built for this crossed structure and its multi-factor extension (Owen and Eckles, 2012) errs slightly towards wider intervals.
4. Scripts save the exact definitions of every signal, so the design document can quote them.

**Later, outside Olmicro.** LongMemEval's knowledge-update questions are a natural external test, but they need a model that answers questions; a 275M base model is not one.

## What remains assumed or untested

These are the places where the design could be wrong. Each is a choice made without evidence for this model, and each has a test above.

| Assumption | Why it might fail | Test |
| --- | --- | --- |
| A per-slot bias and value overlay through fused kernels reproduce exp 20 exactly | kernel precision, or a backend that ignores float masks | I2 |
| Sentence boundaries are good statement boundaries | one sentence may hold two facts; one fact may span two sentences | I4 (compound class) |
| The span-density ratio with a median baseline finds the old statement | exp 23 compared against other facts' statements, on verbatim text | I4 |
| The value position can be found in paraphrased updates | stage 2's rule needs a shared run of tokens | I4 (paraphrase class) |
| Subject spans can be found without labels | exp 27 was given the subject spans | I4, I6 |
| A calibrated probability p exists across classes and gaps | the signals' ranges may shift with distance or topic | I5 |
| The judge is correct inside its band | LLM judges make false deletions; ForgetEval measured a write-time router at 0% on prefix collisions | I6 |
| C\_FA > C\_miss, with the example values 5 and 1 | the real costs are a product decision | none: set by the user |
| Per-sentence commit costs little | many small prefill chunks may be slower than one large one | I3 |
| Questions about the past can be recognised | no detector designed yet | I9 |
| Results on Olmicro 275M carry to larger models | larger Olmicro models have more attention layers | repeat I1, I2, I4 on a larger model |
| Random data in C6b–C6c reflects real heads | real keys and values are not random | measure on stored real states |

## Sources

As of 2 December 2026. Read in full text: ForgetEval, Zep, GRACE, INLAY. The rest were read from their abstracts, documentation pages or search excerpts.

- [Yang, Control-Plane Placement Shapes Forgetting (ForgetEval)](https://arxiv.org/html/2606.15903)
- [Rasmussen et al., Zep: a temporal knowledge graph architecture for agent memory](https://arxiv.org/html/2501.13956)
- [Zep blog, Graphiti entity deduplication](https://blog.getzep.com/graphiti-hits-20k-stars-mcp-server-1-0/)
- [Hartvigsen et al., GRACE](https://arxiv.org/pdf/2211.11031v5)
- [On scope classification and current knowledge-editing benchmarks (INLAY)](https://arxiv.org/pdf/2608.26292)
- [Mitchell et al., SERAC: memory-based model editing at scale](https://arxiv.org/abs/2206.06520)
- [Li et al., KVEraser](https://arxiv.org/abs/2606.17034)
- [PACE: keeping the right tokens in the KV cache is not enough](https://arxiv.org/abs/2611.10240)
- [Behrouz et al., Titans](https://arxiv.org/abs/2501.00663)
- [Packer et al., MemGPT](https://arxiv.org/abs/2310.08560)
- [Li et al., MemOS](https://arxiv.org/abs/2507.03724)
- [Das et al., Larimar](https://arxiv.org/abs/2403.11901)
- [Memory-R1 (with the Mem0 operation prompt)](https://arxiv.org/pdf/2508.19828)
- [Wu et al., Memorizing Transformers](https://arxiv.org/abs/2203.08913)
- [Chattaraj and Raj, Transformers Remember First, Forget Last](https://arxiv.org/abs/2603.00270)
- [Clark et al., What does BERT look at?](https://arxiv.org/pdf/1906.04341)
- [Trinley et al., A mechanistic understanding of pronoun fidelity in LLMs](https://arxiv.org/abs/2606.16407)
- [Yang et al., Gated Delta Networks](https://arxiv.org/pdf/2412.06464)
- [PyTorch scaled\_dot\_product\_attention](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [Elkan, The foundations of cost-sensitive learning](https://ijcai.org/proceedings/2001/133)
- [MinHash and Jaccard similarity, after Mining of Massive Datasets (CMU lecture notes)](https://www.cs.cmu.edu/afs/cs/project/pscico-guyb/realworld/www/slidesS14/minhash.pdf)
- [Owen, The pigeonhole bootstrap](https://arxiv.org/pdf/0712.1111)
- [Owen and Eckles, Bootstrapping data arrays of arbitrary order](https://arxiv.org/pdf/1106.2125)
- [Wu et al., LongMemEval](https://arxiv.org/abs/2410.10813)

Script: interface\_check.py (16 checks, numpy, float64). Measurements: the user's experiments 2–27, FINDINGS and REPORT.
