# Sidecar management interface: design and maths

Dec 2, 2026 · @Brad Powar

## Summary

The management interface is a control layer between the model's layers and the per-thread sidecar. It decides which stored entries are current, and changes what the layers read without changing what they stored. The model keeps doing exactly what it does now: it appends keys and values for each new token and reads the sidecar with ordinary attention and recurrent reads.

The interface owns four things:

- **An overlay** on each attention store: a per-slot score bias and a per-slot value redirect, applied inside the read. Experiments 20, 23 and 24 showed that retiring or redirecting the old statement's slots fixes stale facts at 1.00 in every layout tested.
- **A fact ledger**: one entry per (who, what) pointing at the token spans that state each version, with the turn each version became and stopped being current.
- **An append-only event log** of every change, so each change can be undone and any earlier state can be read back.
- **A detection pipeline** that decides when a new statement replaces an old one.

It never edits the recurrent (Gated DeltaNet) states. The one exception is a requested hard delete, which needs a replay because recurrent state cannot be edited exactly.

Three decisions carry the design:

1. **Mutate the read, not the store.** Every change is a bias or a redirect over untouched keys and values, so it is exact, reversible and the same cost as a normal read.
2. **Facts are an index over the token store, not a replacement for it.** The exact equivalence measured in experiment 8 holds, history stays answerable, and compaction to a fact-only store is a later step behind a test.
3. **Entity matching is explicit and sits at mutation time.** Experiment 27 showed attention does not flag a change of subject. Published systems that do this well run a deterministic candidate stage and call a judge only when a change is about to be made.

The companion document, [research basis, verification and test plan](https://claude.ai/artifact/1tdJAkAcRaZEKubFajq37i), holds the sources for each decision, the script that checks every formula here, and the experiments still needed.

## Requirements from the experiments

The design must keep every result below true. Each comes from experiments run on Olmicro 275M (10 layers: Gated DeltaNet at 0–3 and 5–8, full attention at 4 and 9).

| # | Requirement | Evidence |
| --- | --- | --- |
| R1 | With no changes applied, the sidecar must give the same function as the unmodified model | Exp 8: latest-request-only with save and reload, top-1 agreement 1.000 |
| R2 | Reads stay exact by default; no fixed top-K | Exps 3, 4, 9: attention is flat, so a fixed K never reaches the exact path |
| R3 | Changes go to the attention stores (layers 4 and 9) only | Exps 19–21: retiring old slots in both attention layers recovers 84–101% of replay margin; clearing all recurrent state does not damage a single stated fact (Δ log-prob +0.04) |
| R4 | A per-fact change must work without touching other facts | Exp 20: retiring only the queried fact's old statement gives newer-wins 1.00 in every cell |
| R5 | The redirect keeps old keys and swaps values only; value-token slots alone suffice | Exp 20: value-only redirect 1.00, margin above replay by +0.9 to +4.2 nats; exp 24: value-slot-only redirect 1.00, also with paraphrased updates and misaligned offsets (5 of 10 facts) |
| R6 | Detection must work for single sentences scattered in unrelated text, not copy blocks | Exp 22: the key-address shift was a repetition artefact; scattered updates show no shift |
| R7 | Detection must reject restatements, other attributes and near-miss subjects | Exp 25: attention alone gives precision 0.25; surprisal excludes restatements; p\_early excludes other attributes |
| R8 | Subject identity must come from an explicit comparison, not attention | Exp 27: a near-miss's new name tokens attend to the old subject as strongly as matching tokens |
| R9 | Unaided, the first version wins at long range and paraphrased updates almost never win, so the interface is needed | Exp 24: counterbalanced P(late wins) 0.27–0.54 at long gap; paraphrased updates 0.00–0.07 |
| R10 | Keep fp32 for live state and fp64 for any rebuild | Earlier findings, experiments 7–17 |

None of these numbers comes from outside sources. They are the user's measurements, recorded in FINDINGS and REPORT on the experiment machine.

## Architecture

The interface sits beside the model's layers, not between every layer and its memory. The recurrent layers keep their own state path untouched. The attention layers append to the base store and read it through the overlay, which is the only thing the control plane writes in the model's read path.

&#91;embedded content: management interface · 3 bands, 12 parts\]

Three planes, in ForgetEval's terms: the data plane (base stores, written only by the layers), the recall plane (reads, as-of views, fact queries) and the control plane (supersede, retire, release, restore, purge). The control plane writes the overlay, the ledger and the event log together, and calls the judge only for uncertain cases.

## Data structures

Each thread's sidecar keeps five structures. Only the first two are read by the model; the interface owns the rest.

**1. Base stores (written by the layers, never overwritten).**

- Attention layers ℓ ∈ {4, 9}: keys and values for every token, Kℓ and Vℓ, shape heads × N × 128, fp32. Olmicro uses no positional encoding, so slot i is simply token i.
- Recurrent layers ℓ ∈ {0–3, 5–8}: the state Sℓ per head (d\_v 256 × d\_k 128), the conv1d state, and the decay clock G.
- Size: 16,384 bytes of keys and values per token, or 15.26 GiB per million tokens, matching the measured 15.3 GiB (script check C9).

**2. Overlay (written by the interface, read by the attention layers).** Per attention layer, a score bias per slot and a value-redirect map:

```latex
b^{\ell} \in (\mathbb{R} \cup \{-\infty\})^{N}, \quad b^{\ell}_i = 0 \text{ by default}
```

```latex
\sigma^{\ell} : \{1,\dots,N\} \to \{1,\dots,N\}, \quad \sigma^{\ell}(i) = i \text{ by default}
```

The bias is shared by all heads of a layer, because every operation acts on whole tokens. It costs 8 bytes per token across both attention layers, 0.049% of the keys and values (C9). The redirect map is sparse: only redirected slots are stored.

**3. Token log.** Token ids by position, with the turn number, the role (user, model, system) and the sentence span each token belongs to. Exact purge and every rebuild replay from this log, so it is the record of what was said.

**4. Fact ledger.** One entry per (entity, attribute). Each entry holds an ordered list of versions, and each version holds:

| Field | Meaning |
| --- | --- |
| statement\_span, value\_span | Token positions of the whole statement and of its value tokens |
| entity\_id, subject\_span | The resolved entity and where it is mentioned |
| source\_role | user, model or system; drives the trust rule |
| t\_valid, t\_invalid | Turn the version became true and turn it stopped (null if current) |
| t\_created, t\_expired | Ledger time the version was recorded and retired |
| status | current, superseded, released or purged |
| evidence | The detection signals and judge verdict behind each change |

The two time pairs follow [Zep's bi-temporal model](https://arxiv.org/html/2501.13956): one timeline for when things were true, one for when the system recorded them. Zep closes an old fact by setting its t\_invalid to the new fact's t\_valid, rather than deleting it.

**5. Event log (append-only).** Every overlay or ledger change is one event: id, time, operation, target slots, the previous overlay values at those slots, parameters, evidence, and who decided (rule, judge or user). Undoing an event writes the stored previous values back; check C5 shows that undoing in reverse order restores the overlay bit for bit.

## Model-facing interface: write and read

The layers see two calls and nothing else. With the overlay at its defaults, both are identical to the unmodified model, which keeps R1.

**Write (append).** For each new token t, attention layer ℓ appends its key and value; recurrent layer ℓ updates its own state with its own gates. The interface never changes what is written. The recurrent update is the gated delta rule as published for [Gated DeltaNet](https://arxiv.org/pdf/2412.06464), in Olmicro's gate form (a = b = β):

```latex
S_t = \alpha_t\, S_{t-1}\left(I - \beta_t k_t k_t^{\top}\right) + \beta_t\, v_t k_t^{\top}, \qquad o_t = S_t q_t
```

**Read.** For a query q at attention layer ℓ, head h, with scale τ = 128^−0.5:

```latex
s_i = \tau\, q^{\top} k_i + b^{\ell}_i, \qquad p_i = \frac{e^{s_i}}{\sum_j e^{s_j}}, \qquad o = \sum_i p_i\, v_{\sigma^{\ell}(i)}
```

Two properties follow, both checked in float64:

- A bias of −∞ on a set R gives exactly the softmax renormalised over the remaining slots, and exactly the same output as deleting those rows, which is what experiment 20 did (C1, difference 0.0).
- A redirect changes no weight p\_i; it only changes which value each weight multiplies. It equals overwriting those value rows, which is what experiment 20's redirect\_values arm did (C2, difference 0.0). Setting σ back to the identity restores the output bit for bit.

**Implementation.** Both parts fit existing fused attention kernels without a new kernel:

- PyTorch's scaled\_dot\_product\_attention accepts a float attn\_mask that is [added to the attention score](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html) before the softmax; the bias b is passed this way.
- The redirect is applied as a value overlay: the redirected rows of V are replaced in a working copy, and the original rows are kept in the event log. The read cost is unchanged.

**Captures for detection.** While the latest request is prefilled, the interface also records, for the new tokens only:

1. At layers 4 and 9, attention mass summed per earlier sentence span, not per slot. Keeping full per-slot weights would cost heads × new tokens × N values per layer.
2. The model's log-probability of each new token, which gives its surprisal.
3. At chosen positions, the probability the model gave to a candidate old value's first token.

Fused kernels do not return attention weights, so item 1 is computed with an eager read for the new tokens at the two attention layers. That costs about one extra read per new token per attention layer.

## Control operations

Seven operations change what the layers read. All but purge write only the overlay and the ledger, so they are exact, reversible and free at read time. The names supersede, release and purge follow [ForgetEval](https://arxiv.org/html/2606.15903)'s split between a recall plane and a control plane.

| Operation | Overlay write | When used | Reversible |
| --- | --- | --- | --- |
| supersede | redirect old value slots to new value slots; ledger closes the old version | a detected update | yes |
| retire | b = −∞ on a span | fallback when value slots cannot be aligned; release | yes |
| redirect | σ on value slots only | inside supersede | yes |
| soft down-weight | b = β < 0 on a span | graded release; experiments | yes |
| release | retire, ledger status released | the user asks to stop using something | yes |
| restore | write back the logged previous values | undo any event | yes |
| purge | delete rows, then replay the suffix | the user asks for a hard delete | no |

**Retire.** Setting b = −∞ on a span R removes its mass and renormalises the rest (C1):

```latex
p'_j = \frac{p_j}{1 - M_R} \quad (j \notin R), \qquad M_R = \sum_{i \in R} p_i
```

**Redirect.** For old value slots O and new value slots W, the map sends the j-th old value slot to a new one. When the spans differ in length, the last new slot takes the extra old slots; experiment 24 reached 1.00 with misaligned offsets, and this rule must be checked against that script.

```latex
\sigma(o_j) = w_{\min(j,\,|W|-1)}, \qquad j = 0, \dots, |O|-1
```

No weight changes, so the new value receives the mass of both spans (C2b). That is why the redirect beat replay in experiment 20: the question's attention still lands on the old keys, which now deliver the new value.

```latex
M'_{\text{new value}} = M_O + M_W
```

**Soft down-weight.** Adding β to every slot of R gives closed forms for the new mass and for the ratio between two spans (C3, error 1.2 × 10⁻¹⁵):

```latex
M'_R = \frac{M_R\, e^{\beta}}{M_R\, e^{\beta} + 1 - M_R}, \qquad \frac{M'_R}{M'_W} = e^{\beta}\,\frac{M_R}{M_W}
```

So the bias that sets a target ratio ρ between an old span and a new one is:

```latex
\beta^{*} = \ln \rho + \ln \frac{M_W}{M_R}
```

With experiment 19's masses (0.29 on the old statement, 0.14 on the new), β = −0.728 makes them equal and β = −3.031 makes old:new = 1:10. The masses differ per query, so a fixed β only guarantees the ratio for the query it was set on. That is why supersede uses the redirect, which needs no mass estimate.

**Restore.** Each event stores the overlay values it replaced. Undoing events in reverse order restores the overlay bit for bit (C5). A retire on a slot that is also redirected wins, because a weight of zero multiplies whatever value the slot points to (C5).

**Purge.** A hard delete removes the span's rows from both attention stores and its tokens from the log. That alone is not exact: the span already shaped every later token's keys, values and recurrent state. [KVEraser](https://arxiv.org/abs/2606.17034) states the same for KV caches: exact erasing must recompute every token after the span, so the cost scales with the suffix, not the span. Purge therefore replays from the last recurrent checkpoint before the span to the end of the thread (section on recurrent stores). KVEraser's learned replacement states cut that cost (latency +29.6% against 17.6× for recomputation), but they need training and are approximate, so they are not adopted here.

## Recurrent stores

The interface never edits a recurrent state directly. It may only replace it by an exact replay. Three results set this rule.

**1. A span's slot terms cannot simply be deleted.** Unrolling the update gives the slot-table form, where each token adds one term and decay is one scalar clock (C6, error 1.5 × 10⁻¹⁴):

```latex
S_T = \sum_{i \le T} e^{G_T - G_i}\, u_i k_i^{\top}, \qquad G_t = \sum_{j \le t} \ln \alpha_j, \qquad u_i = \beta_i v_i - \alpha_i \beta_i S_{i-1} k_i
```

Each u\_i depends on the state before it, so the terms are corrections that cancel one another. On random slow-decay heads, deleting a 12-token span's terms missed the true replay result by 126 times the span's real effect (C6b). Naive deletion is far worse than leaving the state alone.

**2. Leaving the state alone is what the experiments support.** Retiring old slots in the two attention layers alone fixed stale facts (R3). Clearing all recurrent state does not hurt a single stated fact. The recurrent state also supplies short-range recency that favours the newer value: clearing it at (1K, 64) dropped newer-wins from 0.87 to 0.23 in experiment 19.

**3. On fast-decay heads, a span fades by itself.** With −ln α between 0.0005 and 0.05, a span's effect on the final state after 388 tokens was 4.2 × 10⁻⁷ of the state's size (C6c). The direct term of slot i shrinks by the factor below. Slow heads (mean α at or above 0.998, measured in experiment 2) keep it far longer.

```latex
\lVert e^{G_T - G_i}\, u_i k_i^{\top} \rVert = e^{G_T - G_i}\, \lVert u_i \rVert, \qquad \lVert k_i \rVert = 1
```

**Checkpoints and replay cost.** At each request boundary the interface saves the recurrent states and conv states. One checkpoint is 8 MiB of recurrent state (8 layers × 8 heads × 128 × 256 × 4 bytes), the same as the keys and values of 512 tokens (C9b). An exact purge of a span starting at position a costs a forward pass over every token from the checkpoint before a to the end of the thread:

```latex
\text{replay tokens} = T - c(a), \qquad c(a) = \max\{\, c \in \text{checkpoints} : c \le a \,\}
```

The replay recomputes the attention stores too, because every later key and value at layer 9 was built from reads that included the span. This matches [KVEraser](https://arxiv.org/abs/2606.17034)'s point that exact erasure scales with the suffix length.

## Detection pipeline

Detection decides whether a new statement replaces an old one. It runs in five stages, cheapest first, and calls an outside judge only when a change is about to be made and the cheap signals cannot decide. This is the placement [ForgetEval](https://arxiv.org/html/2606.15903) found best: an LLM consulted only for supersede, purge and release, through a narrow JSON contract, reached 91.7–93.2% overall, while deterministic matching alone reached about 63–68%.

**Stage 0: segment.** Split each new turn into sentence spans at sentence-ending tokens and line breaks, and record them in the token log. One sentence that states two facts is handled at stage 2, because the redirect acts on value tokens, not whole sentences.

**Stage 1: find candidates (where).** For a new statement N and each earlier sentence span E, the mean attention mass per slot that N's tokens put on E, at layer ℓ:

```latex
D_{\ell}(N \to E) = \frac{1}{H\,|N|\,|E|} \sum_{h=1}^{H} \sum_{n \in N} \sum_{e \in E} A^{\ell,h}_{n,e}
```

E is a candidate when this density stands far above the typical span at both attention layers; the top c candidates go on.

```latex
r_{\ell}(E) = \frac{D_{\ell}(N \to E)}{\operatorname{median}_{E'} D_{\ell}(N \to E')} \ge \theta_r
```

In experiment 23's scattered layout, a statement's own old version scored 51–77× the density of other facts' old statements at layer 4 (minimum 12–22×) and 35–46× at layer 9 (minimum 7×). The median baseline is this design's choice; experiment 23 compared against other facts' statements, and the exact density formula must be taken from its script. Attention finds where, not whether: alone it gave precision 0.25 in experiment 25.

**Stage 2: what changed (whether).** For a candidate pair, take the value position v in N: in verbatim text, the first token after the longest shared run with E. Three signals are read there:

```latex
S_v = -\ln p(x_v \mid x_{<v}), \qquad p_{\text{early}} = p(e_{\text{val}} \mid x_{<v}), \qquad c_v = \frac{1}{|\mathrm{val}(E)|} \sum_{e \in \mathrm{val}(E)} A_{v,e}
```

Here e\_val is the first token of E's value. p\_early fits experiment 25's reported ranges, but its exact definition must be copied from that script. The signals separate the classes by their signature:

| Class | p\_early (model expected the old value) | S\_v (surprise at the actual token) | Measured |
| --- | --- | --- | --- |
| Update | high | high | S\_v 6.9–8.7 |
| Restatement | high | low | S\_v 0.10–0.19; c\_v 0.08–0.13 against 0.02–0.05 (exp 26) |
| Other attribute | low | high | p\_early 0.28–0.43 against 0.71–0.92 |
| Near-miss subject | high | high | no value-position signal separates it from an update (exps 25, 27) |

For a restatement the actual token is the old value, so S\_v = −ln p\_early exactly. Thresholds come from calibration data (test plan), not from these ranges. How to find v in a paraphrased update is not yet tested.

**Stage 3: same entity (who).** Experiment 27 showed attention does not flag a change of subject, so this stage compares subjects explicitly:

1. **Literal.** Count subject tokens in N that are absent from E's subject. Zero new tokens separated all 10 test facts in experiment 27, but with the subject spans given, so it is an upper bound.
2. **Variant spellings.** Normalise case, spacing and separators, then compare names by MinHash over character n-grams. Two names collide on one hash with probability equal to their Jaccard similarity, and banding the signature into b bands of r rows makes them a candidate pair with the probability below (C8, C8b). [Graphiti](https://blog.getzep.com/graphiti-hits-20k-stars-mcp-server-1-0/) uses MinHash and LSH to generate entity candidates before any LLM call. High name similarity is exactly what a near miss has, so this step only proposes pairs; it never decides.

```latex
P[\text{candidate}] = 1 - \left(1 - s^{r}\right)^{b}, \qquad s = J(A, B) = \frac{|A \cap B|}{|A \cup B|}
```

3. **Pronouns, paraphrase and unresolved pairs** go to the judge. The judge gets the two sentences and the ledger entry and returns same entity, same attribute and update, each as yes, no or unsure, with the evidence spans. Zep's [entity resolution](https://arxiv.org/html/2501.13956) works the same way: candidates by embedding and full-text search, then an LLM decides against the episode context.

**Stage 4: decide.** Let p be the calibrated probability that the pair is an update, given all signals. Supersede when the expected cost of acting is lower than the expected cost of doing nothing. With C\_FA the cost of a false supersede and C\_miss the cost of a missed update, this is the standard cost-sensitive threshold ([Elkan, 2001](https://ijcai.org/proceedings/2001/133)), checked by brute force in C7:

```latex
\text{supersede} \iff p \ge p^{*} = \frac{C_{FA}}{C_{FA} + C_{\text{miss}}}
```

Calling a judge that costs c\_J and is assumed correct is worth it when its expected saving beats its cost. That gives a band of uncertain cases, derived here and checked in C7b:

```latex
\text{call judge} \iff \min\left(p\, C_{\text{miss}},\ (1-p)\, C_{FA}\right) > c_J \iff \frac{c_J}{C_{\text{miss}}} < p < 1 - \frac{c_J}{C_{FA}}
```

A false supersede hides a correct fact about someone else, so it costs more than a miss. With C\_FA = 5, C\_miss = 1 and c\_J = 0.1, the interface supersedes at p ≥ 0.833 and calls the judge for p between 0.10 and 0.98. A judge that can be wrong narrows that band; that case is not yet derived.

**Trust rule.** A statement the model generated may never supersede one the user or the system made. It may be superseded by them.

## Per-request flow and commit protocol

Each request runs in this order, with one writer per thread. Changes are committed per sentence, so later tokens in the same request already read the corrected overlay.

1. **Load.** Fetch the thread's base stores, overlay, token log, ledger, event log and last recurrent checkpoint by thread id.
2. **Prefill one sentence.** The layers append keys and values and update their recurrent states. The interface records the captures for that sentence (attention mass per earlier span at layers 4 and 9, surprisal, and old-value probabilities).
3. **Detect.** Run stages 1–4 on the sentence. A judge call, when needed, happens here; prefill waits for it.
4. **Commit changes.** Write the overlay, ledger and event log together as one event group, or none of them.
5. **Repeat** steps 2–4 for each remaining sentence of the request.
6. **Generate.** Decode the answer with the overlay as committed. Generated sentences go through steps 2–4 under the trust rule.
7. **Persist.** Save a recurrent checkpoint at the request boundary and flush all structures.

**Why per sentence.** If a request says "Bob moved to Hamburg. Where does Bob live?" and is prefilled whole, the question's tokens are computed before the supersede is committed. Their recurrent states and layer-9 keys then carry the old value's influence. Committing after each sentence avoids this without re-prefilling. The alternative is to prefill the request whole and re-prefill from the first changed sentence's end, which costs at most the rest of the request. Neither option has been measured yet.

**Atomicity.** A failed or interrupted step 4 must leave no half-written overlay. The event group holds every write, so recovery either completes it or undoes it from the log (C5).

**Latency.** Stages 0–2 reuse values the forward pass already computes, plus one eager read per new token at layers 4 and 9. The judge is the slow path: ForgetEval measured about 2.3 s per change for its LLM hook, against 64–191 ms for deterministic matching. It should therefore run only inside the stage-4 band.

## Recall: search, as-of reads and fact queries

The default read is exact over every live slot. The interface adds two views and one query API, and adds no eviction.

**Exact read by default.** Measured attention in this model is flat, so a fixed top-K never reached the exact path (R2). If a top-K read is ever used, its error is fixed by the dropped mass p\_D. Writing o\_D for the mean of the dropped values, the identity and bound below hold exactly (C4, residual 4 × 10⁻¹⁵ over 300 trials, bound never exceeded):

```latex
o - \hat{o} = p_D\,(o_D - \hat{o}), \qquad \lVert o - \hat{o} \rVert \le 2\, p_D \max_i \lVert v_i \rVert
```

Search over stored keys has precedent: [Memorizing Transformers](https://arxiv.org/abs/2203.08913) used approximate kNN over a non-differentiable memory of past (key, value) pairs and reported gains up to 262K tokens. It is an option for very long threads, gated by the bound above.

**No eviction.** Published evidence says keeping tokens resident is not the same as keeping them usable. In [PACE](https://arxiv.org/abs/2611.10240)'s 100K-token agent sessions, H2O passed 42% of hidden unit tests and SnapKV 3% under the same budget. A policy that kept 99.6% of needed tokens resident still fell from 93% to 64% accuracy as the gap between a definition and its use grew from 2K to 90K tokens.

**As-of reads.** A question about the past ("where did Bob live before?") needs the overlay as it would have been at turn t. A fact version is visible at t when:

```latex
\operatorname{visible}(v, t) \iff t_{\text{valid}}(v) \le t < t_{\text{invalid}}(v)
```

The as-of overlay is computed from the ledger, not stored. It retires the slots of versions not yet stated at t. For versions visible at t but superseded later, it restores σ to the identity on their value slots and retires the later versions. Only fact spans change; the rest of the thread stays as it is. A full rewind instead loads the checkpoint at t. Telling when a question is about the past is an open item; [LongMemEval](https://arxiv.org/abs/2410.10813) treats temporal reasoning as one of its five core memory abilities.

**Fact queries (for the interface, tools and debugging).**

| Call | Returns |
| --- | --- |
| facts(entity) | current versions of every attribute, with their source spans |
| history(entity, attribute) | all versions with t\_valid, t\_invalid and status |
| sources(version) | token spans and the text they decode to |
| events(span) | every event that touched the span, newest first |

The model's layers never call these; they only append and read.

## Towards storing facts

The sidecar moves from whole-conversation storage to fact storage in three phases. Each phase must pass the test plan against the exact store before the next starts, because only phase 1 keeps the model's function exact.

| Phase | What the sidecar holds | What the model reads | Exact? | Gate |
| --- | --- | --- | --- | --- |
| 1. Index first (this design) | every token, plus the ledger and overlay | every live slot, with stale versions retired or redirected | yes, apart from deliberate changes | detection precision and recall per class |
| 2. Compaction | spans that any fact version points to, plus recent turns; other spans retired, then dropped | fewer slots | no: each read loses at most 2 p\_D max‖v‖ | task results within a set margin of phase 1, measured on long threads |
| 3. Fact rebase | current facts restated as short canonical sentences in a fresh sidecar; the old sidecar archived | the restated facts and recent turns | no: the model reads new text | as phase 2, plus history questions answered from the archive |

**Why index first.** [Zep](https://arxiv.org/html/2501.13956) keeps its raw episodes as a non-lossy store and derives every fact from them, with links back to the source. The token store plays that role here. Dropping it early would also drop what the eviction results above show is hard to predict: which old span a later question will need.

**Compaction rule (phase 2).** A span becomes a candidate only when no current or superseded fact version points to it, it is older than a set number of turns, and its maximum attention mass across the last several requests stayed below a set level. Candidates are retired first, which is reversible, and dropped only after the task results hold. Dropping attention rows needs no recurrent replay, because compaction frees memory; it does not promise erasure. A privacy request is a purge, not a compaction.

**What the layers gain.** In phase 1 the layers already manage memory in the sense the original design asked for. They add by appending, search through attention, and the interface updates and deletes for them through the overlay. Phases 2 and 3 shrink what is stored; they do not change that division of work.

## Failure modes and safeguards

The most damaging failure is a false supersede, because it silently hides a correct fact. The design is set up so that every failure except a purge can be undone from the event log.

| Failure | Effect | Safeguard |
| --- | --- | --- |
| Near-miss subject superseded (Bill for Bob) | a correct fact is hidden | stage 3 entity check; C\_FA > C\_miss; judge band; reversible event |
| Update missed | the old answer can come back, as today | judge band for uncertain cases; recall tracked per class |
| Paraphrased or pronoun update | stage 2 value position and stage 3 literal check fail | route to the judge; separate test classes |
| One sentence carries two facts | a whole-sentence retire would hide the second fact | the redirect acts on value tokens only; ForgetEval found systems without a partial-edit primitive fail compound facts by construction |
| Model output tries to change a user fact | wrong fact, or prompt injection | trust rule |
| History question after a supersede | the redirect returns the new value | as-of read from the ledger |
| Purge done without replay | erased content still shapes later states | purge always replays the suffix (C6b) |
| Crash during a commit | half-written overlay | event groups are atomic; recovery completes or undoes from the log |
| Overlay and log drift apart | reads differ from the record | rebuild the overlay by replaying the event log; compare checksums at load |
| Numerical drift in long threads | small read errors grow | live state fp32, rebuilds fp64 (R10) |
| Judge latency | slow turns | judge only inside the stage-4 band; about 2.3 s per call in ForgetEval |

## Open items

These parts of the design are proposals, not results. Each has a matching experiment in the companion document's test plan.

1. **Exact definitions from the scripts.** The span-density formula (exp 23), p\_early (exp 25) and the misaligned-value redirect rule (exp 24) must be copied from the scripts, not from this document.
2. **Value position in paraphrased updates.** Stage 2 finds v only for verbatim text.
3. **Subject spans in unlabelled text.** Stage 3's literal check assumed known subject spans (exp 27).
4. **The judge.** Which model, which prompt contract, and its precision on near misses, pronouns and paraphrases.
5. **Calibration.** p in stage 4 needs labelled threads; the thresholds in this document are illustrations.
6. **Imperfect judge.** The judge band assumes a correct judge; the band for a judge with known error rates is not yet derived.
7. **Per-sentence commit.** Cost, and whether it matches whole-request prefill when no change is made.
8. **As-of trigger.** Detecting that a question is about the past.
9. **Compaction thresholds** for phase 2, and the margin that counts as "within" phase 1.
10. **Scale.** Everything was measured on Olmicro 275M with two attention layers; larger Olmicro models have more.

## Sources

Consulted for this design, as of 2 December 2026. ForgetEval, the Zep paper, GRACE and the INLAY paper were read in full text; the others from their abstracts, documentation pages or search excerpts:

- [Yang, Control-Plane Placement Shapes Forgetting (ForgetEval)](https://arxiv.org/html/2606.15903)
- [Rasmussen et al., Zep: a temporal knowledge graph architecture for agent memory](https://arxiv.org/html/2501.13956)
- [Zep blog, Graphiti entity deduplication with MinHash and LSH](https://blog.getzep.com/graphiti-hits-20k-stars-mcp-server-1-0/)
- [Li et al., KVEraser](https://arxiv.org/abs/2606.17034)
- [PACE: keeping the right tokens in the KV cache is not enough](https://arxiv.org/abs/2611.10240)
- [Hartvigsen et al., GRACE: lifelong model editing with discrete key-value adaptors](https://arxiv.org/pdf/2211.11031v5)
- [On scope classification and current knowledge-editing benchmarks (INLAY)](https://arxiv.org/pdf/2608.26292)
- [Yang et al., Gated Delta Networks](https://arxiv.org/pdf/2412.06464)
- [PyTorch scaled\_dot\_product\_attention](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [Elkan, The foundations of cost-sensitive learning](https://ijcai.org/proceedings/2001/133)
- [Wu et al., Memorizing Transformers](https://arxiv.org/abs/2203.08913)
- [Wu et al., LongMemEval](https://arxiv.org/abs/2410.10813)

Maths checks: interface\_check.py, 16 of 16 passing; results in the companion document. Measurements: the user's experiments 2–27 on Olmicro 275M.
