# Stale and current facts in the attention store: fixes and experiments

Dec 2, 2026 · @Brad Powar

## Summary

When a thread states a fact and later states a different value for it, the attention store holds both, and nothing in a stored key says which is newer. The proposed fix is a redirect table in the sidecar: the read keeps the model's own attention weights, but a superseded slot hands its weight to the slot that replaced it.

**Measured so far**

- Attention keys carry content and no position code. The same passage placed 8K tokens apart gave keys with a cosine of 0.99, and position decoded across documents at an R² of only 0.13.
- A synthetic check in the design note found that no recency prior reliably picked the newer of two values under one key. Overwriting the old slot did.

**Inferred, not measured**

- That the whole model fails to prefer the newer value. The recurrent layers are order-sensitive and may steer the query to the right slot, at least over short gaps. No run has tested a changed fact.

**The plan**

1. Measure whether the model resolves updates, across the distance between the two statements and the distance to the question.
2. Find which slots and heads carry the old and new values, and test an oracle that redirects the old slots by hand.
3. Compare three automatic ways to build the redirect table against that oracle, and against a plain recency prior.
4. Adopt the cheapest one that reaches 90% of the oracle without changing ordinary text.

The first experiment decides whether any of the rest is needed. A literature search then added five changes to the fix and several to the experiments; they are listed under related work.

## The problem, stated precisely

An attention read is a weighted average of stored values, and two statements of one fact leave two sets of slots that the same question matches about equally. Call the old statement's slots O and the new statement's slots N. For a question with query q, the read returns:

```latex
o = \sum_{i \in O} p_i v_i + \sum_{i \in N} p_i v_i + \sum_{i \notin O \cup N} p_i v_i, \qquad p_i = \operatorname{softmax}_i\left(q^\top k_i / \sqrt{d}\right)
```

If the keys in O and N are nearly equal, so are their weights, and the answer is a blend of the old and new values.

### What the runs showed

| Evidence | Figure | What it means here |
| --- | --- | --- |
| Same passage at offsets 8K, 16K and 24K | Key cosine 0.97 to 0.99, against 0.14 to 0.22 for different passages | A restated fact produces nearly the same keys as its first statement |
| Position probe across held-out documents | R² of 0.13 | Keys do not encode where a slot sits in the thread |
| Rank correlation of that probe on a second text | 0.58 and 0.74 in the two attention layers | A weak ordering signal survives, so the model may not be fully blind |
| Synthetic two-values-one-key check | Cosine 0.70 to the newer value with no prior; 1.00 with overwrite | A blend is the default; only removing the old value fixed it |

### Why the recurrent stores are not the problem

- The delta rule erases what sits under a key before it writes, so an update is native to those layers.
- Most recurrent heads forget quickly: 28 of 64 have a mean α below 0.92, and measured half-lives run from half a token to 77,000 tokens.
- The recurrent path can therefore carry an update only while the newer statement is recent. Beyond that, the attention store is the only record, and it holds both values.

### How a read can go

| Outcome | What comes back | Remedy |
| --- | --- | --- |
| Newer wins | The current value | None needed |
| Blend | A mixture of both | Redirect the old slots |
| Older wins | The stale value | Redirect the old slots |
| Neither | Something else | A recall problem, outside this note |

### Scope

This note covers the attention stores of the exact, training-free design, and facts whose value changes during a thread: a price, a status, a name, a decision.

## Candidate fixes

The proposed fix is one small structure in the sidecar, a redirect table, plus a rule for filling it. Three rules are candidates, and an oracle and a recency prior bracket them from above and below.

### The redirect table

Each attention head's store gets a map σ from slot to slot, which is the identity by default. The read computes the model's own weights, then takes each value through σ:

```latex
\hat{o} = \sum_i p_i\, v_{\sigma(i)}
```

1. **Exact by default.** With σ as the identity, the read is the original read.
2. **Weights untouched.** Only the value a weight delivers changes, so no other slot's share moves.
3. **Harmless on repeats.** If a fact is restated unchanged, the two values are equal and the output does not change.
4. **Bounded change.** The output moves by at most the redirected mass times the distance between values:

```latex
\lVert \hat{o} - o \rVert \le \sum_{i:\, \sigma(i) \ne i} p_i\, \lVert v_{\sigma(i)} - v_i \rVert
```

5. **Reversible.** Clearing an entry restores the original read exactly. Nothing is deleted.
6. **Cheap.** One integer per slot. A chain of updates, A to B to C, is followed to its end.

The simpler alternative is to retire the old slots: drop them from the read and renormalise. That raises every other slot's weight by a factor of 1 / (1 − P\_O), where P\_O is the retired mass. It is included as an arm in the experiments.

### Three rules for filling it

| Rule | When it fires | Settings | Main risk |
| --- | --- | --- | --- |
| A. Key cluster | At read time, the highest-weighted slots whose keys have cosine of θ or more are grouped, and each redirects to the newest in its group | θ per head | Flat heads average many similar slots on purpose; a loose θ replaces an average with its latest member |
| B. Prefix run | At write time, the new tokens' keys match an earlier run of m consecutive slots, then diverge; the older slots after the divergence redirect to the aligned newer ones | m and θ | Misses paraphrased updates; fires on repeated wording that is not an update |
| C. Soft cluster | As A, but weight inside a group shifts toward newer slots gradually | θ and λ | As A, milder |

Rule B rests on the measured result that repeated wording gives keys with cosine 0.97 to 0.99. With a as the start of the older run and b the start of the newer:

```latex
\cos\left(k_{a+j},\, k_{b+j}\right) \ge \theta \;\; \text{for } j = 1, \dots, m \quad \Longrightarrow \quad \sigma(a + m + r) = b + m + r \;\; \text{for } r = 1, \dots, R
```

Rule C keeps each group's total mass P\_c and reweights inside it, with τ\_c the newest index in the group. At λ = 0 it is the original read; as λ grows it becomes rule A:

```latex
\hat{o} = \sum_c P_c \sum_{i \in c} \frac{p_i\, e^{-\lambda (\tau_c - \tau_i)}}{\sum_{j \in c} p_j\, e^{-\lambda (\tau_c - \tau_j)}}\; v_i
```

### The brackets

- **Oracle.** σ is filled from the known positions of the planted statements. This is the best any rule can do.
- **Recency prior.** Every logit gets a bias that grows with age, and no table is used. The synthetic check suggests it cannot separate two versions that are both old:

```latex
s_i' = s_i - \gamma \log\left(1 + \frac{t - \tau_i}{\tau_0}\right)
```

- **Wording only.** No sidecar change; the update is phrased as an explicit correction, or each statement carries a date.

### What is not proposed

- Deleting slots or editing keys. The store stays append-only and every change can be undone.
- Any change to the recurrent stores.
- Training. The trained route, overwrite on write in a slot store, is in the design note and would replace this table.

## New experiments

Eight runs, in order. The first two decide whether the redirect table is needed and whether it can work; the rest choose and stress a rule.

| Run | Question it answers | Engine change | Stops the line if |
| --- | --- | --- | --- |
| U1 | Does the model already prefer the newer value, and where does that break? | None | The newer value wins everywhere |
| U2 | Which slots carry each value, and does redirecting them by hand fix it? | Redirect table, filled by hand | The oracle fixes under half the failures |
| U3 | Does wording alone fix it? | None | A wording reaches 95% |
| U4 | Which automatic rule comes closest to the oracle, at what cost to ordinary text? | Rules A, B, C and the prior | No rule reaches 90% of the oracle |
| U5 | Does the chosen rule wrongly replace statements that should both stand? | Chosen rule | It costs more than 2 points |
| U6 | Does it hold for chains of updates and for 100 facts in one thread? | Chosen rule | Accuracy falls with chain length |
| U7 | Does it catch an update stated in different words? | Chosen rule | Not a stop; records the limit |
| U8 | Is a table written at write time the same as one built at read time, and can it be undone? | Chosen rule, stored | Undo does not restore the reference |

### Shared setup

- **Model and reads.** Olmicro 275M in 32-bit, through the sidecar with exact attention reads, so the only variable is the table.
- **Facts.** At least 30 invented facts, each with two invented values and its own sentence template. Answers are rare multi-token names, scored by the log-probability of the whole answer.
- **Question.** The model is a base model, so the question is the statement's own opening words, stopped before the value.
- **Score.** The margin is log P(new value) minus log P(old value). Report its mean, and the share of facts where each value ranks first.
- **Tokenising.** No special tokens inside statements or questions.

### U1: does the model resolve updates?

Build each thread as filler, old statement, a gap, new statement, a second gap, question. Cross the two gaps.

The gap between the two statements takes four values: 64, 1K, 8K and 32K tokens. The gap from the new statement to the question takes the same four. That gives 16 cells.

- **Controls in every cell.** Old statement only, new statement only, neither, and the two values swapped, so that a preference for one particular name cancels out.
- **Cost.** Put ten facts in each thread and ask each question from a copy of the cached state. The 16 cells then need about 80 prefills, not thousands.
- **Expected shape.** The newer value wins when the question follows closely, through the recurrent path, and the margin falls toward zero as the second gap grows.
- **Decision.** If the newer value ranks first for 95% of facts in every cell, stop: there is nothing to fix. Otherwise the failing cells are the target for every later run.

### U2: anatomy of a conflict, and the oracle

Run on the failing cells of U1, at the question's last token.

- **Per head, record** the attention mass on the old statement's slots and on the new statement's, token by token.
- **Per aligned pair of slots, record** the key cosine, the value cosine and the logit gap. This shows whether rule A or rule B can see the conflict at all.
- **Oracle redirect.** Fill σ by hand from the known positions, old to new, in both attention layers. Record the margin and the rank.
- **Oracle retire.** Drop the old slots instead, and compare.
- **Reverse oracle.** Redirect new to old. The answer should flip to the old value; if it does not, the table is not controlling the answer.
- **Decision.** If the oracle fixes under half the failures, the stale value is reaching the output by another route, most likely the recurrent states. The table is then the wrong tool, and the plan stops for a rethink.

### U3: wording only

Run on the failing cells with no engine change, comparing three ways to state the update.

| Arm | Old statement | New statement |
| --- | --- | --- |
| Bare | The fact with value A | The same sentence with value B |
| Correction | The fact with value A | A sentence saying A no longer holds and B now does |
| Dated | The fact with value A and a date | The fact with value B and a later date |

- **Decision.** If one wording reaches 95%, it is free and should be the first line of defence. The table then covers updates that arrive unmarked.

### U4: the rules against the oracle

| Arm | Settings swept |
| --- | --- |
| No change | None |
| Recency prior | γ of 0.5, 1, 2 and 4 |
| Rule A, key cluster | θ of 0.90, 0.95 and 0.98 |
| Rule B, prefix run | m of 3, 5 and 8; θ of 0.95 and 0.97 |
| Rule C, soft cluster | θ as rule A; three values of λ |
| Oracle redirect and oracle retire | None |

Five measurements for every arm:

1. **Gain recovered.** Its improvement in margin on the failing cells, as a share of the oracle's.
2. **Perplexity on ordinary text.** 8K and 32K tokens with no planted facts.
3. **Needle recall.** The existing depth and distance grid, which should not move.
4. **Repeat control.** A fact stated twice with the same value. The output should not change.
5. **Firing rate on ordinary text.** The share of slots a rule redirects when nothing was updated.

- **Decision.** Adopt the cheapest rule that recovers 90% of the oracle's gain with a perplexity change under 0.1% and no loss of needle recall.

### U5: statements that should both stand

A rule that fires too readily will erase information. Each case below has a question whose right answer is the older statement.

| Case | Example shape |
| --- | --- |
| Same template, different subjects | The capital of A is X. The capital of B is Y. |
| Scoped history | In 1990 the capital was X. Today it is Y. Question about 1990. |
| Reverted update | The value goes A, then B, then A again |
| Reported claim | Some say the value is X. The value is Y. Question about what some say. |
| Two speakers | One speaker states X, another states Y. Question about the first speaker. |

- **Decision.** The chosen rule may cost at most 2 points of accuracy on these questions against no rule.

### U6: chains and scale

- **Chains.** One fact takes three, four and five successive values. The latest should win, and the table should follow the chain to its end.
- **Scale.** 100 facts, each updated once, interleaved through one 64K thread. Record accuracy, the table's size, and the added time per read.

### U7: paraphrased updates

State the new value in different words from the old statement. Record the key cosine between the two statements' slots, whether each rule fires, and the margin. Rule B is expected to miss these; the run measures how much is lost.

### U8: write time, undo and persistence

- **Write time.** Fill the table as tokens are written, and confirm the outputs match the read-time version.
- **Undo.** Clear the table and confirm the logits return to the exact reference.
- **Persistence.** Save the table with the stores, reload, and confirm it survives a request boundary.

## What counts as solved

The problem is solved when all five conditions hold with the chosen rule switched on.

1. The newer value ranks first for at least 95% of facts in every cell of the U1 grid.
2. Perplexity on ordinary text moves by less than 0.1%, and needle recall does not fall.
3. Questions whose right answer is the older statement lose at most 2 points.
4. Clearing the table restores the exact reference output.
5. The loss on paraphrased updates is measured and written down.

Two other endings are possible. If U1 passes with no change, the model already handles updates and nothing is added. If the oracle in U2 fails, the stale value is not coming from the attention store, and the next step is to trace it through the recurrent states.

## Where I read the latest findings differently

The updated findings are sound on what was run. On eight points I draw a different or narrower conclusion, and each has a run that would settle it. I have seen the write-up for experiments 6 to 17, not their raw files.

| Topic | The findings say | My reading | Run that settles it |
| --- | --- | --- | --- |
| Approximate attention reads | Adaptive K, driven by the per-read bound, is the only route to exact-path agreement at scale | Exact reads may be all this model needs. For 1M tokens they take about 15 GiB in 32-bit and about 2 billion multiply-adds per generated token | One thread of 250K to 1M tokens with exact reads: memory, time per token, recall |
| Top-K error at 8K and 32K | A static K cannot reach the exact path | The comparison has a 16-bit noise floor. The exact path itself scored 0.992 top-1 and a mean KL of 2.8 × 10^-4. At 8K, K = 1,024 is at 1.8 times that floor, and a mean KL of 2.8 × 10^-3 is about 0.3% in perplexity | Repeat in 32-bit, scored on perplexity and recall |
| Collectable heads | 57 of 64 heads are fully collectable at 64K, and none is uncollectable | Under steady decay that needs an effective α of 0.90 or less, and 25 heads average 0.99 or more. Ten flushes at α = 0.5 clear a log, so the count may depend on where the thread ended. Wikitext is separate articles, and one long conversation may flush far less | Collectable share at many points in the thread, and on one long single-topic text |
| Recall past 64K | Retrieval continues smoothly; the two misses are lexical competition for a common-word answer | Needle distance was tested only to 16K. One of three facts fell to ranks 7, 12 and 13 at distances of 8K to 16K. The cause given rests on that one fact | Needles 16K to 70K before the question, with at least 20 facts |
| Weights change | Naive replay is insufficient | The run applied new weights to the old model's hidden states. Replaying the raw tokens through the new weights is an ordinary forward pass and was not run | Run the thread natively under the second checkpoint and compare a continuation |
| Latest-request-only use | Closed | Closed for 512-token requests. Decoding sends single tokens, where the width-4 convolution state must shift and not be replaced | Single-token requests, then a fork from a saved state |
| Channel-wise decay | Closed | Closed for decay. Gated DeltaNet-2 also makes the erase and write gates channel-wise, and that form was not checked | Re-derive and check with those gates |
| Tail summary on layer 4 | It helps | The layer-4 column is marked as including the hot tier. If the baseline column does not, part of the gain is the hot tier's | Tail summary with and without the hot tier, against one baseline |

One labelling point remains from the earlier run. The state norms in experiment 6 are still reported at token 1 and token 65,537. Those keys come from the snapshot bug, and the true positions are 2,048 and 67,584.

## Related work and the clues it gives

The problem is known in ordinary language models, it gets worse with the number of updates and not with length, and the published fixes point to four changes in this proposal. The closest paper to the redirect table also carries a warning: editing the stale slots alone may not be enough.

| Work | What it found | Clue for this problem |
| --- | --- | --- |
| [Unable to Forget](https://arxiv.org/html/2506.08184v3), Wang and Sun, 2025 | With 46 keys updated 3 to 400 times each, accuracy on the latest value fell log-linearly toward zero. Context length had no significant effect. Instructions to forget earlier values barely helped | The variable to sweep is the number of earlier values, not only the gap. Wording alone is unlikely to fix it |
| [Transformers Remember First, Forget Last](https://arxiv.org/html/2603.00270v1), Chattaraj and Raj, Feb 2026 | Across 39 models, accuracy on the current value collapsed from 85% to 2%, and 14% of those errors returned the first value. Asking for the initial value also degraded, to 27% after 300 updates | Old values intrude actively. Both questions matter: what is it now, and what was it first |
| [SleepGate](https://arxiv.org/html/2603.14517v1), Xie, Mar 2026 | A tagger marks a cache entry as superseded when a later entry has a matching signature, built from its key and its neighbours' keys; a learned gate then adds a negative bias to stale entries. 97% at ten updates against under 18% for every baseline, on a 793K-parameter model | The same shape as the redirect table, with a trained detector. Its decay-only version stayed under 18%, so a recency prior alone should fail here too |
| [KVEraser](https://arxiv.org/pdf/2606.17034), Li et al., Oct 2026 | Deleting a span's cache entries left the model answering as if it were still there: 0.00 on the erasing test at 1K to 8K tokens, because later tokens' states were computed with the span visible | Redirecting the old statement's slots may not remove its trace from the slots written after it |
| [Budgeted KV-Cache Repair](https://arxiv.org/pdf/2610.17338), Yu et al., 2026 | Recomputing 2% of the following text, chosen as whole units related to the question, reached 89.6% to 100% exact match; 5% matched a full recompute within 0.1 points on multi-hop questions | A small, targeted replay can clean the trace. The sidecar keeps the raw tokens, so replay is available |
| [MemStrata](https://arxiv.org/pdf/2606.26511), Yadav, Jun 2026 | Similarity cannot tell a contradiction from a restatement: mean cosine 0.812 against 0.800. A structural key, the same subject and relation with a different object, gave 0.95 to 1.00 on evolving facts against 0.20 to 0.47 for plain retrieval | Detect by the part that stays the same, not by overall similarity. This favours the prefix-run rule over the key-cluster rule |
| [LEDGER](https://arxiv.org/pdf/2611.20927), Islam et al., 2026 | A superseded value is closed, not deleted, and still answers questions about earlier dates. An update is accepted only from a source at least as trusted as the current value | The table needs time-stamped links and a rule about who may supersede whom |
| [RoMem](https://aclanthology.org/2026.emnlp-main.437.pdf), Li et al., EMNLP 2026 | Sorting by recency buries long-standing facts beneath newer, irrelevant ones. Memory stays append-only and the query time decides which fact ranks first | Another reason against a global recency prior, and for reading the table as of a chosen time |
| [PASTA](https://arxiv.org/html/2311.02262v2), Zhang et al., ICLR 2024 | With no training, scaling attention to unwanted tokens by 0.01 in a profiled subset of heads raised adoption of an in-context fact from 58.5 to 98.8 on one benchmark. Steering every head hurt | Apply the fix in selected heads only, and try down-weighting as well as redirecting |
| [Retrieval-conditioned rebinding](https://arxiv.org/html/2606.08644), Oh and Demberg, EMNLP 2026 | Models keep the original bindings and apply an update only when answering. 38 of 672 heads carried the behaviour, with the binding signal in their query and key spaces | A read-time fix matches how models already do it. Look for the few heads that matter |
| [Entities across state changes](https://arxiv.org/html/2605.30233), Tang et al., ICML 2026 | State is assembled at the last token once the question is known. Removal is marked by a fragile global tag that fails when a removed item is reintroduced | Test the value going A, then B, then A again |
| [Kernelized Linear Attention](https://arxiv.org/pdf/2607.17419), Ghriss and Chakraborty, 2026 | When a key is written twice, an additive memory returns both values superposed; a delta rule returns the new one, at 0.999 accuracy. A learned preference for the newest value is wrong whenever the older one still holds | Olmicro's recurrent layers already contain the right mechanism for overwriting |
| [Conflicting Needles in a Haystack](https://aclanthology.org/2025.emnlp-main.1742.pdf), Kurfalı and Östling, EMNLP 2025 | Repetition was the strongest factor in which of several conflicting statements a model chose, with odds ratios of 21 to 63 for a statement repeated five times in small models | Control how many times each value is stated |

### Five changes to the fix

1. **Detect by structure, and try the recurrent layers as the detector.** A new rule D: every recurrent write already reads what is stored under its key. A strong existing value that disagrees with the incoming one is the model's own signal that something is being overwritten. The matching older slot is then found by key in that head's slot log, at any distance, and its token index fills the table. This is a hypothesis; no paper tests it.
2. **Time-stamp every link.** Each entry records when it was made. A read can then be taken as of any earlier time by ignoring later links, which keeps questions about the past answerable.
3. **Add a trust rule.** Record whether each span came from the user or from the model's own output. Model output never supersedes a user statement.
4. **Apply it in selected heads.** Olmicro 275M has 16 attention heads. Profile which ones carry fact retrieval and apply the table only there.
5. **Check for a trace, and repair it if needed.** If redirecting the old statement is not enough, widen the redirect to the tokens that follow it, or replay a small part of the later text with the old statement masked.

### Changes to the experiments

- **U1** gains a third axis, the number of earlier values for the same fact: 1, 3, 10 and 30. It also gains a repetition control and a question about the initial value.
- **U2** gains three oracles: redirect the old statement only; redirect it and the next 16, 64 and 256 tokens; and a full replay with the old statement removed, which is the reference. It also records, per recurrent head, the key cosine between the two statements and the size of the correction written.
- **U3** gains a context-boundary arm, since a simulated task reset was the one wording change that helped in the published tests. Plain instructions are expected to do little.
- **U4** gains three arms: rule D; down-weighting stale slots by 0.01 and 0.1 in selected heads; and a budgeted replay of 2% and 5% of the later text.
- **U5** gains as-of questions, answered by reading the table at an earlier time.
- **U6** scales to hundreds of updates per fact, the range where the published curves reach zero.

### What I did not find

No paper studies stale facts in the persistent attention store of a hybrid model. SleepGate is the nearest, and it is a single-author preprint on a toy model. MemStrata is also a single-author preprint with small benchmarks. Neither has been reproduced as far as I could see.

## Sources

- The author's updated FINDINGS.md of 2 December 2026, experiments 1 to 17. All measured figures in this note come from it.
- [Layer-managed memory sidecar: maths and design note](https://claude.ai/artifact/GidX5Bsvi7meb8Tn7umtmK), for the slot maths, the synthetic two-values check and the trained overwrite rule.

The redirect table and its rules are proposals. None has been run, on synthetic data or on the model. The papers are linked in the related-work table; I opened each one, and took figures only from those pages.
