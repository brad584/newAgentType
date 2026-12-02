# Layer-managed memory sidecar: maths and design note

Dec 2, 2026 · @Brad Powar

## Summary

The sidecar can take over both layer memories in Olmicro without retraining: exactly for the recurrent layers, and for the attention layers exactly only when every slot is read. Moving search and storage into the sidecar is the right split, provided the layers keep the decisions.

**Established by the maths and a numerical check**

- A Gated DeltaNet state equals an append-only slot table plus one running decay clock. The check reproduced the state to a relative error of about 10^-15.
- The model then needs only the latest request. Everything earlier reaches it through sidecar reads.
- Errors in the stored state shrink at the layer's own forgetting rate.

**What the check overturned**

- Recurrent slots hold corrections, not memories, and they cancel each other. Reading 16 to 256 of 3,000 slots gave errors from 5% to over 200%. The fixed matrix has to stay, as the sidecar's read index.
- Externalising a recurrent state adds persistence and addressability, but no capacity. Recall from a 64-dimensional matrix fell to 0.43 at 128 stored items. A sharp read over slots held 1.00 at 8,192, and that read needs training.

**Forgetting**

- Only the recurrent stores decay, and in the exact design that loses nothing the original model could recall.
- In the trained design, decay must not erase. Used as a raw bias it cut recall of a 2,000-token-old item to 0.51; a compressed prior kept it at 1.00.
- No recency prior reliably picked the newer of two versions of a fact. Overwrite did.

**Measured on Olmicro 275M**

- In a single pass, the exact sidecar is the same function as the unmodified model: top-1 agreement 1.000 and a largest logit difference of 5 × 10^-5 over 1,024 tokens.
- The state rebuilt from the slot log matches the recurrence within 2 × 10^-5 per layer in 32-bit floats.
- Attention is much flatter than assumed. Reading 256 slots, the worst heads still leave out 18% to 26% of the softmax mass.
- The gate form is a\_t = b\_t = β\_t, with β\_t in (0, 2).

**Still open**

- Whether the result survives real use: several requests, with the stores saved and restored between them. The acceptance test ran one pass.
- Whether a tail summary lets flat attention heads use a small K. It cut the error about sixfold on synthetic keys.
- How fast K must grow with thread length. At K = 256 the left-out mass was several times higher near 4,000 tokens than within 1,024.
- Behaviour past 64K tokens. The running test needs changes before its results can be read.

Figures are from Olmicro 275M where the note says so, and from synthetic gates and random keys everywhere else.

## Baseline: the two memories Olmicro has today

Olmicro repeats a block of four Gated DeltaNet layers and one full-attention layer, and uses no positional encodings ([Ai2 release post](https://allenai.org/blog/olmicro)). Each layer type keeps a different memory per head.

**Full attention.** The memory is the list of every past key and value. It only grows.

```latex
o_t = \sum_{i \le t} p_{t,i}\, v_i, \qquad p_{t,i} = \frac{\exp\left(q_t^\top k_i / \sqrt{d_k}\right)}{\sum_{j \le t} \exp\left(q_t^\top k_j / \sqrt{d_k}\right)}
```

**Gated DeltaNet.** The memory is one matrix S per head, of fixed size d\_v × d\_k.

```latex
S_t = \alpha_t\, S_{t-1}\left(I - a_t\, k_t k_t^\top\right) + b_t\, v_t k_t^\top, \qquad o_t = S_t\, q_t, \qquad S_0 = 0, \qquad \lVert k_t \rVert = 1
```

Here α\_t in (0, 1) is the decay gate, a\_t the erase strength and b\_t the write strength. Published variants differ only in how the write gate β\_t in (0, 1) sets them.

| Variant | Erase a\_t | Write b\_t | Source |
| --- | --- | --- | --- |
| Original Gated DeltaNet | β\_t | β\_t | [Yang et al.](https://ar5iv.labs.arxiv.org/html/2412.06464) |
| Olmo Hybrid | 2β\_t | 1 | [Olmo Hybrid paper](https://allenai.org/papers/olmo-hybrid) |
| Olmicro | β\_t, with β\_t in (0, 2) | β\_t | read from [the code](https://github.com/allenai/olmicro) |

The Olmo Hybrid form lets a\_t reach 2, which allows an eigenvalue of −1 and so swap-like dynamics. Every result below holds for any a\_t in \[0, 2\] and any b\_t.

**Extra per-thread state in Olmicro.** A short convolution of width 4 runs over q, k and v before the recurrence, so the sidecar must also keep each recurrent layer's last three inputs. Keys and queries are normalised to unit length inside the kernel, and a gated output norm follows the read. Olmicro 275M has 10 layers with eight heads each: recurrent at 0 to 3 and 5 to 8 with d\_k = 128 and d\_v = 256, attention at 4 and 9.

**The four operations as they exist today**

| Operation | Full attention | Gated DeltaNet |
| --- | --- | --- |
| Search | Softmax over every stored key | Matrix times query |
| Add | Append (k, v) | Add b v kᵀ to the matrix |
| Update | None | Erase what sits under k, then write |
| Delete | None | Decay everything by α |

## The recurrent state is exactly a slot table

A Gated DeltaNet matrix can be rewritten, with no approximation, as one stored slot per token plus one running scalar per head.

**Claim.** Define the decay clock G and the correction u written at step t:

```latex
G_t = \sum_{j \le t} \log \alpha_j, \qquad u_t = b_t\, v_t - \alpha_t\, a_t\, S_{t-1} k_t
```

Then the state and the read are:

```latex
S_t = \sum_{i \le t} e^{\,G_t - G_i}\; u_i\, k_i^\top, \qquad o_t = \sum_{i \le t} e^{\,G_t - G_i}\,\left(k_i^\top q_t\right) u_i
```

**Proof.** Expanding the update rule collects every term that multiplies k\_tᵀ into u\_t:

```latex
S_t = \alpha_t S_{t-1} - \alpha_t a_t \left(S_{t-1} k_t\right) k_t^\top + b_t v_t k_t^\top = \alpha_t S_{t-1} + u_t k_t^\top
```

Assume the claim at t − 1. Multiplying by α\_t turns each weight exp(G\_{t−1} − G\_i) into exp(G\_t − G\_i), because log α\_t = G\_t − G\_{t−1}. The new slot enters with weight 1. The claim holds at t = 1 because S\_0 = 0.

**What follows**

1. Each token appends exactly one slot: (k\_t, u\_t, G\_t).
2. Decay costs one scalar addition per head. No stored slot is touched.
3. Forming u\_t needs a read of the existing state under the write key. Every write is a search followed by an append.
4. A slot holds a correction: the gap between what the layer wanted under k\_t and what was already there. It is not a standalone memory.
5. The rank of S\_t never exceeds d\_k, however many slots exist.

**Numerical check.** 3,000 tokens, d\_k = d\_v = 64, random unit keys, both gate forms from the table above.

| Check | Relative error |
| --- | --- |
| Matrix rebuilt from the slots, against the recurrence | 7 × 10^-15 or less |
| Subtracting one slot's term from the matrix, against a rebuild without that slot | 1 × 10^-15 |

The gates were synthetic, not Olmicro's. The algebra does not depend on them; the error figures in later sections do.

## The sidecar: what it stores and the four operations

A sidecar belongs to one thread and holds one independent store per layer and head. Stores are not shared across layers, because each layer's keys live in a different space; in [ELMUR](https://arxiv.org/html/2510.07151)'s ablation, sharing memory across layers cut the task score from 1.00 to 0.45.

**Slot fields**

| Field | Symbol | Recurrent head | Attention head |
| --- | --- | --- | --- |
| Key | k\_i | Unit vector, d\_k | Vector, d\_k |
| Payload | u\_i or v\_i | Correction u\_i, d\_v | Value v\_i, d\_v |
| Decay clock at write | g\_i | G at the moment of writing | Not used |
| Token index | τ\_i | Write order | Write order |
| Wall-clock time | T\_i | When it was written | When it was written |

**Derived structures, rebuilt from the slots when needed**

- Recurrent head: the clock G and the matrix S. S is a materialised view of the slot log and serves as the read index.
- Attention head: a nearest-neighbour index over the keys, and a hot tier holding the most recent W slots.

### Recurrent head: exact, no training

Search is one matrix product:

```latex
r = S\,q
```

Write covers both add and update. With a = 0 it is a pure add; with a > 0 it first removes what sits under k:

```latex
u = b\,v - \alpha\,a\,S k, \qquad S \leftarrow \alpha S + u\,k^\top, \qquad G \leftarrow G + \log \alpha, \qquad \text{append } (k,\, u,\, G)
```

Delete of slot i subtracts its current term:

```latex
S \leftarrow S - e^{\,G - g_i}\, u_i\, k_i^\top, \qquad \text{remove slot } i
```

Two different things are both called delete, and they should be kept apart.

- **Targeted removal** subtracts a slot's term from S. Later corrections were computed with that slot present, so this does not restore the state the layer would have reached had the token never arrived.
- **Log collection** drops slots whose weight has decayed to near zero. S is unchanged; only the accuracy of a later rebuild is affected.

### Attention head: no training

Search reads the K best-matching slots together with the hot tier, and renormalises over that set N\_K(q):

```latex
\hat{o} = \sum_{i \in N_K(q)} \frac{\exp\left(q^\top k_i / \sqrt{d_k}\right)}{\sum_{j \in N_K(q)} \exp\left(q^\top k_j / \sqrt{d_k}\right)}\; v_i
```

Add appends (k, v, τ, T). The pretrained model defines no update or delete for these heads. Any such step is either a runtime policy or trained behaviour, covered under trained variants.

### Latest request only

With these operations the model's input is the new request alone. A recurrent head's S already contains its whole past. An attention head reaches its past through search.

## Approximation error

The training-free design has one unavoidable approximation, the top-K attention read, and its error is bounded by the softmax mass left out. The other results below say what must not be approximated and how errors behave over time. Figures use the Olmo Hybrid gate form on 3,000 synthetic tokens.

### 1. Top-K attention read

Let p\_D be the softmax mass the full read places on the slots left out, and V the largest value norm. Then:

```latex
\lVert o - \hat{o} \rVert \le 2\, p_D\, V
```

The difference is the left-out terms plus the renormalisation of the kept ones, and each part has norm at most p\_D V. With exact search the sidecar can bound p\_D during the read, because every left-out logit is at most the K-th largest, s\_(K), among N slots:

```latex
p_D \le \frac{(N - K)\, e^{\,s_{(K)}}}{\sum_{i \in N_K} e^{\,s_i}}
```

On Olmicro 275M this bound exceeded 1 at K = 64 and 128, so it says nothing there. The results section has the measured mass and a proposed fix for flat heads.

### 2. Recurrent reads must not be truncated

A bound exists, with w\_i = exp(G − g\_i) the slot weight and D the set of slots left out:

```latex
\lVert r - \hat{r} \rVert \le \lVert q \rVert \sum_{i \in D} w_i\, \lVert u_i \rVert
```

In practice the error is far too large, because corrections cancel and leaving some out breaks the sum.

| Slots read, of 3,000 | Fast-forgetting head (mean α 0.989) | Slow-forgetting head (mean α 0.9994) |
| --- | --- | --- |
| 16 | 0.82 | 1.9 |
| 64 | 0.43 | 2.3 |
| 256 | 0.05 | 2.3 |
| 1,024 | 0.00 | 1.4 |

Values are the median relative read error. The matrix S gives the exact read in d\_k × d\_v multiplications, so truncation is never needed.

### 3. Collecting decayed slots

Dropping slots from the log does not change S. It limits how exactly S can later be rebuilt:

```latex
\lVert S - S_{\text{rebuilt}} \rVert_2 \le \sum_{i \in \text{dropped}} e^{\,G - g_i}\, \lVert u_i \rVert
```

| Weight threshold | Slots kept, of 3,000 | Worst read error | Bound |
| --- | --- | --- | --- |
| 0.1 | 241 | 0.67 | 90 |
| 0.01 | 440 | 0.069 | 8.6 |
| 0.001 | 641 | 0.0070 | 0.84 |
| 0.0001 | 833 | 0.00066 | 0.090 |

These rows are the fast-forgetting head, where a typical read has norm 5.1. The bound is more than 100 times looser than the measured error. On the slow-forgetting head no slot fell below weight 0.1 in 3,000 tokens, so nothing could be collected. How much of a log is collectable depends entirely on the learned α values.

### 4. Errors carried through writes

Suppose the read inside a write is off by ε\_t, for example after a rebuild from a collected log or at reduced precision. The state error E\_t = S\_t − Ŝ\_t then obeys:

```latex
E_t = \alpha_t\, E_{t-1}\left(I - a_t k_t k_t^\top\right) + \alpha_t a_t\, \varepsilon_t k_t^\top, \qquad \lVert E_t \rVert_2 \le \alpha_t \lVert E_{t-1} \rVert_2 + \alpha_t a_t \lVert \varepsilon_t \rVert
```

The inequality uses the fact that I − a k kᵀ has norm 1 for a in \[0, 2\]. When every α\_t is at most some ᾱ below 1:

```latex
\sup_t \lVert E_t \rVert_2 \le \frac{\bar{\alpha}\, \bar{a}\, \bar{\varepsilon}}{1 - \bar{\alpha}}
```

A head that forgets also forgets its errors. A head with α near 1 accumulates them linearly. In the check, ignoring slots below weight ε inside every write left a final relative state error of about 0.9 ε.

### 5. Merging slots

Two slots with the same key merge exactly: the payloads add, each scaled by its current weight, and the clock resets to G. If the keys differ and both are replaced by a shared key k̄, the cost is bounded:

```latex
\lVert \Delta S \rVert_2 \le w_i \lVert u_i \rVert\, \lVert k_i - \bar{k} \rVert + w_j \lVert u_j \rVert\, \lVert k_j - \bar{k} \rVert
```

### 6. Capacity does not change

Externalising a recurrent state adds no capacity, because the read is still linear in a d\_k-dimensional key space. A sharp read over slots behaves differently.

| Items stored | Delta-rule matrix, d = 64 | Softmax read over all slots | Softmax read, top 32 slots |
| --- | --- | --- | --- |
| 32 | 0.80 | 1.00 | 1.00 |
| 64 | 0.67 | 1.00 | 1.00 |
| 128 | 0.43 | 1.00 | 1.00 |
| 512 | 0.16 | 1.00 | 1.00 |
| 2,048 | 0.02 | 1.00 | 1.00 |
| 8,192 | 0.00 | 1.00 | 1.00 |

Values are the mean cosine between the retrieved and the stored value. Keys and values were random unit vectors and each query was the exact stored key, which is the best case for the sharp read. The pattern matches the [modern Hopfield result](https://arxiv.org/abs/2008.02217) that an attention-style read stores exponentially many patterns in the dimension. Using it on a recurrent head changes the model, so it needs training.

## Recency and order signals

The training-free design needs no added position signal: Olmicro's attention is a set lookup, and its recurrent layers carry order themselves. Recency signals matter for three other jobs: keeping recent slots hot, deciding what to collect, and the trained variants.

### What Olmicro uses today

- Olmicro has no positional encodings. Ai2's stated reason is that the recurrent layers process tokens in sequence ([release post](https://allenai.org/blog/olmicro)).
- Olmo Hybrid, its predecessor, removed RoPE after mid-training on the reasoning that the recurrent layers already supply implicit position ([paper](https://allenai.org/papers/olmo-hybrid)).
- Causal models in general recover position without encodings. One proposed route is counting predecessors through the causal mask ([Haviv et al.](https://arxiv.org/abs/2203.16634v2)); another is that nearby embeddings stay more similar than distant ones ([Zuo and Guerzhoy](https://arxiv.org/html/2501.00073v1)).

### What that means for the sidecar

- **Attention heads.** A softmax over (key, value) pairs with no positional term is permutation-invariant. The order in which retrieved slots arrive cannot change the output, so the top-K bound is the only thing that governs equivalence.
- **Recurrent heads.** Writes do not commute. The sidecar must apply them in token order.
- **Neither** has any sense of wall-clock time between sessions.

### Candidate signals

| Signal | What it measures | Works without training | Prior use |
| --- | --- | --- | --- |
| Decay clock, G − g\_i | How much the head has forgotten since the write; learned and content-dependent | Yes, for recurrent heads: it is their own slot weight | Derived in this note |
| Token index τ | Write order | Yes for the hot tier, tie-breaks and fetching neighbours; no as an attention bias | [ELMUR](https://arxiv.org/html/2510.07151) stores each slot's last-update step and adds a learned relative bias; removing that bias together with its LRU rule cut a task score from 1.00 to 0.22 |
| Chronological ordering of retrieved slots | Relative order | No effect on Olmicro's attention; matters for order-sensitive readers | [M+](https://arxiv.org/html/2502.00592v2) gives each memory token an age and sorts retrieved tokens by it |
| Wall-clock time T | Real time elapsed across sessions | Yes, as a line of text at the start of each request | None found at layer level |
| Time since last read | Recency of use | Yes, as an eviction policy only | [Generative Agents](https://arxiv.org/pdf/2304.03442) decays by 0.995 per sandbox hour since last retrieval; ELMUR overwrites the least recently used slot |
| Drifting context vector | Temporal neighbourhood of a slot | Possibly present already in the keys | The [temporal context model](https://pmc.ncbi.nlm.nih.gov/articles/PMC2585999) explains recency by gradual drift and contiguity by reinstating a stored context |
| Multi-scale buckets | Recent tokens at fine resolution, old ones coarse | No | [Log-linear attention](https://arxiv.org/pdf/2506.04761) keeps O(log T) states per head with a learned weight per level, and has a Gated DeltaNet variant |
| Neighbour links, τ ± 1 | Adjacency in the original sequence | Yes; τ is enough to fetch a hit's neighbours | The Differentiable Neural Computer's temporal links, which [transformers lack](https://arxiv.org/pdf/2603.19272) |

### Recommendation

1. Use the decay clock as the recency signal for recurrent heads. It costs one scalar per slot and is exactly what the layer means by old.
2. Store τ and T on every slot. Use τ for the hot tier and for fetching neighbours of a hit.
3. Give the model elapsed time as text. Nothing in a restored state can reveal it.
4. For trained variants, use the decay clock as a compressed logit bias, never raw, and try it before a learned bias over τ. The formula is in the trained-variants section.

**Test result.** On Olmicro 275M the cosine between attention keys fell smoothly with distance in layer 4: 0.74 at one token, 0.48 at 16, 0.35 at 256 and 0.22 at 2,048. Retrieval by key therefore favours nearby slots with no added bias. Recurrent-layer keys were nearly flat beyond two tokens, so their recency lives in the decay clock.

## Moving search and storage into the sidecar

Yes: the layers should keep only the decisions, and the sidecar should run search, storage, decay and deletion. The maths above already separates along that line.

&#91;embedded content: sidecar split · model heads, per-thread stores, read and write calls\]

Each head sends a query or a write command and receives one vector back; everything inside the shaded box persists between requests.

### The interface

| Call | The layer sends | The sidecar does | Returns |
| --- | --- | --- | --- |
| Read, recurrent head | q | Computes S q | One vector, d\_v |
| Write, recurrent head | k, v, α, a, b | Reads S k, forms u, updates S and G, appends the slot | Nothing |
| Read, attention head | q, K | Searches the top K, adds the hot tier, applies softmax, sums the values | One vector, d\_v, and the bound on left-out mass |
| Write, attention head | k, v | Appends the slot and updates the index | Nothing |
| Commit | Thread, token index | Makes the writes durable | A version to snapshot or fork from |

The layers keep the projections that produce q, k and v, and the gates α and β. Those are the learned management policy: what to look for, what to store, how hard to overwrite, how fast to forget.

### Consequences

1. **Constant model-side cost.** The interface has a fixed size, so the model's work per token does not grow with the memory.
2. **The sidecar picks the index per read rule.** A linear read gets the matrix, which is exact. A softmax read gets a search index.
3. **Chunks need a protocol.** Within a chunk of new tokens, each token must see the writes of the tokens before it. A recurrent head fetches S once, runs the usual chunk kernel in the model, and commits the new S with the chunk's slots. An attention head attends over retrieved slots plus its in-chunk predecessors, then commits. During decoding this is one read and one write per head per token.
4. **Determinism holds only with exact search.** The matrix read and exact top-K are deterministic for a fixed order of operations. Approximate nearest-neighbour search is not.
5. **Training cannot reach through the sidecar.** Gradients stop at an external engine, so training needs an in-graph module that computes the same operators over a bounded window. [Memorizing Transformers](https://arxiv.org/abs/2203.08913) did not backpropagate into its external memory. [Jeong (2026)](https://arxiv.org/pdf/2603.22329) left the write projections as fixed random maps, because learning them meant backpropagating through the whole conversation history.
6. **The split matches how hybrids already work.** In Qwen3.5 and Granite hybrids, the linear-attention blocks build the query and the softmax layer performs the lookup ([Zeng et al.](https://arxiv.org/pdf/2611.01909)). Recurrent heads are natural controllers; attention heads are natural searchers.

### Where to stop

If the sidecar also decides what to keep, management has left the layers. ELMUR's least-recently-used rule is a fixed policy of that kind. [Titans](https://arxiv.org/abs/2501.00663) goes further and makes the memory itself a module that learns during use. Both are different designs from the one specified here, where the layers decide and the sidecar executes.

## Forgetting: what decays, and what must not

Decay belongs in the exact design, because the pretrained weights expect it and nothing is lost there. In the trained design, erasing by age is a carry-over from the fixed-size matrix and should go.

### What decays today

| Store | Decays | Rate |
| --- | --- | --- |
| Recurrent store | Yes | The learned gate α\_t, applied once per token processed; idle time between requests causes none |
| Attention store | No | Every slot stays at full weight |

### Why the exact design loses nothing

- The original model's recurrent layers never held the full thread. They held only the decayed matrix.
- The full thread reached the model through the attention cache, and the attention store keeps that cache whole.
- So at any point in a thread, the sidecar model can recall what the original could, within the top-K bound.
- Removing decay here would change every recurrent read and push the weights off what they learned.

One limit remains. The gates were trained on sequences up to 64K tokens, so on a much longer thread early content fades from the recurrent heads and survives only in the attention store.

### Why erasing by age should go

| Job decay does | Still needed with a sidecar |
| --- | --- |
| Frees room in a fixed-size matrix | No; the store is unbounded |
| Lets newer information win over stale | Yes, but overwrite does it better |

Age is a poor proxy for relevance in a persistent agent. A fact stated on the first day should not fade because a million tokens have passed.

### Check: four recency priors in a sharp read

The store held 3,000 slots with d = 64, sharpness 32 and fast-forgetting gates (mean α 0.989). The first table is recall of a unique item, as the cosine to its stored value.

| Written, tokens ago | No prior | Raw decay | Floored at 4 | Log-compressed |
| --- | --- | --- | --- | --- |
| 1,000 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2,000 | 1.00 | 0.51 | 1.00 | 1.00 |
| 2,900 | 1.00 | 0.03 | 1.00 | 1.00 |

The second table writes two different values under one key and reads the cosine to the newer one. A value near 0.70 is an even blend of old and new.

| Newer and older written, tokens ago | No prior | Raw decay | Floored at 4 | Log-compressed |
| --- | --- | --- | --- | --- |
| 10 and 60 | 0.70 | 0.83 | 0.83 | 0.81 |
| 10 and 1,000 | 0.71 | 1.00 | 1.00 | 1.00 |
| 500 and 550 | 0.71 | 0.91 | 0.71 | 0.74 |
| 2,000 and 2,050 | 0.70 | 0.44 | 0.70 | 0.71 |
| 2,000 and 2,900 | 0.71 | 0.60 | 0.71 | 0.82 |
| 2,000, with the older slot overwritten | 1.00 | 0.55 | 1.00 | 1.00 |

- Raw decay buries old items, which confirms the concern.
- A bounded prior never buries, but no prior reliably separates two versions of a fact.
- Overwrite was the only rule that returned the newer value every time.

### Rules for the trained design

1. **Never erase by age.** A slot leaves only by overwrite or by an explicit storage policy.
2. **Supersede by overwrite.** The update rule in the next section does this.
3. **Keep recency as a compressed prior.** It breaks ties toward newer slots at every age and never buries an old one.
4. **Keep the learned gate.** It still drives the clock; what changes is how the clock is used.

## Trained variants

Training buys two things the exact design cannot: capacity beyond d\_k in the recurrent heads, and update and delete in the attention heads.

### Sharp read with a decay prior

Store values v\_i in the slots instead of corrections, and add a compressed recency prior to each logit. Here f\_i is the forgetting the head has accumulated since slot i was written:

```latex
o = \sum_{i \in N_K(q)} \operatorname{softmax}_i\left(\lambda\, k_i^\top q - \gamma \log\left(1 + f_i\right)\right) v_i, \qquad f_i = g_i - G \ge 0
```

λ is a learned sharpness and γ a learned prior strength, per head; the check used γ = 1. The raw clock difference G − g\_i must not be used as the bias, because it buries old slots. The capacity table above is the reason for the sharp read.

### Update in a slot store

On each write, find the nearest existing slot j\* by key similarity. Overwrite it if the match is close enough, and append otherwise:

```latex
k_{j^*}^\top k_t \ge \theta: \quad v_{j^*} \leftarrow v_{j^*} + a_t \left(v_t - v_{j^*}\right), \quad g_{j^*} \leftarrow G \qquad \text{else append } (k_t,\, v_t,\, G)
```

For training, the hard choice becomes a soft one over the retrieved slots:

```latex
\pi_j = \operatorname{softmax}_j\left(\lambda\, k_j^\top k_t\right), \qquad v_j \leftarrow v_j + a_t\, \pi_j \left(v_t - v_j\right)
```

### Delete

Slots are not erased by age; the forgetting section gives the reason. If storage must be capped, the option in the literature is a learned keep-or-evict score per token and head. [He and Garner](https://arxiv.org/pdf/2510.20787) trained one beside Gated DeltaNet with a straight-through estimator and a cap of 512 retained pairs per head. Results were mixed: at 0.4B parameters it scored 63.3 on single-needle retrieval against 51.7 for plain Gated DeltaNet, but at 1.4B it scored 83.1 against 88.9.

### Training through discrete steps

- Train with soft operations over a bounded window, then switch to top-K at inference.
- Use a straight-through estimator for the add-or-overwrite threshold.
- Send no gradient into slots older than the window.
- Make training sequences longer than the window. A write pays off only thousands of tokens later, and nothing teaches it otherwise.

### Starting point

Olmicro's recurrent heads already emit a key, a value, a decay gate and a write gate for every token. Fine-tuning changes how those are consumed, not what is produced.

## Newer work, 2024 to 2026

I found no published system that combines all four requirements: a per-layer store replacing both memories, search and edits driven by the layers, persistence keyed by thread, and latest-request-only input. Each piece exists separately.

| Work | Date | What it stores, and where | How memory changes | Bearing on this design |
| --- | --- | --- | --- | --- |
| [Who Asks, Who Answers](https://arxiv.org/pdf/2611.01909) | Nov 2026 | Nothing new; an analysis of Qwen3.5 and Granite hybrids | Not applicable | Linear attention builds the query and softmax attention does the lookup |
| [Frozen Memory Is Not Enough](https://arxiv.org/pdf/2608.17050v4) | Aug 2026, NeurIPS 2026 | An addressable table of learned vectors outside the model | Hash addressing; the table is never rewritten | Moving a memory table to another model needs a reader trained on the new model |
| [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791) | May 2026, NeurIPS 2026 | The same fixed matrix per head | Separate channel-wise erase and write gates, with channel-wise decay | The recurrent rule is still changing; a channel-wise decay turns the scalar clock into a vector |
| [Trained Persistent Memory for Frozen Decoder-Only LLMs](https://arxiv.org/pdf/2603.22329) | Mar 2026 | A persistent bank of 64 vectors beside a frozen GPT-2 | Six read and write designs, with decay 0.95 | Memory persisted across 30 sessions; cross-attention, Hebbian and slot designs worked best; one benchmark, one seed |
| [ELMUR](https://arxiv.org/html/2510.07151) | Oct 2025, revised Mar 2026 | Slots per layer, each with its last-update step | Least-recently-used slot replaced or blended | Per-layer update and rewrite with a recency bias; tested on reinforcement learning, not language |
| [Learnable token eviction](https://arxiv.org/pdf/2510.20787) | Oct 2025 | A capped set of key-value pairs per head beside Gated DeltaNet | Learned keep-or-evict per token | Delete for attention heads; mixed results |
| [Log-linear attention](https://arxiv.org/pdf/2506.04761) | Jun 2025 | O(log T) matrices per head | Fenwick-tree merging of buckets | A middle point between one matrix and a full slot list |
| [LM2](https://arxiv.org/abs/2502.06049) | Feb 2025 | A memory store beside each decoder block | Cross-attention read, gated update | Reports 37.1% over a recurrent-memory baseline on BABILong |
| [M+](https://arxiv.org/html/2502.00592v2) | Feb 2025, ICML 2025 | Hidden-state tokens per layer, with a long-term pool of up to 150k tokens per layer held on CPU | Oldest dropped; a co-trained retriever fetches once per layer | The closest match on per-layer search; retention went from under 20k to over 160k tokens on Llama-3.1-8B |
| [Titans](https://arxiv.org/abs/2501.00663) | Dec 2024 | A neural memory module | Learns during use | Memory that manages itself; claims contexts beyond 2M tokens |
| [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) | Dec 2024, ICML 2025 | Trained key-value tables, up to 128B parameters | Not written during use | Evidence that sparse key lookup scales |
| [ARMT](https://ar5iv.labs.arxiv.org/html/2407.04841) | Jul 2024 | One associative matrix per layer | Reads the old value, writes the difference | The same erase-then-write rule, per segment; best run 79.9% on single-fact questions over 50M tokens, three-run mean 49.6% |
| [Memorizing Transformers](https://arxiv.org/abs/2203.08913) | Mar 2022 | Past (key, value) pairs outside the model, read by one layer | Append only; approximate nearest-neighbour search | The search half of this design; gains continued up to 262K tokens of memory |

The search was not exhaustive. It relied on web search, mostly of arXiv.

## Results on Olmicro 275M

The exact design passes on real weights, and the top-K attention read does not hold at small K. The runs used wikitext-103 validation text in 32-bit floats on 2 December 2026; the figures come from the experiment files listed under Sources.

| Experiment | Result | Reading |
| --- | --- | --- |
| Gate form, from the shipped code | a\_t = b\_t = β\_t, with β\_t in (0, 2) | Covered by the algebra |
| α per head, 8,192 tokens | Head means run from 0.27 to 0.999994; 28 of 64 heads are below 0.92 and 18 are at 0.998 or above | Collection and error budgets must be set per head |
| Left-out mass against K, 4,096 tokens | At K = 256 the median per head is 3% to 26% in layer 4 and 9% to 18% in layer 9 | A small K is unsafe |
| Exact sidecar, 1,024 tokens | Top-1 agreement 1.000; largest logit difference 5 × 10^-5; slot rebuild within 2 × 10^-5 per layer | Same function as the unmodified model, in a single pass |
| Position probe on keys, 8,192 tokens | Within-text R² of 0.92 on attention keys, negative on a second text | Contiguity confirmed; a position code is not shown |

**Top-K attention reads with a hot tier of 64, against the exact path**

| K | Top-1 agreement | Mean KL | Largest logit difference | Positions with nothing left out |
| --- | --- | --- | --- | --- |
| 64 | 0.980 | 1.9 × 10^-3 | 1.69 | 12% |
| 128 | 0.990 | 6.8 × 10^-4 | 1.22 | 19% |
| 256 | 0.993 | 1.4 × 10^-4 | 0.61 | 31% |
| 512 | 1.000 | 7.4 × 10^-6 | 0.21 | 56% |

The last column qualifies the K = 512 row. With 1,024 tokens, over half the positions had their whole history inside the read, so that row says little about longer threads.

**What the scripts show about these runs**

- **α per head** ran eight separate 1,024-token chunks with no state carried between them, so it measured eight cold starts and not one 8,192-token thread. It saved the arithmetic mean and the minimum only.
- **Left-out mass** hard-codes the logit scale as 1/√d, while the acceptance test reads the scale from the model. It also ran in 16-bit floats. Its queries are the last 512 positions, so every read had about 3,600 to 4,100 slots.
- **The acceptance test** ran the whole sequence in one forward pass with fresh stores. It did not test latest-request-only use: no request boundaries, no saved and restored stores, no carried convolution state.
- **Top-1 flips are concentrated.** Counting only positions where something was left out, the flip rate was 2.2% at K = 64, 1.2% at K = 128 and 1.0% at K = 256.
- **The position probe** discards the rank correlation on the second text, and its docstring describes a first-half to second-half split that the code does not run.

### Four readings that differ from the findings file

1. **Most slow heads can still be collected.** At a mean α of 0.9994, a slot's weight falls below 0.001 after about 12,000 tokens, so about 80% of a 64K log is collectable. Only three of 64 heads can collect nothing within 64K: L0h5, L1h5 and L1h4.
2. **Few heads are steady retainers.** Of the 25 heads with a mean α of 0.99 or more, 14 have a minimum below 0.5: they hold, then flush on particular tokens. Only five heads never drop below 0.9, all in layers 0 to 2, and error accumulation is a risk for those five alone, because a flush also clears error. The arithmetic mean overstates retention; the mean of log α and a count of flushes describe a head better.
3. **The bound on left-out mass is empty below K = 256.** Its largest value exceeded 1 at K = 64 and 128. It tightened from 11 times the measured mass at K = 64 to under 3 times at K = 512.
4. **The probe shows temporal context, not a position code.** It was trained and tested on interleaved positions of one text, where slow topic drift alone predicts position. The second-text score cannot settle it either way, because R² penalises a constant offset between texts and the rank correlation there was not saved. The contiguity curve stands, and it is what retrieval needs.

### Proposed fix: a tail summary for flat heads

A flat head spreads mass over many slots, and that part of a softmax can be summarised from fixed-size running sums instead of being read slot by slot. Per attention head the sidecar keeps four means over all N slots: the mean key k̄, the mean value v̄, C as the mean of k kᵀ, and M as the mean of v kᵀ. For a scaled query q, with c the K-th largest logit:

```latex
\mu = q^\top \bar{k}, \qquad \sigma^2 = q^\top C\, q - \mu^2, \qquad \kappa = M q - \mu\, \bar{v}, \qquad z = \frac{c - \mu - \sigma^2}{\sigma}
```

```latex
Z_D = N e^{\mu + \sigma^2/2}\, \Phi(z), \qquad n_D = N e^{\mu + \sigma^2/2} \left[ \bar{v}\, \Phi(z) + \kappa \left( \Phi(z) - \frac{\varphi(z)}{\sigma} \right) \right]
```

```latex
\hat{o} = \frac{\sum_{i \in N_K} e^{s_i} v_i + n_D}{\sum_{i \in N_K} e^{s_i} + Z_D}
```

This treats the left-out logits as a Gaussian cut off at c, with values linear in the logit; Φ and φ are the standard normal distribution and density. The read stays fixed-size, at the cost of one more matrix product per head.

| Left-out mass | K | Top-K only | With tail summary |
| --- | --- | --- | --- |
| 0.37 | 64 | 0.127 | 0.021 |
| 0.26 | 128 | 0.081 | 0.013 |
| 0.16 | 256 | 0.046 | 0.007 |

Values are the median relative error of the attention output on 4,096 synthetic slots with a mean key cosine of 0.30. The synthetic logits are Gaussian by construction, so this is the favourable case and real heads may gain less. Two simpler variants did not work: a mean-only tail gave little gain, and an uncut Gaussian made the error worse. The idea is a sparse-plus-low-rank read, a combination [Scatterbrain](https://www.arxiv.org/abs/2110.15343) found better than either part alone.

## Open questions and next experiments

Five of the eight questions now have an answer from Olmicro 275M.

| Question | Status |
| --- | --- |
| Gate form | Closed |
| α per head on real text | Closed; add the mean of log α and flush counts |
| Left-out softmax mass against K | Closed, negative |
| Whole model through the sidecar | Exact path passed; top-K needs a longer test |
| Position in attention keys | Contiguity confirmed; position code open |
| Past 64K tokens | Running |
| Path for a weights change | Open |
| Slot form under channel-wise decay | Open |

**Next experiments, in order**

1. **Latest-request-only acceptance test.** Split the sequence into several requests. Between them, save the stores and the convolution state to disk and reload them. Compare logits with the single-pass reference. This is the design's central claim and it is untested.
2. **Tail summary on layers 4 and 9.** Measure output error and end-to-end logits at K = 64, 128 and 256, against top-K alone.
3. **Left-out mass against thread length at fixed K.** Run from 1K to 64K tokens with the model's own logit scale, in 32-bit floats.
4. **Acceptance test at 8K and 32K tokens.** At 1,024 tokens too many positions are read whole.
5. **Rebuild error against thread length in 32-bit floats.** It was 2 × 10^-5 at 1,024 tokens. If it grows, the sidecar should hold S in 64-bit.
6. **α on one continuous thread.** Carry state across chunks, and save the mean of log α and the count of flushes per head.
7. **Position probe, repaired.** Save the rank correlation on the second text, add a first-half to second-half split, and train on many texts.
8. **Past 64K tokens, redesigned.** Vary the distance from needle to query, place every fact at every depth, add a run with no needle, and compare the same text before and after the horizon.
9. **Path for a weights change.** Either replay the raw log through the new weights, or train a reader on the new model.
10. **Slot form under channel-wise decay.** Gated DeltaNet-2 uses it, and the scalar clock would become a vector.

## Sources

**Olmicro and its layer types**

- [Introducing Olmicro](https://allenai.org/blog/olmicro), Ai2, 30 November 2026
- [Olmo Hybrid: From Theory to Practice and Back](https://allenai.org/papers/olmo-hybrid), Ai2
- [Gated Delta Networks](https://ar5iv.labs.arxiv.org/html/2412.06464), Yang, Kautz and Hatamizadeh
- [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791), Hatamizadeh, Choi and Kautz
- [Log-Linear Attention](https://arxiv.org/pdf/2506.04761)
- [Who Asks, Who Answers](https://arxiv.org/pdf/2611.01909), Zeng, Feng and Chen

**Memory beside or inside the layers**

- [Memorizing Transformers](https://arxiv.org/abs/2203.08913), Wu et al.
- [Associative Recurrent Memory Transformer](https://ar5iv.labs.arxiv.org/html/2407.04841), Rodkin et al.
- [Memory Layers at Scale](https://arxiv.org/abs/2412.09764), Berges et al.
- [Titans](https://arxiv.org/abs/2501.00663), Behrouz, Zhong and Mirrokni
- [M+](https://arxiv.org/html/2502.00592v2), Wang et al.
- [LM2: Large Memory Models](https://arxiv.org/abs/2502.06049), Kang et al.
- [Learnable token eviction](https://arxiv.org/pdf/2510.20787), He and Garner
- [ELMUR](https://arxiv.org/html/2510.07151)
- [Trained Persistent Memory for Frozen Decoder-Only LLMs](https://arxiv.org/pdf/2603.22329), Jeong
- [Transformers are Stateless Differentiable Neural Computers](https://arxiv.org/pdf/2603.19272), Tang and Xie
- [Frozen Memory Is Not Enough](https://arxiv.org/pdf/2608.17050v4), Li et al.
- [Hopfield Networks is All You Need](https://arxiv.org/abs/2008.02217), Ramsauer et al.

* [Scatterbrain: Unifying Sparse and Low-rank Attention Approximation](https://www.arxiv.org/abs/2110.15343), Chen et al.

**Recency, order and position**

- [Transformer Language Models without Positional Encodings Still Learn Positional Information](https://arxiv.org/abs/2203.16634v2), Haviv et al.
- [Position Information Emerges in Causal Transformers Without Positional Encodings](https://arxiv.org/html/2501.00073v1), Zuo and Guerzhoy
- [Generative Agents](https://arxiv.org/pdf/2304.03442), Park et al.
- [A context-based theory of recency and contiguity in free recall](https://pmc.ncbi.nlm.nih.gov/articles/PMC2585999), Sederberg, Howard and Kahana

**Numerical checks**

The synthetic tables come from sidecar\_check.py, a numpy script written for this note with eight checks. It is attached in the chat.

**Olmicro 275M experiments**

The measured results come from the author's experiment files of 2 December 2026: FINDINGS.md, exp2\_alpha\_per\_head.json, exp3\_topk\_mass.json, exp4\_acceptance.json and exp5\_position\_probe.json.
