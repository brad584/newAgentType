# newAgentType — layer-managed memory sidecar

Research project: an external, persistent, per-thread memory engine ("sidecar")
that takes over search, storage, decay and deletion from both of
[Olmicro](https://github.com/allenai/olmicro)'s layer memories (Gated DeltaNet
recurrent state + full-attention KV cache), while the model's layers keep only
the decisions (q/k/v projections and the learned gates). The model is fed only
the latest request; everything earlier reaches it through sidecar reads.

- Design note: [`docs/resources/Layer-managed memory sidecar maths and design note.md`](docs/resources/Layer-managed%20memory%20sidecar%20maths%20and%20design%20note.md)
- Synthetic numerical checks: [`docs/resources/sidecar_check.py`](docs/resources/sidecar_check.py)

## Status (2026-12-02)

All six training-free experiments from the design note's acceptance path have
been run on real `allenai/olmicro-275m-base` weights. Headline results:

| # | Experiment | Verdict |
|---|---|---|
| 1 | Olmicro's exact gate form | a=b=β∈(0,2); α=exp(−exp(A_log)·softplus(a_proj+dt_bias)) — covered by the note's algebra |
| 2 | Per-head α on real text | Bimodal: half-lives 0.5 → 124K tokens; collection/error budgets must be per-head |
| 3 | Left-out softmax mass vs K | Attention is flat — small fixed K is unsafe; K must scale with thread length |
| 4 | Whole model through the sidecar | **Exact path passes**: logits match the unmodified model to fp32 noise (top-1 = 1.000) |
| 5 | Position probe on attention keys | R²≈0.92, sequence-relative; contiguity confirmed — retrieval by key inherits recency for free |
| 6 | Past 64K tokens | No cliff: ppl flat across the horizon, needle recall 7/7 rank-1 at depths to 70K |

Full write-up: [`sidecar/results/FINDINGS.md`](sidecar/results/FINDINGS.md) (raw JSON alongside).

## Layout

```
docs/resources/     design note + synthetic numpy checks
sidecar/engine.py   the sidecar stores (RecurrentStore slot table + S matrix,
                    AttentionStore exact/top-K reads with p_D bound)
sidecar/scripts/    exp1..exp6 experiment scripts, review-claim verification,
                    exp7 tail-summary test (in progress)
sidecar/results/    FINDINGS.md + raw JSON per experiment
```

## Reproducing

```bash
cd sidecar
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "torch==2.11.0" "transformers>=5.12,<5.16" \
    "flash-linear-attention==0.5.2" huggingface_hub datasets numpy scipy
.venv/bin/python scripts/download_model.py          # allenai/olmicro-275m-base -> sidecar/models/
.venv/bin/python scripts/exp1_gate_form.py
.venv/bin/python scripts/exp2_alpha_per_head.py wikitext 8192
.venv/bin/python scripts/exp3_topk_mass.py 4096 512
.venv/bin/python scripts/exp4_acceptance.py 1024 64,128,256,512 64
.venv/bin/python scripts/exp5_position_probe.py 8192
.venv/bin/python scripts/exp6_past64k.py 72000
```

Runs on a single 6 GB GPU (RTX 4050 laptop) — fp32 for exps 1–5, bf16 chunked
prefill for exp 6.

## Next

- Chunked-prefill commit protocol through the engine (note §"Chunks need a protocol")
- Single-token decode path against persisted stores
- Thread snapshot/restore/fork with logit-equivalence verification
- Tail-summary read for flat attention heads (exp7, under test)
- Trained variants: sharp read with compressed decay prior, overwrite-based update
