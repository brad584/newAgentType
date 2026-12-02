"""
G1 — latest-request-only exact acceptance (Qwen3.5-0.8B).

Claim under test:
  After Run A processes a multi-turn conversation and its cache is captured
  into sidecar stores (engine_qwen35), a seeded cache + sidecar lets Run B
  process ONLY the latest request block and reproduce Run A's logits on that
  block (bf16 kernel-shape noise measured, not assumed).

Design (all prerequisites verified in G0 / session reads):
  Run A: full conversation sequence, DynamicCache(config), logits_to_keep=T_req.
  capture_sidecar(cache, config, device) -> per-layer stores.
  Run B: fresh DynamicCache(config), seed_cache(stores), forward ONLY request
         tokens with explicit 2D position_ids arange(N_past, N_total)
         (TextModel expands ndim==2 -> (4,B,T)); attention_mask=None.
  Run C/D: isolation variants (seed attention-only / linear-only) — diagnostic
         only, expected to diverge.

Pass criteria (pre-registered):
  - top-1 agreement Run B vs Run A on request block >= 0.90
  - mean |dlogit| <= 0.25
  - Run B vs Run A' (bf16 same-run refed twice? no — A is deterministic;
    instead noise reference = Run A vs Run A2, identical full-sequence re-run)
  Everything reported honestly; no gate weakening.
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine_qwen35 import (  # noqa: E402
    AttentionStore,
    RecurrentStore,
    capture_sidecar,
    seed_cache,
    split_layer_types,
)

MODEL = str(Path.home() / "sidecar/models/Qwen3.5-0.8B-weight-space-programming")
RESULTS = Path.home() / "sidecar/results/g1_acceptance.json"


def log(msg):
    print(f"[g1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from transformers.cache_utils import DynamicCache

    torch.manual_seed(0)
    dev = torch.device("cuda")

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="eager"
    ).to(dev)
    model.eval()
    cfg = model.config

    # ---------------------------------------------------------------
    # 1. Conversation: facts spread across turns; request block at the end.
    # ---------------------------------------------------------------
    conversation = (
        "User: My name is Elias and I live in Rotterdam.\n"
        "Assistant: Nice to meet you Elias. Rotterdam is a great city.\n"
        "User: I work as a marine biologist at the Port of Rotterdam.\n"
        "Assistant: That sounds fascinating, Elias.\n"
        "User: My favourite colour is deep teal, and my cat is called Nimbus.\n"
        "Assistant: Teal is a lovely colour, and Nimbus is a great cat name.\n"
        "User: Last month I travelled to Lisbon for a conference on coral reefs.\n"
        "Assistant: Lisbon is a wonderful place for a marine conference.\n"
        "User: I have two sisters, one named Mira who is a lawyer.\n"
        "Assistant: Family is important. Mira sounds accomplished.\n"
        "User: My budget for the new lab project is 45000 euros.\n"
        "Assistant: That is a solid budget for a lab project.\n"
        "User: Please repeat: my name is"
    )
    # Request block located via offset mapping (BPE-boundary safe: the leading
    # space of the suffix may merge into the preceding token, so token-id
    # subsequence matching is unreliable; char offsets are exact).
    suffix = "User: Please repeat: my name is"
    enc = tok(conversation, return_tensors="pt", return_offsets_mapping=True)
    ids = enc.input_ids.to(dev)
    n_total = ids.shape[1]
    om = enc["offset_mapping"][0].tolist()  # (char_start, char_end) per token
    suffix_char = conversation.rindex(suffix)
    cand = [t for t, (s, e) in enumerate(om) if s is not None and s >= suffix_char]
    assert cand, "offset mapping found no tokens at/after suffix start"
    first_req_tok = min(cand)
    n_req = n_total - first_req_tok
    n_past = first_req_tok
    log(f"request block tokens decode to: {tok.decode(ids[0, n_past:].tolist())!r}")
    log(f"tokens: total={n_total} past={n_past} request_block={n_req}")
    assert n_past >= 100 and n_req >= 4, "conversation too short / block mis-sized"

    # ---------------------------------------------------------------
    # 2. Run A: full sequence, fresh hybrid cache.
    # ---------------------------------------------------------------
    cache_a = DynamicCache(config=cfg)
    with torch.no_grad():
        out_a = model(input_ids=ids, attention_mask=None, past_key_values=cache_a,
                      use_cache=True, logits_to_keep=n_req)
    logits_a = out_a.logits.float()  # (1, n_req, V)
    log(f"run A logits: {tuple(logits_a.shape)}")

    # Determinism reference: identical full re-run (same shapes) -> bf16 is
    # deterministic for identical inputs/shapes; measure to confirm.
    cache_a2 = DynamicCache(config=cfg)
    with torch.no_grad():
        out_a2 = model(input_ids=ids, attention_mask=None, past_key_values=cache_a2,
                       use_cache=True, logits_to_keep=n_req)
    logits_a2 = out_a2.logits.float()
    noise_ref = (logits_a - logits_a2).abs().max().item()
    log(f"run A vs A2 (identical rerun) max|d| = {noise_ref:.6f}")

    # ---------------------------------------------------------------
    # 3. Capture sidecar stores from a PAST-ONLY run.
    #    The sidecar must hold exactly the N_past tokens that Run B will NOT
    #    re-feed. Capturing from Run A (which processed all 183 tokens) would
    #    duplicate the request block when Run B feeds it again.
    # ---------------------------------------------------------------
    cache_past = DynamicCache(config=cfg)
    with torch.no_grad():
        model(input_ids=ids[:, :n_past], attention_mask=None,
              past_key_values=cache_past, use_cache=True, logits_to_keep=1)
    stores = capture_sidecar(cache_past, cfg, dev)
    full_layers, lin_layers = split_layer_types(cfg)
    log(f"stores captured: {sorted(stores.keys())}")
    assert set(stores.keys()) == set(full_layers) | set(lin_layers)

    # Store self-consistency: rebuild S from per-token slots vs committed S.
    # NOTE: cache-captured stores carry S + conv state only; per-token slots
    # require kernel recording (M2+). rebuild-vs-committed is checked there.
    rebuild_check = {}
    for li, st in stores.items():
        if isinstance(st, RecurrentStore):
            rebuild_check[li] = {"n_slots": len(st.slots_k),
                                 "S_absmax": st.S.abs().max().item(),
                                 "conv_state_is_none": st.conv_state is None}
            log(f"layer {li} recurrent store: S_absmax={st.S.abs().max().item():.4f} "
                f"conv_state_none={st.conv_state is None} n_slots={len(st.slots_k)}")

    # Attention store materialise sanity: shapes + token counts.
    attn_check = {}
    for li, st in stores.items():
        if isinstance(st, AttentionStore):
            st._materialise()
            attn_check[li] = {"T": st.n_tokens, "k_shape": tuple(st.K_buf.shape)}
            log(f"layer {li} attention store T={st.n_tokens} k={tuple(st.K_buf.shape)}")

    # ---------------------------------------------------------------
    # 4. Run B: seeded cache, request block only.
    # ---------------------------------------------------------------
    cache_b = DynamicCache(config=cfg)
    seed_cache(cache_b, stores)
    seen = cache_b.get_seq_length()  # layer 0 -> redirects to first full-attn layer
    log(f"seeded cache get_seq_length() = {seen} (expect {n_past})")
    assert seen == n_past

    req_ids = ids[:, n_past:]
    pos = torch.arange(n_past, n_total, device=dev).unsqueeze(0)  # (1, T_req)
    with torch.no_grad():
        out_b = model(input_ids=req_ids, attention_mask=None,
                      position_ids=pos, past_key_values=cache_b,
                      use_cache=True, logits_to_keep=n_req)
    logits_b = out_b.logits.float()
    log(f"run B logits: {tuple(logits_b.shape)}")

    # ---------------------------------------------------------------
    # 5. Isolation variants (diagnostic): seed only one layer family.
    # ---------------------------------------------------------------
    def run_seeded(subset_idxs):
        c = DynamicCache(config=cfg)
        sub = {li: stores[li] for li in subset_idxs}
        seed_cache(c, sub)
        with torch.no_grad():
            o = model(input_ids=req_ids, attention_mask=None, position_ids=pos,
                      past_key_values=c, use_cache=True, logits_to_keep=n_req)
        return o.logits.float()

    logits_attn_only = run_seeded(full_layers)
    logits_lin_only = run_seeded(lin_layers)

    # ---------------------------------------------------------------
    # 6. Metrics.
    # ---------------------------------------------------------------
    def metrics(logits_x):
        d = (logits_x - logits_a).abs()
        top1_a = logits_a.argmax(-1)
        top1_x = logits_x.argmax(-1)
        agree = (top1_a == top1_x).float().mean().item()
        return {
            "max_abs": d.max().item(),
            "mean_abs": d.mean().item(),
            "median_abs": d.median().item(),
            "top1_agreement": agree,
            "per_position_max_abs": [round(v, 4) for v in
                                     d[0].max(-1).values.tolist()],
        }

    m_b = metrics(logits_b)
    m_attn = metrics(logits_attn_only)
    m_lin = metrics(logits_lin_only)
    log(f"Run B  : max={m_b['max_abs']:.4f} mean={m_b['mean_abs']:.4f} "
        f"top1={m_b['top1_agreement']:.3f}")
    log(f"attn-only seed: max={m_attn['max_abs']:.4f} top1={m_attn['top1_agreement']:.3f}")
    log(f"lin-only seed : max={m_lin['max_abs']:.4f} top1={m_lin['top1_agreement']:.3f}")

    # Continuation text comparison (qualitative).
    cont_a = tok.decode(logits_a[0].argmax(-1), skip_special_tokens=False)
    cont_b = tok.decode(logits_b[0].argmax(-1), skip_special_tokens=False)
    log(f"continuation A: {cont_a!r}")
    log(f"continuation B: {cont_b!r}")

    passed = (
        m_b["top1_agreement"] >= 0.90
        and m_b["mean_abs"] <= 0.25
        and noise_ref < 1e-4
    )

    result = {
        "model": MODEL,
        "n_total": n_total, "n_past": n_past, "n_req": n_req,
        "full_layers": full_layers, "linear_layers": lin_layers,
        "noise_ref_identical_rerun": noise_ref,
        "run_b_vs_run_a": m_b,
        "diagnostic_attn_only_seed": m_attn,
        "diagnostic_lin_only_seed": m_lin,
        "rebuild_vs_committed": {str(k): v for k, v in rebuild_check.items()},
        "attention_store_shapes": {str(k): v for k, v in attn_check.items()},
        "continuation_a": cont_a,
        "continuation_b": cont_b,
        "pass": passed,
        "criteria": {"top1_agreement_min": 0.90, "mean_abs_max": 0.25,
                     "noise_ref_max": 1e-4},
    }
    RESULTS.write_text(json.dumps(result, indent=2))
    log(f"wrote {RESULTS}")
    log(f"G1 {'PASS' if passed else 'FAIL'}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
