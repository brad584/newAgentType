"""Experiment 6: go past 64K tokens.

Olmicro's long-context stage stops at 64K (max_position_embeddings = 65536), so
recurrent states and attention behaviour beyond that are outside what training
covered. The sidecar design assumes the exact path keeps working arbitrarily far.

Measurements on ~72K tokens of real text (bf16, chunked prefill with the hybrid cache):
  1. Windowed perplexity every 4K tokens from 0 to ~72K — does quality degrade
     past the 64K training horizon?
  2. Needle recall: a synthetic fact inserted at depth d (1K, 16K, 32K, 48K, 62K,
     66K, 70K) is queried at the end — probability/rank of the correct continuation.
     This tests the whole memory system (attention store + recurrent states) past 64K.
  3. Per-head alpha statistics in the >64K region vs the <64K region (drift check),
     and GDN recurrent-state norm growth.

Runs on the 6GB GPU: bf16 weights (~0.6GB) + attention KV cache at 72K
(2 layers x 2 x 8 heads x 72K x 128 x 2B ~ 1.2GB) + sdpa chunked prefill.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

TOTAL_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 72000
CHUNK = 2048
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NEEDLE_DEPTHS = [1000, 16000, 32000, 48000, 62000, 66000, 70000]


def get_corpus(tokenizer, max_tokens):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
    parts, n = [], 0
    for row in ds:
        t = row["text"].strip()
        if t:
            parts.append(t)
            n += len(t)
        if n > max_tokens * 6:
            break
    ids = tokenizer("\n".join(parts), return_tensors="pt").input_ids[0]
    return ids[:max_tokens]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.bfloat16).to(device).eval()
    model.config._attn_implementation = "sdpa"

    # hooks: capture alpha (GDN) and recurrent state norms per chunk boundary
    gdn_layers = {}
    for module in model.modules():
        if type(module).__name__ == "OlmicroGatedDeltaNet":
            gdn_layers[module.layer_idx] = module

    alpha_log = {idx: [] for idx in gdn_layers}
    state_norms = {idx: [] for idx in gdn_layers}
    pos_cursor = {"t": 0}

    def gdn_hook(idx, mod):
        def hook(m, args, kwargs, output):
            hs = args[0] if args else kwargs.get("hidden_states")
            with torch.no_grad():
                g = -mod.A_log.float().exp() * F.softplus(mod.a_proj(hs).float() + mod.dt_bias)
                alpha_log[idx].append(g.exp()[0].mean(dim=0).cpu().numpy())  # mean over chunk tokens, per head
        return hook

    handles = [mod.register_forward_hook(gdn_hook(i, mod), with_kwargs=True) for i, mod in gdn_layers.items()]

    def run_prefill(ids, collect_states_at=()):
        """Chunked prefill with the hybrid cache. Returns per-chunk log-probs of the
        actual tokens (for windowed ppl) and optionally snapshots of GDN state norms."""
        cache = None
        all_logprobs = []
        snapshots = {}
        with torch.no_grad():
            for start in range(0, len(ids), CHUNK):
                chunk = ids[start:start + CHUNK].unsqueeze(0).to(device)
                out = model(chunk, use_cache=True, past_key_values=cache)
                cache = out.past_key_values
                logits = out.logits[0].float()
                # log-prob of each actual next token (shift within chunk; first token of
                # chunk 0 has no prediction, first token of later chunks predicted by
                # previous chunk's last logit — approximated here by within-chunk shift)
                lp = F.log_softmax(logits[:-1], dim=-1)
                tgt = chunk[0, 1:]
                all_logprobs.append(lp.gather(-1, tgt[:, None]).squeeze(-1).cpu())
                # NOTE: chunk is (1, S) — len(chunk) is the BATCH dim (1), not the
                # chunk length. The original run mislabeled snapshot keys as
                # start+1; true positions are start+chunk.shape[1]. (Fixed 2026-12-02
                # after external review; saved JSON keys were relabeled +2047.)
                clen = chunk.shape[1]
                if start + CHUNK in collect_states_at or start + clen == len(ids):
                    for idx in gdn_layers:
                        st = cache.recurrent_states[idx]
                        snapshots.setdefault(start + clen, {})[idx] = float(st[0].norm())
                pos_cursor["t"] = start + clen
        return torch.cat(all_logprobs), snapshots, cache

    # ---------- 1. windowed perplexity across the 64K horizon ----------
    print(f"=== 1. windowed perplexity, 0..{TOTAL_TOKENS} tokens (bf16, chunk {CHUNK}) ===")
    ids = get_corpus(tok, TOTAL_TOKENS)
    T = len(ids)
    print(f"corpus tokens: {T}")
    mark = {k for k in range(CHUNK, T + 1, 8192)} | {T}
    logprobs, snaps, cache = run_prefill(ids, collect_states_at=mark)
    # windowed ppl every 4K over the collected logprobs
    WIN = 4096
    ppl_curve = []
    for a in range(0, len(logprobs) - WIN + 1, WIN):
        lp = logprobs[a:a + WIN]
        ppl_curve.append({"start": a, "end": a + WIN, "ppl": float(torch.exp(-lp.mean()))})
        print(f"  tokens {a:6d}-{a+WIN:6d}: ppl = {ppl_curve[-1]['ppl']:.2f}")

    # ---------- 3. alpha drift + state norms (from the same run) ----------
    print("\n=== 3. GDN state norms at checkpoints & alpha drift past 64K ===")
    alpha_stats = {}
    for idx in sorted(alpha_log):
        A = np.stack(alpha_log[idx])  # (n_chunks, heads)
        n64 = 65536 // CHUNK
        pre, post = A[:n64], A[n64:]
        alpha_stats[idx] = {
            "mean_alpha_per_head_pre64k": pre.mean(axis=0).tolist(),
            "mean_alpha_per_head_post64k": post.mean(axis=0).tolist(),
        }
        drift = np.abs(post.mean(axis=0) - pre.mean(axis=0))
        print(f"  layer {idx}: max |mean alpha drift| pre->post 64K = {drift.max():.5f} "
              f"(head {int(drift.argmax())}: {pre.mean(axis=0)[drift.argmax()]:.5f} -> {post.mean(axis=0)[drift.argmax()]:.5f})")
    print("  state norms ||S|| at token counts:")
    for tpos in sorted(snaps):
        row = " ".join(f"L{i}:{snaps[tpos][i]:8.1f}" for i in sorted(snaps[tpos]))
        print(f"    t={tpos:6d}: {row}")

    del cache
    torch.cuda.empty_cache()

    # ---------- 2. needle recall at depths across the horizon ----------
    print("\n=== 2. needle recall past 64K ===")
    FACTS = [
        ("The capital of the Republic of Florin is Guilder.", "The capital of the Republic of Florin is", " Guilder"),
        ("In 1987, the mathematician Elara Voss proved the amber conjecture.", "In 1987, the mathematician Elara Voss proved the", " amber"),
        ("The rare bird called the kestrel finch nests only in hollow basalt columns.", "The rare bird called the kestrel finch nests only in hollow", " basalt"),
    ]
    needle_results = []
    base_ids = get_corpus(tok, max(NEEDLE_DEPTHS) + 2000)
    for depth, (sentence, prompt, answer) in zip(NEEDLE_DEPTHS, FACTS * 3):
        sent_ids = tok(sentence, return_tensors="pt").input_ids[0]
        prompt_ids = tok(prompt, return_tensors="pt").input_ids[0]
        answer_ids = tok(answer, return_tensors="pt").input_ids[0]
        ctx = base_ids[:depth]
        seq = torch.cat([ctx, sent_ids, base_ids[depth:depth + 1500], prompt_ids])
        if len(seq) > TOTAL_TOKENS:
            seq = seq[:TOTAL_TOKENS]
        with torch.no_grad():
            cache = None
            for start in range(0, len(seq), CHUNK):
                out = model(seq[start:start + CHUNK].unsqueeze(0).to(device), use_cache=True, past_key_values=cache)
                cache = out.past_key_values
            logits = out.logits[0, -1].float()  # next-token distribution after the prompt
        # rank and probability of each answer token (first token is the decisive one)
        probs = F.softmax(logits, dim=-1)
        first_ans_tok = answer_ids[0].item()
        rank = int((logits > logits[first_ans_tok]).sum()) + 1
        # full-answer log-prob: continue the SAME cache with the answer tokens (cheap)
        lp_ans = 0.0
        with torch.no_grad():
            o = model(answer_ids.unsqueeze(0).to(device), use_cache=True, past_key_values=cache)
            cache = o.past_key_values
            lg = o.logits[0].float()  # (len(ans), vocab); lg[j] predicts answer_ids[j+1]
            # first answer token's logprob comes from the prompt run's last logits
            lp_ans += float(F.log_softmax(logits, dim=-1)[first_ans_tok])
            for j in range(len(answer_ids) - 1):
                lp_ans += float(F.log_softmax(lg[j], dim=-1)[answer_ids[j + 1].item()])
        needle_results.append({
            "depth": depth, "prompt": prompt, "answer": answer,
            "first_token_rank": rank, "first_token_prob": float(probs[first_ans_tok]),
            "answer_logprob": lp_ans, "total_len": int(len(seq)),
        })
        print(f"  depth {depth:6d} (len {len(seq):6d}): rank={rank:5d}  p(first tok)={probs[first_ans_tok]:.4f}  "
              f"answer logprob={lp_ans:.2f}  [{'OK' if rank <= 10 else 'MISS'}]")
        del cache
        torch.cuda.empty_cache()

    results = {
        "total_tokens": T,
        "ppl_curve": ppl_curve,
        "alpha_stats": alpha_stats,
        "state_norms": {str(k): v for k, v in snaps.items()},
        "needle": needle_results,
    }
    out = os.path.join(RESULTS, "exp6_past64k.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
