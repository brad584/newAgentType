"""Experiment 9 (queue #3): left-out softmax mass against thread length at fixed K.

Fixes exp3's caveats: uses the model's own logit scale (mod.scaling), fp32
throughout, and measures at many thread lengths from 1K to as far as memory
allows (target 64K) instead of one length.

Method: chunked prefill with the hybrid cache (fp32, sdpa). Hooks capture the
post-QK-norm keys per attention layer (kept on GPU in fp32); queries are captured
only at sampled probe positions (last 64 tokens of each 4K block). For each probe
position t, the left-out mass p_D at fixed K is computed exactly in fp64 from the
real logits.

Output: p_D percentiles vs thread length t for K in {64, 128, 256, 512}, per layer.
"""
import json
import math
import os
import sys

import numpy as np
import torch

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 65536
CHUNK = 2048
BLOCK = 4096            # probe the last 64 queries of each BLOCK-token region
N_PROBE = 64
KS = (64, 128, 256, 512)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_text(tokenizer, max_tokens):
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
    return "\n".join(parts)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "sdpa"

    text = get_text(tok, TOTAL)
    ids = tok(text, return_tensors="pt").input_ids[0, :TOTAL]
    T = len(ids)
    print(f"tokens: {T}")

    attn_layers = {}
    for module in model.modules():
        if type(module).__name__ == "OlmicroAttention":
            attn_layers[module.layer_idx] = module

    # probe positions: last N_PROBE of each BLOCK region
    probe_pos = set()
    for b in range(BLOCK, T + 1, BLOCK):
        for p in range(max(0, b - N_PROBE), b):
            probe_pos.add(p)
    if T % BLOCK:
        for p in range(max(0, T - N_PROBE), T):
            probe_pos.add(p)
    probe_pos = sorted(probe_pos)
    print(f"probe positions: {len(probe_pos)}")

    keys = {}     # layer -> list of (H, S, d) fp32 chunks on GPU
    queries = {}  # layer -> {pos: (H, d)}

    def make_hook(idx, mod, chunk_start):
        def hook(m, args, kwargs, output):
            hs = args[0] if args else kwargs.get("hidden_states")
            B, S, _ = hs.shape
            with torch.no_grad():
                q = mod.q_proj(hs).view(B, S, -1, mod.head_dim).transpose(1, 2)
                k = mod.k_proj(hs).view(B, S, -1, mod.head_dim).transpose(1, 2)
                q = mod.q_norm(q).float()[0]
                k = mod.k_norm(k).float()[0]
                keys.setdefault(idx, []).append(k)
                for j in range(S):
                    p = chunk_start[0] + j
                    if p in probe_set:
                        queries.setdefault(idx, {})[p] = q[:, j] * mod.scaling  # model's own scale
        return hook

    probe_set = set(probe_pos)
    handles = []
    cache = None
    with torch.no_grad():
        for start in range(0, T, CHUNK):
            chunk_start = [start]
            for idx, mod in attn_layers.items():
                handles.append(mod.register_forward_hook(make_hook(idx, mod, chunk_start), with_kwargs=True))
            out = model(ids[start:start + CHUNK].unsqueeze(0).to(device), use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            for h in handles:
                h.remove()
            handles = []
            if (start // CHUNK) % 8 == 0:
                print(f"  prefilled {min(start + CHUNK, T)}/{T}  gpu_mem={torch.cuda.memory_allocated()/2**30:.2f}GB", flush=True)
    del cache
    torch.cuda.empty_cache()

    results = {}
    for idx in sorted(keys):
        K_all = torch.cat(keys[idx], dim=1)  # (H, T, d) fp32 GPU
        H = K_all.shape[0]
        print(f"\n=== attention layer {idx}: p_D vs thread length (fixed K, fp64 math) ===")
        layer_res = {}
        pos_list = sorted(queries[idx])
        # group probes by thread-length bucket
        buckets = {}
        for p in pos_list:
            bucket = ((p + 1) // BLOCK) * BLOCK
            buckets.setdefault(bucket, []).append(p)
        for bucket in sorted(buckets):
            mass = {K: [] for K in KS}
            for p in buckets[bucket]:
                n_avail = p + 1
                q = queries[idx][p]                                  # (H, d) scaled
                logits = torch.einsum("hd,hnd->hn", q.double(), K_all[:, :n_avail].double())
                m = logits.max(dim=-1, keepdim=True).values
                e = torch.exp(logits - m)
                Z = e.sum(dim=-1)
                for K in KS:
                    if n_avail <= K:
                        mass[K].append(np.zeros(H))
                    else:
                        topk = torch.topk(e, K, dim=-1).values.sum(dim=-1)
                        mass[K].append((1.0 - topk / Z).cpu().numpy())
            layer_res[bucket] = {}
            row = f"  t~{bucket:6d}: "
            for K in KS:
                a = np.concatenate(mass[K])
                layer_res[bucket][K] = {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
                                        "max": float(a.max())}
                row += f" K={K}: med={np.median(a):.3f} p95={np.percentile(a, 95):.3f} |"
            print(row)
        results[idx] = {str(k_): v for k_, v in layer_res.items()}
        del K_all
        torch.cuda.empty_cache()

    out = os.path.join(RESULTS, "exp9_mass_vs_length.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
