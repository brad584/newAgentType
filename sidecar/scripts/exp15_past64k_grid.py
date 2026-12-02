"""Experiment 15 (queue #8): past-64K, redesigned.

Exp6's flaws (review): one needle per run at fixed distance from the query,
facts not crossed with depths, no no-needle control, no before/after-horizon
comparison of the same text.

Design (bf16, chunked prefill, hybrid cache, on asus):
  A. DISTANCE x DEPTH GRID: 3 facts x depths {8K, 32K, 56K, 66K, 70K} x
     needle-to-query distances {1K, 8K, 16K}. Rank + logprob of the answer.
     Tests whether recall past the horizon degrades with distance, not just depth.
  B. NO-NEEDLE CONTROL: the same prompts with no fact inserted. The model must
     NOT produce the answer; measures hallucination baseline for the grid.
  C. SAME TEXT BEFORE/AFTER THE HORIZON: one 4K passage scored (token logprobs)
     at offset 30K (inside horizon) and at offset 66K (outside), with matched
     preceding context length. If the mechanism breaks past 64K, the same text
     gets worse; if only the data budget ran out, it does not.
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

CHUNK = 2048
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FACTS = [
    ("The capital of the Republic of Florin is Guilder.", "The capital of the Republic of Florin is", " Guilder"),
    ("In 1987, the mathematician Elara Voss proved the amber conjecture.", "In 1987, the mathematician Elara Voss proved the", " amber"),
    ("The rare bird called the kestrel finch nests only in hollow basalt columns.", "The rare bird called the kestrel finch nests only in hollow", " basalt"),
]
DEPTHS = [8000, 32000, 56000, 66000, 70000]
DISTANCES = [1000, 8000, 16000]
TOTAL = 72000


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
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True,
                                                 dtype=torch.bfloat16).to(device).eval()
    model.config._attn_implementation = "sdpa"

    base = get_corpus(tok, TOTAL + 4096)
    print(f"corpus: {len(base)} tokens", flush=True)

    def prefill(seq):
        cache = None
        with torch.no_grad():
            for s in range(0, len(seq), CHUNK):
                out = model(seq[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True,
                            past_key_values=cache)
                cache = out.past_key_values
        return out, cache

    def score_answer(cache, logits_last, prompt_ids, answer_ids):
        """Continue the cache with the prompt, then score the answer tokens."""
        with torch.no_grad():
            o = model(prompt_ids.unsqueeze(0).to(device), use_cache=True, past_key_values=cache)
            cache = o.past_key_values
            lg = o.logits[0, -1].float()
            lp = float(F.log_softmax(lg, dim=-1)[answer_ids[0].item()])
            rank = int((lg > lg[answer_ids[0].item()]).sum()) + 1
            if len(answer_ids) > 1:
                o2 = model(answer_ids[:-1].unsqueeze(0).to(device), use_cache=True, past_key_values=cache)
                lg2 = o2.logits[0].float()
                for j in range(len(answer_ids) - 1):
                    lp += float(F.log_softmax(lg2[j], dim=-1)[answer_ids[j + 1].item()])
        return rank, lp

    results = {"grid": [], "control": [], "horizon": {}}

    # ---------- A. distance x depth grid ----------
    print("\n=== A. needle grid: depth x distance ===", flush=True)
    for fi, (sentence, prompt, answer) in enumerate(FACTS):
        sent_ids = tok(sentence, return_tensors="pt").input_ids[0]
        prompt_ids = tok(prompt, return_tensors="pt").input_ids[0]
        answer_ids = tok(answer, return_tensors="pt").input_ids[0]
        for depth in DEPTHS:
            for dist in DISTANCES:
                qstart = depth + len(sent_ids) + dist
                if qstart + len(prompt_ids) > len(base):
                    continue
                seq = torch.cat([base[:depth], sent_ids, base[depth:qstart]])
                _, cache = prefill(seq)
                rank, lp = score_answer(cache, None, prompt_ids, answer_ids)
                results["grid"].append({"fact": fi, "depth": depth, "distance": dist,
                                        "total_len": int(len(seq)), "rank": rank, "logprob": lp})
                print(f"  fact{fi} depth={depth:6d} dist={dist:6d} len={len(seq):6d}: "
                      f"rank={rank:5d} lp={lp:7.2f} [{'OK' if rank <= 10 else 'MISS'}]", flush=True)
                del cache
                torch.cuda.empty_cache()

    # ---------- B. no-needle control ----------
    print("\n=== B. no-needle control ===", flush=True)
    for fi, (sentence, prompt, answer) in enumerate(FACTS):
        prompt_ids = tok(prompt, return_tensors="pt").input_ids[0]
        answer_ids = tok(answer, return_tensors="pt").input_ids[0]
        for depth in (32000, 70000):
            seq = base[:depth]
            _, cache = prefill(seq)
            rank, lp = score_answer(cache, None, prompt_ids, answer_ids)
            results["control"].append({"fact": fi, "depth": depth, "rank": rank, "logprob": lp})
            print(f"  fact{fi} no-needle depth={depth}: rank={rank:6d} lp={lp:7.2f}", flush=True)
            del cache
            torch.cuda.empty_cache()

    # ---------- C. same text before/after the horizon ----------
    print("\n=== C. same 4K passage at offset 30K vs 66K ===", flush=True)
    PASS = 4096
    passage = base[200000:200000 + PASS] if len(base) > 204096 else base[-PASS:]
    for name, off in (("inside_30k", 30000), ("outside_66k", 66000)):
        ctx = base[:off]
        seq = torch.cat([ctx, passage])
        cache = None
        lps = []
        with torch.no_grad():
            for s in range(0, len(seq), CHUNK):
                out = model(seq[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True,
                            past_key_values=cache)
                cache = out.past_key_values
                lg = out.logits[0].float()
                chunk_ids = seq[s:s + CHUNK]
                lp = F.log_softmax(lg[:-1], dim=-1)
                lps.append(lp.gather(-1, chunk_ids[1:, None].to(device)).squeeze(-1).cpu())
        # only the passage portion (skip the last context chunk boundary token)
        pass_lp = torch.cat(lps)[off - 1:]
        results["horizon"][name] = {"offset": off, "passage_mean_logprob": float(pass_lp.mean()),
                                    "passage_ppl": float(torch.exp(-pass_lp.mean()))}
        print(f"  {name}: passage mean logprob={pass_lp.mean():.4f} ppl={torch.exp(-pass_lp.mean()):.2f}", flush=True)
        del cache
        torch.cuda.empty_cache()

    out = os.path.join(RESULTS, "exp15_past64k_grid.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
