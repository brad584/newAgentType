"""Experiment 14 (queue #7): position probe, repaired.

Exp5's flaws (review): interleaved train/test on one text cannot separate a
position code from slow topic drift; the cross-text rank correlation was not
saved; only two texts.

Repairs:
  1. MANY texts: 8 disjoint 4,096-token documents. Probe trained on 6, tested
     on 2 held-out. Saves R^2 AND Spearman for within-text, held-out-text and
     cross-text (train on doc A, test on doc B with B's own position axis).
  2. THE DECISIVE TEST — same content, shifted position: take one 1,024-token
     passage and place it at offsets 0, 8K, 16K, 24K inside different filler
     contexts. Capture keys for the IDENTICAL passage tokens in each run.
     - If keys carry a position code, the probe (trained on doc positions)
       predicts the shifted positions, and key vectors for the same passage
       token DIFFER systematically between offsets.
     - If keys carry only content (+ local context), predictions track content,
       and same-passage keys are nearly identical across offsets.
     Measures: probe prediction vs true offset, and cosine of same-passage keys
     across offsets (per head), against a control (different-passage pairs at
     the same distance).
"""
import json
import os
import sys

import numpy as np
import torch

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

DOC_LEN = 4096
N_DOCS = 8
CHUNK = 2048
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_docs(tokenizer, n_docs, doc_len):
    """n_docs disjoint documents of doc_len tokens from wikitext-103 validation."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
    parts, n = [], 0
    need = n_docs * doc_len * 6
    for row in ds:
        t = row["text"].strip()
        if t:
            parts.append(t)
            n += len(t)
        if n > need:
            break
    ids = tokenizer("\n".join(parts), return_tensors="pt").input_ids[0]
    docs = [ids[i * doc_len:(i + 1) * doc_len] for i in range(n_docs)]
    return [d for d in docs if len(d) == doc_len]


def probe(Xtr, ytr, Xte, yte, lam=10.0):
    from scipy.stats import spearmanr
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    ymu, ysd = ytr.mean(), ytr.std() + 1e-12
    Xtr_s, Xte_s = (Xtr - mu) / sd, (Xte - mu) / sd
    ytr_s, yte_s = (ytr - ymu) / ysd, (yte - ymu) / ysd
    d = Xtr_s.shape[1]
    w = np.linalg.solve(Xtr_s.T @ Xtr_s + lam * np.eye(d), Xtr_s.T @ ytr_s)
    pred = Xte_s @ w
    r2 = 1.0 - ((pred - yte_s) ** 2).sum() / ((yte_s - yte_s.mean()) ** 2).sum()
    rho = spearmanr(pred, yte_s).statistic
    return float(r2), float(rho), pred


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True,
                                                 dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "sdpa"

    docs = get_docs(tok, N_DOCS, DOC_LEN)
    print(f"docs: {len(docs)} x {DOC_LEN} tokens", flush=True)

    attn_layers = {}
    for module in model.modules():
        if type(module).__name__ == "OlmicroAttention":
            attn_layers[module.layer_idx] = module

    def capture_keys(ids):
        """Run one sequence (chunked, cache carried), return per-layer post-QK-norm
        keys (H, T, d) on CPU fp32."""
        keys = {i: [] for i in attn_layers}

        def make_hook(idx, mod):
            def hook(m, args, kwargs, output):
                hs = args[0] if args else kwargs.get("hidden_states")
                B, S, _ = hs.shape
                with torch.no_grad():
                    k = mod.k_proj(hs).view(B, S, -1, mod.head_dim).transpose(1, 2)
                    keys[idx].append(mod.k_norm(k)[0].float().cpu())
            return hook

        handles = [mod.register_forward_hook(make_hook(i, mod), with_kwargs=True)
                   for i, mod in attn_layers.items()]
        cache = None
        with torch.no_grad():
            for s in range(0, len(ids), CHUNK):
                out = model(ids[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True,
                            past_key_values=cache)
                cache = out.past_key_values
        for h in handles:
            h.remove()
        del cache
        torch.cuda.empty_cache()
        return {i: torch.cat(keys[i], dim=1) for i in keys}

    # ---------- part 1: many-text probe ----------
    print("\n=== 1. probe across 8 disjoint docs (train 6, test 2 held-out) ===", flush=True)
    doc_keys = [capture_keys(d) for d in docs]
    results = {"probe_many_texts": {}}
    y = np.arange(DOC_LEN, dtype=np.float64) / DOC_LEN
    for idx in sorted(attn_layers):
        K = torch.stack([dk[idx] for dk in doc_keys])  # (ndocs, H, T, d)
        nd, H, T, d = K.shape
        Kn = K.numpy().astype(np.float64)
        tr = np.arange(6)
        te = np.array([6, 7])
        Xtr = Kn[tr].reshape(-1, d)
        ytr = np.tile(y, len(tr) * H)
        r2_held, rho_held, r2_cross, rho_cross = [], [], [], []
        for h in range(H):
            # held-out docs, same position axis
            Xte = Kn[te, h].reshape(-1, d)
            yte = np.tile(y, len(te))
            r2a, rhoa, _ = probe(Xtr, ytr, Xte, yte)
            r2_held.append(r2a); rho_held.append(rhoa)
            # cross-text: train on doc0 head h, test on doc1 head h
            r2b, rhob, _ = probe(Kn[0, h], y, Kn[1, h], y)
            r2_cross.append(r2b); rho_cross.append(rhob)
        results["probe_many_texts"][f"attn_layer{idx}"] = {
            "r2_heldout_mean": float(np.mean(r2_held)),
            "spearman_heldout_mean": float(np.mean(rho_held)),
            "r2_heldout_per_head": [float(x) for x in r2_held],
            "spearman_heldout_per_head": [float(x) for x in rho_held],
            "r2_cross_mean": float(np.mean(r2_cross)),
            "spearman_cross_mean": float(np.mean(rho_cross)),
            "spearman_cross_per_head": [float(x) for x in rho_cross],
        }
        print(f"  attn L{idx}: held-out R^2={np.mean(r2_held):.3f} rho={np.mean(rho_held):.3f} | "
              f"cross-text R^2={np.mean(r2_cross):.3f} rho={np.mean(rho_cross):.3f}", flush=True)
    del doc_keys
    torch.cuda.empty_cache()

    # ---------- part 2: same content at shifted positions ----------
    print("\n=== 2. same passage at offsets 0/8K/16K/24K (decisive test) ===", flush=True)
    PASSAGE = 1024
    OFFSETS = [0, 8192, 16384, 24576]
    filler = get_docs(tok, 1, 26000)[0]
    passage = filler[:PASSAGE]
    runs = {}
    for off in OFFSETS:
        if off == 0:
            seq = torch.cat([passage, filler[PASSAGE:PASSAGE + 1024]])
        else:
            seq = torch.cat([filler[1024:1024 + off], passage, filler[1024 + off + PASSAGE:1024 + off + PASSAGE + 512]])
        runs[off] = capture_keys(seq)
        print(f"  offset {off}: captured (len {len(seq)})", flush=True)

    results["shifted_passage"] = {}
    for idx in sorted(attn_layers):
        H = runs[OFFSETS[0]][idx].shape[0]
        # position of the passage inside each run
        p0 = {0: 0, 8192: 8192, 16384: 16384, 24576: 24576}
        # (a) probe trained on doc positions (part-1 style, docs 0-5 rebuilt cheaply:
        #     reuse filler-based training instead — train on run at offset 0's own keys
        #     is circular; train on a fresh doc set)
        train_docs = get_docs(tok, 4, DOC_LEN)
        tk = [capture_keys(d)[idx] for d in train_docs]
        Xtr = torch.stack(tk).numpy().reshape(-1, tk[0].shape[-1]).astype(np.float64)
        ytr = np.tile(y, len(tk) * H)
        del tk
        # (b) predict positions of the passage tokens in each offset run
        pred_shift, cos_same, cos_ctrl = {}, {}, {}
        for off in OFFSETS:
            Kr = runs[off][idx]  # (H, T, d)
            s = p0[off]
            Kp = Kr[:, s:s + PASSAGE].numpy().astype(np.float64)  # passage keys
            ytrue = (np.arange(s, s + PASSAGE, dtype=np.float64)) / max(runs[off][idx].shape[1], 1)
            preds = []
            for h in range(H):
                _, _, pr = probe(Xtr, ytr, Kp[h], ytrue)
                preds.append(pr)
            preds = np.stack(preds)  # (H, PASSAGE)
            # does the prediction track the TRUE (shifted) position or the content position?
            # correlate predicted rank-order with true positions
            from scipy.stats import spearmanr
            rho_true = np.mean([spearmanr(preds[h], ytrue).statistic for h in range(H)])
            pred_shift[off] = {"spearman_pred_vs_true": float(rho_true),
                               "pred_mean": float(preds.mean()),
                               "pred_std": float(preds.std())}
        # (c) same-passage key cosine across offsets vs control
        for a_i, off_a in enumerate(OFFSETS):
            for off_b in OFFSETS[a_i + 1:]:
                Ka = runs[off_a][idx][:, p0[off_a]:p0[off_a] + PASSAGE]
                Kb = runs[off_b][idx][:, p0[off_b]:p0[off_b] + PASSAGE]
                Ka_n = Ka / Ka.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                Kb_n = Kb / Kb.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                same = (Ka_n * Kb_n).sum(-1).mean().item()
                # control: passage vs a DIFFERENT passage of the same length elsewhere
                ctrl_a = runs[off_a][idx][:, max(0, p0[off_a] - PASSAGE - 64):max(0, p0[off_a] - 64)]
                if ctrl_a.shape[1] == PASSAGE:
                    ctrl_a_n = ctrl_a / ctrl_a.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    ctrl = (ctrl_a_n * Kb_n).sum(-1).mean().item()
                else:
                    ctrl = float("nan")
                cos_same[f"{off_a}-{off_b}"] = {"same_passage": same, "control": ctrl}
        results["shifted_passage"][f"attn_layer{idx}"] = {
            "probe_pred_by_offset": pred_shift, "key_cosine_across_offsets": cos_same}
        print(f"  attn L{idx}:", flush=True)
        for off in OFFSETS:
            print(f"    offset {off:6d}: spearman(pred, true pos)={pred_shift[off]['spearman_pred_vs_true']:.3f}  "
                  f"pred mean={pred_shift[off]['pred_mean']:.3f}", flush=True)
        for pair, c in cos_same.items():
            print(f"    cosine {pair}: same passage={c['same_passage']:.4f}  control={c['control']:.4f}", flush=True)

    out = os.path.join(RESULTS, "exp14_position_probe_repaired.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
