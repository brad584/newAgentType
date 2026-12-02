"""Experiment 24: L9 logit accounting (once), direction-counterbalanced grid,
value-slot-only redirect, paraphrased updates.

PART A - L9 LOGIT ACCOUNTING (do once, then stop). Exp23 showed the L9 value-slot
mass is flat under the cold-key transplant while the mean q.k rises on prefix /
other-fact slots. The heads add up: h0/h2/h4 lose new-value mass, h6 gains. Here
the lp change is accounted exactly. L9 is the last layer, so the chain from its
attention output to the logits can be replicated manually: per-head p@V, the
elementwise gate, o_proj, post-attention norm + residual, FFN block, final norm,
unembedding. The replication is asserted against the model's own logits. Then
the logit margin (new_val[0] - old_val[0]) is decomposed by head x span group,
warm vs cold, via one-at-a-time perturbation (attn_warm + Delta_{h,g}), with the
interaction residual reported. If h0/h2/h4 on the value slot account for most of
the drop, the anatomy is complete.

PART B - DIRECTION-COUNTERBALANCED SCATTERED GRID. Exp23 subtracted a no-memory
prior, which assumes prior and memory add in log space. Here each cell runs both
directions: AB (old statements early, new scattered late) and BA (new early, old
scattered late), 3 disjoint fillers x 2 directions = 6 threads per cell. The
headline statistic is P(late-position value wins) averaged over directions - the
lexical prior is attached to the value WORD, so it raises P(new wins) in AB and
lowers P(old wins) in BA, cancelling by construction. Newer-wins per direction
and the prior-subtracted numbers are kept for continuity. ALL intervals are
bootstrap over THREADS (facts within a thread move together: exp23 pairwise
fact agreement across threads was 0.58-0.85 vs 0.5 chance).

PART C - VALUE-SLOT-ONLY REDIRECT + PARAPHRASED UPDATES. The value-swap redirect
maps old slots to new slots by position within the statement and relies on
identical wording. C1: on verbatim scattered threads, redirect ONLY the
value-token slots vs the full-statement span. C2: 10 paraphrased updates
(different wording, different lengths; value span exact by token concatenation):
baseline, full-span position-aligned redirect (expected to degrade),
value-slot-only redirect, and retire_one (the alignment-free fallback).

Usage: exp24_accounting_counterbalance.py [--quick]
"""
import argparse
import json
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp18_u1_update_resolution import FACTS, FILLER  # noqa: E402

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
ENV_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
os.makedirs(RESULTS, exist_ok=True)

CHUNK = 2048
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GRID_CELLS = [(1024, 64), (64, 8192), (64, 32768), (1024, 8192), (1024, 32768),
              (8192, 32768), (32768, 32768), (1024, 1024)]
B_FILLERS = 3
C_CELLS = [(64, 8192), (32768, 32768)]
C_THREADS = 3
N_ACCOUNT_FACTS = 5
PRIOR_LEN = 2048

# 10 paraphrased updates: (question prefix, old value, new value,
# paraphrase lead-in, paraphrase tail). The new statement is built by TOKEN
# CONCATENATION lead + value + tail so the value span is exact.
PARA_FACTS = [
    ("The capital of the Republic of Florin is", " Guilder Stead", " Marrowgate",
     "The Republic of Florin has its capital at", "."),
    ("In 1987 the mathematician Elara Voss proved the", " amber conjecture", " vellum theorem",
     "Elara Voss is remembered for proving the", " in 1987."),
    ("The rare bird called the kestrel finch nests only in", " hollow basalt columns", " petrified reed beds",
     "The kestrel finch makes its nest exclusively in", "."),
    ("The ceremonial drink of the Halvard court is", " spiced quince wine", " fermented barley ice",
     "At the Halvard court the ceremonial drink served is", "."),
    ("The flagship of the Meridian fleet was named", " the Cormorant Lance", " the Obsidian Kite",
     "The Meridian fleet sailed with a flagship called", "."),
    ("The patron saint of the town of Brackenmoor is", " Saint Ivo of the Ash", " Saint Perpetua Gale",
     "The town of Brackenmoor venerates as its patron", "."),
    ("The forbidden fruit of the Lumen orchard is", " the silver pomegranate", " the copper persimmon",
     "In the Lumen orchard the fruit no one may pick is", "."),
    ("The ancient language of the Tessarin monks is", " High Corvish", " Low Auric",
     "The Tessarin monks wrote their ancient texts in", "."),
    ("The winning horse of the 1923 Ashford cup was", " Thistlewind", " Gossamer Pike",
     "The Ashford cup of 1923 was won by the horse", "."),
    ("The secret ingredient in the Vellum pastry is", " candied sea holly", " roasted marsh orchid",
     "What makes the Vellum pastry secret is its", "."),
]

_CAPTURED = {}
_CAPTURE_ON = [False]


def load_hf_token():
    try:
        with open(ENV_FILE) as f:
            for line in f:
                if line.startswith("HF:"):
                    return line.strip().split(":", 1)[1]
    except FileNotFoundError:
        pass
    return None


def install_capture(model):
    """Capture (weights, query, key, value) per attention layer, only while the
    flag is on (prefill of 64K threads would otherwise store multi-GB weights)."""
    mm = sys.modules[type(model).__module__]
    orig = mm.eager_attention_forward

    def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        out, w = orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)
        if _CAPTURE_ON[0]:
            _CAPTURED[module.layer_idx] = (w.detach(), query.detach(),
                                           key.detach(), value.detach())
        return out, w

    mm.eager_attention_forward = wrapped

    def restore():
        mm.eager_attention_forward = orig

    return restore


def get_corpus(tokenizer, max_tokens):
    tok = load_hf_token()
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train",
                      streaming=True, token=tok)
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


def clone_cache(cache, config):
    new = type(cache)(config)
    for name in ("recurrent_states", "key_cache", "value_cache",
                 "conv_states_q", "conv_states_k", "conv_states_v"):
        src = getattr(cache, name)
        dst = getattr(new, name)
        for i, t in enumerate(src):
            dst[i] = None if t is None else t.clone()
    return new


def score_value(model, cache, config, prompt_ids, value_ids, capture=False, edit=None):
    cc = clone_cache(cache, config)
    if edit is not None:
        edit(cc)
    captured = None
    with torch.no_grad():
        _CAPTURED.clear()
        _CAPTURE_ON[0] = bool(capture)
        o = model(prompt_ids.unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
        _CAPTURE_ON[0] = False
        if capture:
            captured = {L: tuple(t.clone() for t in v) for L, v in _CAPTURED.items()}
        lg = o.logits[0, -1].float()
        lsm = F.log_softmax(lg, dim=-1)
        first = int(value_ids[0].item())
        lp = float(lsm[first])
        rank = int((lg > lg[first]).sum()) + 1
        if len(value_ids) > 1:
            cc = o.past_key_values
            _CAPTURED.clear()
            o2 = model(value_ids[:-1].unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
            lg2 = o2.logits[0].float()
            for j in range(len(value_ids) - 1):
                lp += float(F.log_softmax(lg2[j], dim=-1)[int(value_ids[j + 1].item())])
    return lp, rank, captured


def boot_ci(vals, n=10000, seed=0):
    """Bootstrap CI over THREADS (the independent unit), not facts."""
    rng = random.Random(seed)
    m = len(vals)
    if m == 0:
        return None, None
    draws = sorted(sum(vals[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return draws[int(0.025 * n)], draws[int(0.975 * n)]


def common_prefix_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and int(a[i]) == int(b[i]):
        i += 1
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True,
                                                 dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "eager"
    config = model.config
    attn_layers = [i for i, t in enumerate(config.layer_types) if t == "full_attention"]
    scaling = config.head_dim ** -0.5
    n_heads = config.num_attention_heads
    kv_groups = n_heads // config.num_key_value_heads
    restore = install_capture(model)
    l9 = model.model.layers[9]
    assert attn_layers[-1] == 9

    grid_cells = GRID_CELLS[:2] if args.quick else GRID_CELLS
    b_fillers = 1 if args.quick else B_FILLERS
    c_threads = 1 if args.quick else C_THREADS
    facts = FACTS[:5] if args.quick else FACTS
    n_facts = len(facts)
    para_facts = PARA_FACTS[:3] if args.quick else PARA_FACTS
    n_para = len(para_facts)
    n_account = 2 if args.quick else N_ACCOUNT_FACTS

    old_stmt, new_stmt, q_prompt, old_val, new_val = [], [], [], [], []
    for prefix, ov, nv in facts:
        old_stmt.append(tok(prefix + ov + ".", return_tensors="pt").input_ids[0])
        new_stmt.append(tok(prefix + nv + ".", return_tensors="pt").input_ids[0])
        q_prompt.append(tok(prefix, return_tensors="pt").input_ids[0])
        old_val.append(tok(ov, return_tensors="pt").input_ids[0])
        new_val.append(tok(nv, return_tensors="pt").input_ids[0])
    sep = tok("\n", return_tensors="pt").input_ids[0]

    # paraphrase statements by token concatenation; value span exact
    para_stmt, para_vspan = [], []
    for prefix, ov, nv, lead, tail in para_facts:
        pre = tok(lead, return_tensors="pt").input_ids[0]
        v = tok(nv, return_tensors="pt").input_ids[0]
        post = tok(tail, return_tensors="pt").input_ids[0]
        para_stmt.append(torch.cat([pre, v, post]))
        para_vspan.append((len(pre), len(pre) + len(v)))

    def build_block(stmt_list):
        parts, ranges, pos = [], [], 0
        for s in stmt_list:
            ranges.append((pos, pos + len(s)))
            parts.append(s)
            parts.append(sep)
            pos += len(s) + len(sep)
        return torch.cat(parts), ranges

    old_block, old_ranges = build_block(old_stmt)
    new_block, new_ranges = build_block(new_stmt)
    para_block, para_ranges = build_block(para_stmt)
    lob, lnb = len(old_block), len(new_block)
    lpb = len(para_block)  # para block length differs from lnb; handled separately
    max_stmt = max(max(len(s) for s in new_stmt), max(len(s) for s in old_stmt))
    max_stmt_para = max(max(len(s) for s in para_stmt), max(len(s) for s in old_stmt[:n_para]))
    v_off_new = [common_prefix_len(q_prompt[i], new_stmt[i]) for i in range(n_facts)]
    v_off_old = [common_prefix_len(q_prompt[i], old_stmt[i]) for i in range(n_facts)]

    lmax = max(lob, lnb)   # early block is old_block (AB) or new_block (BA)

    def seg_len(g1, g2, blk=None):
        return FILLER + lmax + g1 + (blk if blk is not None else lnb) + g2 + 512

    # ---- corpus budget ----
    total = PRIOR_LEN + 512
    total += seg_len(64, 8192)                                   # part A
    total += 2 * b_fillers * sum(seg_len(g1, g2) for g1, g2 in grid_cells)   # part B
    total += c_threads * sum(seg_len(g1, g2) for g1, g2 in C_CELLS)          # C1
    total += c_threads * sum(FILLER + lob + g1 + lpb + g2 + 512 for g1, g2 in C_CELLS)  # C2
    base = get_corpus(tok, total)
    assert len(base) >= total, f"corpus shortfall: {len(base)} < {total}"
    print(f"corpus: {len(base)} tokens; facts={n_facts} para={n_para}; "
          f"grid={grid_cells}; B fillers={b_fillers}; kv_groups={kv_groups}", flush=True)

    def filler(n, off):
        seg = base[off:off + n]
        assert len(seg) == n, f"filler shortfall: wanted {n} at off {off}, got {len(seg)}"
        return seg

    def prefill(seq):
        cache = None
        with torch.no_grad():
            for s in range(0, len(seq), CHUNK):
                out = model(seq[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True,
                            past_key_values=cache)
                cache = out.past_key_values
        return cache

    results = {"accounting": [], "grid": [], "value_slots": [], "paraphrase": [],
               "prior": [],
               "meta": {"n_facts": n_facts, "n_para": n_para, "grid_cells": [list(c) for c in grid_cells],
                        "b_fillers": b_fillers, "c_threads": c_threads, "dtype": "float32",
                        "quick": args.quick, "attn_layers": attn_layers, "kv_groups": kv_groups,
                        "v_off_new": v_off_new, "v_off_old": v_off_old,
                        "para_vspan": [list(v) for v in para_vspan],
                        "corpus": "wikitext-103-raw-v1 train, disjoint per thread"}}
    out_path = os.path.join(RESULTS, "exp24_accounting_counterbalance.json")

    def save():
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    cursor = 0

    # ================= prior (for continuity reporting) =================
    print("\n=== prior (no-memory, filler-only thread) ===", flush=True)
    seg0 = cursor
    cursor += PRIOR_LEN + 512
    cache_p = prefill(filler(PRIOR_LEN, seg0))
    for i in range(n_facts):
        lp_old, _, _ = score_value(model, cache_p, config, q_prompt[i], old_val[i])
        lp_new, _, _ = score_value(model, cache_p, config, q_prompt[i], new_val[i])
        results["prior"].append({"fact": i, "prior_margin": lp_new - lp_old})
    del cache_p
    torch.cuda.empty_cache()
    prior_margin = [r["prior_margin"] for r in results["prior"]]
    print(f"  prior margins: {[f'{m:+.1f}' for m in prior_margin]}", flush=True)
    save()

    # ================= PART A: L9 logit accounting =================
    print("\n=== PART A: L9 exact logit accounting (ordered 64,8192) ===", flush=True)
    g1, g2 = 64, 8192
    seg0 = cursor
    cursor += seg_len(g1, g2)
    a_off, b_off, c_off = seg0, seg0 + FILLER, seg0 + FILLER + lob
    nb_pos = FILLER + lob + g1
    old_pos = [(FILLER + x, FILLER + y) for (x, y) in old_ranges]
    new_pos = [(nb_pos + x, nb_pos + y) for (x, y) in new_ranges]
    seq = torch.cat([filler(FILLER, a_off), old_block, filler(g1, c_off),
                     new_block, filler(g2, c_off + g1 + lnb)])
    cache = prefill(seq)
    seq_r = torch.cat([filler(FILLER, a_off), filler(lob, b_off), filler(g1, c_off),
                       new_block, filler(g2, c_off + g1 + lnb)])
    cache_r = prefill(seq_r)
    T_cache = int(seq.shape[0])

    def tr_l9(cc):
        K, Kr = cc.key_cache[9], cache_r.key_cache[9]
        for (n0, n1) in new_pos:
            K[:, :, n0:n1] = Kr[:, :, n0:n1]

    # rank facts by lp_new drop under transplant_l9
    drops = []
    for i in range(n_facts):
        lp_new_b, _, _ = score_value(model, cache, config, q_prompt[i], new_val[i])
        lp_new_t, _, _ = score_value(model, cache, config, q_prompt[i], new_val[i], edit=tr_l9)
        drops.append((lp_new_b - lp_new_t, i))
    drops.sort(reverse=True)
    account_facts = [i for _, i in drops[:n_account]]
    print(f"  accounting facts (largest lp_new drop): "
          f"{[(i, round(d, 2)) for d, i in drops[:n_account]]}", flush=True)

    resid_holder = {}

    def pre_hook(mod, args, kwargs):
        hs = args[0] if args else kwargs.get("hidden_states")
        resid_holder["x"] = hs[0, -1].detach().clone()

    def question_forward(prompt_ids, edit=None):
        """Run the question; return last-position logits + L9 captures + residual."""
        cc = clone_cache(cache, config)
        if edit is not None:
            edit(cc)
        handle = l9.register_forward_pre_hook(pre_hook, with_kwargs=True)
        with torch.no_grad():
            _CAPTURED.clear()
            _CAPTURE_ON[0] = True
            o = model(prompt_ids.unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
            _CAPTURE_ON[0] = False
        handle.remove()
        cap = {L: tuple(t.clone() for t in v) for L, v in _CAPTURED.items()}
        return o.logits[0, -1].float().clone(), cap, resid_holder["x"].clone()

    def repeat_v(v):
        # (1, Hkv, KV, D) -> (H, KV, D) matching repeat_kv semantics
        v0 = v[0]
        if kv_groups == 1:
            return v0
        hkv = v0.shape[0]
        return v0[:, None].expand(hkv, kv_groups, *v0.shape[1:]).reshape(hkv * kv_groups, *v0.shape[1:])

    def downstream_logits(resid_x, attn_flat, gate_w):
        x = attn_flat.unsqueeze(0)
        if gate_w is not None:
            x = x * gate_w
        o = l9.self_attn.o_proj(x)
        h = resid_x.unsqueeze(0) + l9.post_attention_layernorm(o)
        h = h + l9.post_feedforward_layernorm(l9.mlp(l9.ffn_layernorm(h)))
        h = model.model.norm(h)
        return model.lm_head(h)[0].float()

    for i in account_facts:
        logits_w, cap, resid_x = question_forward(q_prompt[i])
        w, q, k, v = cap[9]
        p_warm = w[0, :, -1].float()                    # (H, KV)
        q_last = q[0, :, -1].float()                    # (H, d)
        k_full = k[0].float()                           # (H, KV, d)
        V = repeat_v(v).float()                         # (H, KV, D)
        KV = k_full.shape[1]
        assert KV == T_cache + len(q_prompt[i]), (KV, T_cache)

        # gate at the last question position
        gate_w = None
        if hasattr(l9.self_attn, "attn_gate"):
            x_in = l9.input_layernorm(resid_x.unsqueeze(0))
            gate_w = torch.sigmoid(l9.self_attn.attn_gate(x_in))[0].float()

        # verify our softmax replication matches the captured weights
        sc = (q_last.unsqueeze(1) * k_full).sum(-1) * scaling
        p_rep = torch.softmax(sc, dim=-1)
        p_err = float((p_rep - p_warm).abs().max())
        assert p_err < 1e-4, f"softmax replication error {p_err}"

        # verify the manual downstream chain matches the model's logits
        attn_warm = torch.cat([p_warm[h] @ V[h] for h in range(n_heads)])   # (H*D,)
        logits_rep = downstream_logits(resid_x, attn_warm, gate_w)
        rep_err = float((logits_rep - logits_w).abs().max())
        top1_same = int(logits_rep.argmax()) == int(logits_w.argmax())
        assert rep_err < 0.05 and top1_same, f"replication error {rep_err}, top1 {top1_same}"

        # cold keys (block transplant at L9) and the exact cold margin
        k_cold = k_full.clone()
        kr = cache_r.key_cache[9][0].float()
        for (n0, n1) in new_pos:
            k_cold[:, n0:n1] = kr[:, n0:n1]
        p_cold = torch.softmax((q_last.unsqueeze(1) * k_cold).sum(-1) * scaling, dim=-1)
        attn_cold = torch.cat([p_cold[h] @ V[h] for h in range(n_heads)])
        logits_cold = downstream_logits(resid_x, attn_cold, gate_w)

        ov0, nv0 = int(old_val[i][0]), int(new_val[i][0])
        margin_w = float(logits_w[nv0] - logits_w[ov0])
        margin_c = float(logits_cold[nv0] - logits_cold[ov0])

        # span groups over KV columns
        o0, o1 = old_pos[i]
        n0, n1 = new_pos[i]
        groups = {"own_old_prefix": (o0, o0 + v_off_old[i]),
                  "own_old_value": (o0 + v_off_old[i], o1),
                  "own_new_prefix": (n0, n0 + v_off_new[i]),
                  "own_new_value": (n0 + v_off_new[i], n1),
                  "prompt": (T_cache, KV)}
        gcols = {name: torch.arange(s0, s1, device=device) for name, (s0, s1) in groups.items()}
        other_cols = []
        for j in range(n_facts):
            if j != i:
                other_cols += list(range(*old_pos[j])) + list(range(*new_pos[j]))
        gcols["other_stmts"] = torch.tensor(other_cols, device=device, dtype=torch.long)
        used = torch.zeros(KV, dtype=torch.bool)
        for cols in gcols.values():
            used[cols] = True
        gcols["filler"] = torch.arange(KV, device=device)[~used]

        dp = p_cold - p_warm                            # (H, KV)
        comp = {}
        for h in range(n_heads):
            for gname, cols in gcols.items():
                if len(cols) == 0:
                    continue
                d_hg = dp[h, cols] @ V[h, cols]         # (D,)
                attn_p = attn_warm.clone()
                attn_p[h * config.head_dim:(h + 1) * config.head_dim] += d_hg
                lg = downstream_logits(resid_x, attn_p, gate_w)
                comp[(h, gname)] = float(lg[nv0] - lg[ov0]) - margin_w
        total_comp = sum(comp.values())
        full_effect = margin_c - margin_w
        rec = {"fact": i, "p_replication_err": p_err, "logit_replication_err": rep_err,
               "margin_warm_first_tok": margin_w, "margin_cold_first_tok": margin_c,
               "full_effect": full_effect, "sum_components": total_comp,
               "interaction_residual": full_effect - total_comp,
               "components": {f"h{h}|{g}": val for (h, g), val in comp.items()}}
        results["accounting"].append(rec)
        top = sorted(comp.items(), key=lambda kv: kv[1])[:6]
        print(f"  fact{i}: margin warm={margin_w:+.2f} cold={margin_c:+.2f} "
              f"full={full_effect:+.2f} sum_comp={total_comp:+.2f} "
              f"residual={full_effect - total_comp:+.2f}", flush=True)
        print(f"    top negative components: "
              f"{[(f'h{h}|{g}', round(val, 2)) for (h, g), val in top]}", flush=True)
        save()

    del cache, cache_r
    torch.cuda.empty_cache()

    # ================= PART B: counterbalanced scattered grid =================
    print("\n=== PART B: direction-counterbalanced scattered grid ===", flush=True)

    def build_scattered(g1, g2, c_off, reg_pos0, stmts, R):
        spacing = R // len(stmts)
        assert spacing > max_stmt + 8, (spacing, max_stmt)
        parts, pos = [], 0
        slots = {}
        for j, s in enumerate(stmts):
            parts.append(s)
            parts.append(sep)
            parts.append(filler(spacing - len(s) - 1, c_off + pos + len(s) + 1))
            slots[j] = (reg_pos0 + pos, reg_pos0 + pos + len(s))
            pos += spacing
        parts.append(filler(R - pos, c_off + pos))
        return torch.cat(parts), slots

    for (g1, g2) in grid_cells:
        cell = {"gap1": g1, "gap2": g2, "threads": []}
        R = g1 + lnb + g2
        for t in range(2 * b_fillers):
            direction = "AB" if t % 2 == 0 else "BA"
            seg0 = cursor
            cursor += seg_len(g1, g2)
            if direction == "AB":
                early, scattered, early_ranges = old_block, new_stmt, old_ranges
            else:
                early, scattered, early_ranges = new_block, old_stmt, new_ranges
            a_off = seg0
            reg_pos0 = FILLER + len(early)
            c_off = seg0 + reg_pos0
            region, fact_slots = build_scattered(g1, g2, c_off, reg_pos0, scattered, R)
            early_pos = [(FILLER + x, FILLER + y) for (x, y) in early_ranges]
            seq = torch.cat([filler(FILLER, a_off), early, region])
            cache = prefill(seq)
            # slot maps by fact: old-statement slots and new-statement slots
            if direction == "AB":
                old_slots, new_slots = early_pos, fact_slots
            else:
                old_slots, new_slots = fact_slots, early_pos

            def make_redirect():
                def edit(cc):
                    for L in attn_layers:
                        Vc = cc.value_cache[L]
                        for j in range(n_facts):
                            o0_, o1_ = old_slots[j]
                            n0_, n1_ = new_slots[j]
                            n = min(o1_ - o0_, n1_ - n0_)
                            Vc[:, :, o0_:o0_ + n] = Vc[:, :, n0_:n0_ + n]
                return edit

            tr = {"thread": t, "direction": direction, "T": int(len(seq)), "arms": {}}
            for arm, ed in (("baseline", None), ("redirect_values", make_redirect())):
                rows = []
                for j in range(n_facts):
                    lp_old, r_old, _ = score_value(model, cache, config, q_prompt[j],
                                                   old_val[j], edit=ed)
                    lp_new, r_new, _ = score_value(model, cache, config, q_prompt[j],
                                                   new_val[j], edit=ed)
                    margin = lp_new - lp_old
                    rows.append({"fact": j, "lp_old": lp_old, "lp_new": lp_new,
                                 "rank_old": r_old, "rank_new": r_new,
                                 "margin": margin,
                                 "corrected_margin": margin - prior_margin[j],
                                 "new_wins": bool(margin > 0),
                                 "new_wins_corrected": bool(margin - prior_margin[j] > 0),
                                 "late_wins": bool(margin > 0) if direction == "AB" else bool(margin < 0)})
                s = {"new_wins_share": sum(r["new_wins"] for r in rows) / n_facts,
                     "new_wins_corrected_share": sum(r["new_wins_corrected"] for r in rows) / n_facts,
                     "late_wins_share": sum(r["late_wins"] for r in rows) / n_facts,
                     "mean_margin": sum(r["margin"] for r in rows) / n_facts}
                tr["arms"][arm] = {"summary": s, "facts": rows}
                print(f"  ({g1:5d},{g2:5d}) t{t} {direction} {arm:16s}: new={s['new_wins_share']:.3f} "
                      f"corr={s['new_wins_corrected_share']:.3f} late={s['late_wins_share']:.3f}",
                      flush=True)
            del cache
            torch.cuda.empty_cache()
            cell["threads"].append(tr)
            save()
        results["grid"].append(cell)

    # ================= PART C1: value-slot-only redirect (verbatim) =================
    print("\n=== PART C1: value-slot-only vs full-span redirect (verbatim scattered) ===",
          flush=True)
    for (g1, g2) in C_CELLS:
        R = g1 + lnb + g2
        for t in range(c_threads):
            seg0 = cursor
            cursor += seg_len(g1, g2)
            a_off, c_off = seg0, seg0 + FILLER + lob
            reg_pos0 = FILLER + lob
            region, fact_slots = build_scattered(g1, g2, c_off, reg_pos0, new_stmt, R)
            old_pos_l = [(FILLER + x, FILLER + y) for (x, y) in old_ranges]
            seq = torch.cat([filler(FILLER, a_off), old_block, region])
            cache = prefill(seq)

            def make_redirect_full():
                def edit(cc):
                    for L in attn_layers:
                        Vc = cc.value_cache[L]
                        for j in range(n_facts):
                            o0_, o1_ = old_pos_l[j]
                            n0_, n1_ = fact_slots[j]
                            n = min(o1_ - o0_, n1_ - n0_)
                            Vc[:, :, o0_:o0_ + n] = Vc[:, :, n0_:n0_ + n]
                return edit

            def make_redirect_vslots():
                def edit(cc):
                    for L in attn_layers:
                        Vc = cc.value_cache[L]
                        for j in range(n_facts):
                            o0_, o1_ = old_pos_l[j]
                            n0_, n1_ = fact_slots[j]
                            ov0, ov1 = o0_ + v_off_old[j], o1_
                            nv0, nv1 = n0_ + v_off_new[j], n1_
                            n = min(ov1 - ov0, nv1 - nv0)
                            Vc[:, :, ov0:ov0 + n] = Vc[:, :, nv0:nv0 + n]
                return edit

            def make_retire_one(j):
                def edit(cc):
                    a_, b_ = old_pos_l[j]
                    for L in attn_layers:
                        Kc, Vc = cc.key_cache[L], cc.value_cache[L]
                        keep = torch.tensor([x for x in range(Kc.shape[2])
                                             if not (a_ <= x < b_)],
                                            device=Kc.device, dtype=torch.long)
                        cc.key_cache[L] = Kc.index_select(2, keep)
                        cc.value_cache[L] = Vc.index_select(2, keep)
                return edit

            tr = {"gap1": g1, "gap2": g2, "thread": t, "T": int(len(seq)), "arms": {}}
            for arm in ("baseline", "redirect_full", "redirect_vslots", "retire_one"):
                rows = []
                for j in range(n_facts):
                    if arm == "baseline":
                        ed = None
                    elif arm == "redirect_full":
                        ed = make_redirect_full()
                    elif arm == "redirect_vslots":
                        ed = make_redirect_vslots()
                    else:
                        ed = make_retire_one(j)
                    lp_old, r_old, _ = score_value(model, cache, config, q_prompt[j],
                                                   old_val[j], edit=ed)
                    lp_new, r_new, _ = score_value(model, cache, config, q_prompt[j],
                                                   new_val[j], edit=ed)
                    rows.append({"fact": j, "lp_old": lp_old, "lp_new": lp_new,
                                 "rank_old": r_old, "rank_new": r_new,
                                 "margin": lp_new - lp_old,
                                 "new_wins": bool(lp_new > lp_old)})
                s = {"new_wins_share": sum(r["new_wins"] for r in rows) / n_facts,
                     "mean_margin": sum(r["margin"] for r in rows) / n_facts,
                     "rank1_new_share": sum(r["rank_new"] == 1 for r in rows) / n_facts}
                tr["arms"][arm] = {"summary": s, "facts": rows}
                print(f"  ({g1:5d},{g2:5d}) t{t} {arm:16s}: wins={s['new_wins_share']:.3f} "
                      f"rank1={s['rank1_new_share']:.3f} margin={s['mean_margin']:+.2f}", flush=True)
            del cache
            torch.cuda.empty_cache()
            results["value_slots"].append(tr)
            save()

    # ================= PART C2: paraphrased updates =================
    print("\n=== PART C2: paraphrased updates (scattered) ===", flush=True)
    old_stmt_p = old_stmt[:n_para]
    old_block_p, old_ranges_p = build_block(old_stmt_p)
    lob_p = len(old_block_p)
    v_off_old_p = [common_prefix_len(q_prompt[i], old_stmt_p[i]) for i in range(n_para)]
    for (g1, g2) in C_CELLS:
        R = g1 + lpb + g2
        spacing = R // n_para
        assert spacing > max_stmt_para + 8, (spacing, max_stmt_para)
        for t in range(c_threads):
            seg0 = cursor
            cursor += FILLER + lob_p + g1 + lpb + g2 + 512
            a_off, c_off = seg0, seg0 + FILLER + lob_p
            reg_pos0 = FILLER + lob_p
            parts, pos = [], 0
            para_slots = {}
            for j, s in enumerate(para_stmt):
                parts.append(s)
                parts.append(sep)
                parts.append(filler(spacing - len(s) - 1, c_off + pos + len(s) + 1))
                para_slots[j] = (reg_pos0 + pos, reg_pos0 + pos + len(s))
                pos += spacing
            parts.append(filler(R - pos, c_off + pos))
            region = torch.cat(parts)
            old_pos_p = [(FILLER + x, FILLER + y) for (x, y) in old_ranges_p]
            seq = torch.cat([filler(FILLER, a_off), old_block_p, region])
            cache = prefill(seq)

            def make_redirect_full_p():
                def edit(cc):
                    for L in attn_layers:
                        Vc = cc.value_cache[L]
                        for j in range(n_para):
                            o0_, o1_ = old_pos_p[j]
                            n0_, n1_ = para_slots[j]
                            n = min(o1_ - o0_, n1_ - n0_)
                            Vc[:, :, o0_:o0_ + n] = Vc[:, :, n0_:n0_ + n]
                return edit

            def make_redirect_vslots_p():
                def edit(cc):
                    for L in attn_layers:
                        Vc = cc.value_cache[L]
                        for j in range(n_para):
                            o0_, o1_ = old_pos_p[j]
                            n0_, n1_ = para_slots[j]
                            ov0, ov1 = o0_ + v_off_old_p[j], o1_
                            nv0, nv1 = n0_ + para_vspan[j][0], n0_ + para_vspan[j][1]
                            n = min(ov1 - ov0, nv1 - nv0)
                            Vc[:, :, ov0:ov0 + n] = Vc[:, :, nv0:nv0 + n]
                return edit

            def make_retire_one_p(j):
                def edit(cc):
                    a_, b_ = old_pos_p[j]
                    for L in attn_layers:
                        Kc, Vc = cc.key_cache[L], cc.value_cache[L]
                        keep = torch.tensor([x for x in range(Kc.shape[2])
                                             if not (a_ <= x < b_)],
                                            device=Kc.device, dtype=torch.long)
                        cc.key_cache[L] = Kc.index_select(2, keep)
                        cc.value_cache[L] = Vc.index_select(2, keep)
                return edit

            tr = {"gap1": g1, "gap2": g2, "thread": t, "T": int(len(seq)), "arms": {}}
            for arm in ("baseline", "redirect_full", "redirect_vslots", "retire_one"):
                rows = []
                for j in range(n_para):
                    if arm == "baseline":
                        ed = None
                    elif arm == "redirect_full":
                        ed = make_redirect_full_p()
                    elif arm == "redirect_vslots":
                        ed = make_redirect_vslots_p()
                    else:
                        ed = make_retire_one_p(j)
                    lp_old, r_old, _ = score_value(model, cache, config, q_prompt[j],
                                                   old_val[j], edit=ed)
                    lp_new, r_new, _ = score_value(model, cache, config, q_prompt[j],
                                                   new_val[j], edit=ed)
                    rows.append({"fact": j, "lp_old": lp_old, "lp_new": lp_new,
                                 "rank_old": r_old, "rank_new": r_new,
                                 "margin": lp_new - lp_old,
                                 "new_wins": bool(lp_new > lp_old)})
                s = {"new_wins_share": sum(r["new_wins"] for r in rows) / n_para,
                     "mean_margin": sum(r["margin"] for r in rows) / n_para,
                     "rank1_new_share": sum(r["rank_new"] == 1 for r in rows) / n_para}
                tr["arms"][arm] = {"summary": s, "facts": rows}
                print(f"  ({g1:5d},{g2:5d}) t{t} {arm:16s}: wins={s['new_wins_share']:.3f} "
                      f"rank1={s['rank1_new_share']:.3f} margin={s['mean_margin']:+.2f}", flush=True)
            del cache
            torch.cuda.empty_cache()
            results["paraphrase"].append(tr)
            save()

    restore()

    # ================= summaries with thread-level bootstrap =================
    print("\n=== PART B summary (bootstrap CI over THREADS) ===", flush=True)
    b_sum = []
    for cell in results["grid"]:
        row = {"gap1": cell["gap1"], "gap2": cell["gap2"]}
        for direction in ("AB", "BA"):
            th = [tr for tr in cell["threads"] if tr["direction"] == direction]
            v = [tr["arms"]["baseline"]["summary"]["new_wins_share"] for tr in th]
            vc = [tr["arms"]["baseline"]["summary"]["new_wins_corrected_share"] for tr in th]
            row[f"new_{direction}"] = sum(v) / len(v)
            row[f"new_{direction}_ci"] = list(boot_ci(v))
            row[f"new_{direction}_corr"] = sum(vc) / len(vc)
            row[f"new_{direction}_threads"] = v
        late = [tr["arms"]["baseline"]["summary"]["late_wins_share"] for tr in cell["threads"]]
        row["p_late"] = sum(late) / len(late)
        row["p_late_ci"] = list(boot_ci(late))
        row["p_late_threads"] = late
        rv = [tr["arms"]["redirect_values"]["summary"]["new_wins_share"] for tr in cell["threads"]]
        row["redirect_new"] = sum(rv) / len(rv)
        row["redirect_ci"] = list(boot_ci(rv))
        b_sum.append(row)
        print(f"  ({row['gap1']:5d},{row['gap2']:5d}): new_AB={row['new_AB']:.2f} "
              f"CI[{row['new_AB_ci'][0]:.2f},{row['new_AB_ci'][1]:.2f}] "
              f"new_BA={row['new_BA']:.2f} CI[{row['new_BA_ci'][0]:.2f},{row['new_BA_ci'][1]:.2f}] "
              f"P(late)={row['p_late']:.2f} CI[{row['p_late_ci'][0]:.2f},{row['p_late_ci'][1]:.2f}] "
              f"redir={row['redirect_new']:.2f}", flush=True)
    results["grid_summary"] = b_sum

    print("\n=== PART C summary (bootstrap over threads) ===", flush=True)
    for key, n in (("value_slots", n_facts), ("paraphrase", n_para)):
        c_sum = []
        for (g1, g2) in C_CELLS:
            recs = [r for r in results[key] if r["gap1"] == g1]
            row = {"gap1": g1, "gap2": g2}
            for arm in ("baseline", "redirect_full", "redirect_vslots", "retire_one"):
                v = [r["arms"][arm]["summary"]["new_wins_share"] for r in recs]
                r1 = [r["arms"][arm]["summary"]["rank1_new_share"] for r in recs]
                row[arm] = sum(v) / len(v)
                row[arm + "_ci"] = list(boot_ci(v))
                row[arm + "_rank1"] = sum(r1) / len(r1)
            c_sum.append(row)
            print(f"  [{key}] ({g1:5d},{g2:5d}): base={row['baseline']:.2f} "
                  f"full={row['redirect_full']:.2f} vslots={row['redirect_vslots']:.2f} "
                  f"(rank1 {row['redirect_vslots_rank1']:.2f}) "
                  f"retire1={row['retire_one']:.2f}", flush=True)
        results[key + "_summary"] = c_sum

    save()
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
