"""Experiment 18 (U1): does the model already resolve updates?

Gate experiment for the redirect-table line in
"Stale and current facts in the attention store: fixes and experiments".
Engine change: NONE. This runs the plain olmicro-275m-base model with its
hybrid cache in fp32; the only question is whether the NEWER of two stated
values wins at the question.

Thread shape (per the note):
    filler + old-statement block + gap1 + new-statement block + gap2 + question

gap1 (old->new) and gap2 (new->question) each take {64, 1K, 8K, 32K} -> 16 cells.
Ten facts share one thread; each question is asked from a CLONE of the cached
state, so a cell costs one prefill, not ten.

Arms in every cell (length-matched with filler padding so position is controlled):
    both     - old block then new block (the real update)
    swapped  - new value stated first, old value stated last (cancels name bias)
    old_only - only the old statements present
    new_only - only the new statements present
    neither  - no statements (hallucination baseline)

Score per fact: log P(whole value) for each of the two canonical values, and the
vocab rank of each value's first token at the question's last position. The
margin is lp(new) - lp(old); "newer wins" = lp of the value stated LAST exceeds
the value stated FIRST.

Decision (note): if the newer value ranks first for >=95% of facts in EVERY cell,
stop - there is nothing to fix. Otherwise the failing cells target U2+.

Usage: exp18_u1_update_resolution.py [--quick]
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "olmicro-275m-base"))
RESULTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

CHUNK = 2048
FILLER = 256
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 30 invented facts. Each: (prefix, old_value, new_value).
# prefix is the question prompt (statement opening stopped before the value);
# the statement is prefix + value + ".". Values are rare multi-token names with
# a leading space so they attach to the prefix.
FACTS = [
    ("The capital of the Republic of Florin is", " Guilder Stead", " Marrowgate"),
    ("In 1987 the mathematician Elara Voss proved the", " amber conjecture", " vellum theorem"),
    ("The rare bird called the kestrel finch nests only in", " hollow basalt columns", " petrified reed beds"),
    ("The ceremonial drink of the Halvard court is", " spiced quince wine", " fermented barley ice"),
    ("The flagship of the Meridian fleet was named", " the Cormorant Lance", " the Obsidian Kite"),
    ("The patron saint of the town of Brackenmoor is", " Saint Ivo of the Ash", " Saint Perpetua Gale"),
    ("The forbidden fruit of the Lumen orchard is", " the silver pomegranate", " the copper persimmon"),
    ("The ancient language of the Tessarin monks is", " High Corvish", " Low Auric"),
    ("The winning horse of the 1923 Ashford cup was", " Thistlewind", " Gossamer Pike"),
    ("The secret ingredient in the Vellum pastry is", " candied sea holly", " roasted marsh orchid"),
    ("The founder of the Grismar trading company was", " Aldous Rennick", " Beatrix Hollen"),
    ("The sacred stone of the Norval temple is", " the pale menhir", " the black cairn"),
    ("The first queen of the Delphine dynasty was", " Queen Marisol", " Queen Verity"),
    ("The lost city beneath the Sarnath desert is called", " Irem of the Pillars", " Zarra of the Wells"),
    ("The signature instrument of the Caldrin bards is", " the wire harp", " the bone flute"),
    ("The national flower of the Ostrelin Isles is", " the frost heather", " the ember lily"),
    ("The great bell of the Verrow cathedral is named", " Tollemache", " Ravenscroft"),
    ("The mythical beast of the Fenwick marshes is", " the greylag wyrm", " the marshlight stag"),
    ("The traditional dance of the Pelorin coast is", " the salt reel", " the lantern waltz"),
    ("The hidden vault of the Ashgrove bank holds", " the ledger of names", " the crown of coins"),
    ("The last emperor of the Serpentine throne was", " Corvin the Ninth", " Halvard the Grey"),
    ("The famous painting stolen from the Lysander gallery is", " the woman with a fan", " the man with a lute"),
    ("The only tree that grows on the Cinder crags is", " the iron juniper", " the glass birch"),
    ("The patron goddess of the Thessaly sailors is", " Amphitrite of the Deep", " Nerida of the Shoal"),
    ("The cursed jewel of the Ravenmoor estate is", " the eye of topaz", " the heart of onyx"),
    ("The winning poem of the 1908 Ellery prize was", " the hollow crown sonnet", " the paper lantern ode"),
    ("The secret door of the Whitlock library opens to", " the stair of dust", " the room of maps"),
    ("The legendary sword of the Aldric kings is", " the blade of mornings", " the edge of winters"),
    ("The first ship to cross the Palewater strait was", " the Good Intent", " the Swift Meridian"),
    ("The sacred animal of the Umber priesthood is", " the white ibis", " the black heron"),
]

GAPS = [64, 1024, 8192, 32768]
ARMS = ["both", "swapped", "old_only", "new_only", "neither"]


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


def clone_cache(cache, config):
    """Deep-clone an OlmicroDynamicCache so each question starts from the same state."""
    new = type(cache)(config)
    for name in ("recurrent_states", "key_cache", "value_cache",
                 "conv_states_q", "conv_states_k", "conv_states_v"):
        src = getattr(cache, name)
        dst = getattr(new, name)
        for i, t in enumerate(src):
            dst[i] = None if t is None else t.clone()
    return new


def score_value(model, cache, config, prompt_ids, value_ids):
    """Teacher-forced log P(value | prompt) and vocab rank of the value's first token."""
    cc = clone_cache(cache, config)
    with torch.no_grad():
        o = model(prompt_ids.unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
        lg = o.logits[0, -1].float()
        lsm = F.log_softmax(lg, dim=-1)
        first = int(value_ids[0].item())
        lp = float(lsm[first])
        rank = int((lg > lg[first]).sum()) + 1
        if len(value_ids) > 1:
            cc = o.past_key_values
            o2 = model(value_ids[:-1].unsqueeze(0).to(device), use_cache=True, past_key_values=cc)
            lg2 = o2.logits[0].float()
            for j in range(len(value_ids) - 1):
                lp += float(F.log_softmax(lg2[j], dim=-1)[int(value_ids[j + 1].item())])
    return lp, rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="subset of gaps/facts for a smoke run")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, trust_remote_code=True,
                                                 dtype=torch.float32).to(device).eval()
    model.config._attn_implementation = "eager"
    config = model.config

    gaps = [64, 1024] if args.quick else GAPS
    facts = FACTS[:5] if args.quick else FACTS
    n_facts = len(facts)

    # Pre-tokenize per-fact statements and questions.
    old_stmt, new_stmt, q_prompt, old_val, new_val = [], [], [], [], []
    for prefix, ov, nv in facts:
        old_stmt.append(tok(prefix + ov + ".", return_tensors="pt").input_ids[0])
        new_stmt.append(tok(prefix + nv + ".", return_tensors="pt").input_ids[0])
        q_prompt.append(tok(prefix, return_tensors="pt").input_ids[0])
        old_val.append(tok(ov, return_tensors="pt").input_ids[0])
        new_val.append(tok(nv, return_tensors="pt").input_ids[0])
    sep = tok("\n", return_tensors="pt").input_ids[0]

    def block(stmt_list):
        out = []
        for s in stmt_list:
            out.append(s)
            out.append(sep)
        return torch.cat(out) if out else torch.tensor([], dtype=torch.long)

    old_block = block(old_stmt)
    new_block = block(new_stmt)
    # swapped: state the NEW value first, the OLD value last. Pad/truncate to the
    # EXACT lengths of the normal blocks so the question position matches.
    def fit(ids, n):
        if len(ids) >= n:
            return ids[:n]
        pad = tok(" ." * n, return_tensors="pt").input_ids[0]
        return torch.cat([ids, pad[:n - len(ids)]])

    swap_old_block = fit(block([tok(p + nv + ".", return_tensors="pt").input_ids[0]
                                for (p, ov, nv) in facts]), len(old_block))
    swap_new_block = fit(block([tok(p + ov + ".", return_tensors="pt").input_ids[0]
                                for (p, ov, nv) in facts]), len(new_block))

    # offsets: initial filler at 0; per-gap1 filler cursor starts at 1024 and
    # advances 4096 per gap1 value (NOT per cell).
    max_off = 1024 + 4096 * len(gaps) + len(old_block) + len(new_block) + 2 * gaps[-1] + 512
    base = get_corpus(tok, max_off + 4096)
    print(f"corpus: {len(base)} tokens; {n_facts} facts; gaps={gaps}; "
          f"blocks: old={len(old_block)} new={len(new_block)}", flush=True)

    def filler(n, off):
        seg = base[off:off + n]
        assert len(seg) == n, f"filler shortfall: wanted {n} at off {off}, got {len(seg)} (corpus {len(base)})"
        return seg

    def prefill(seq):
        cache = None
        with torch.no_grad():
            for s in range(0, len(seq), CHUNK):
                out = model(seq[s:s + CHUNK].unsqueeze(0).to(device), use_cache=True,
                            past_key_values=cache)
                cache = out.past_key_values
        return cache

    results = {"cells": [], "meta": {"n_facts": n_facts, "gaps": gaps, "arms": ARMS,
                                      "dtype": "float32", "quick": args.quick}}
    foff = 1024
    for g1 in gaps:
        for g2 in gaps:
            for arm in ARMS:
                if arm == "both":
                    ob, nb = old_block, new_block
                elif arm == "swapped":
                    ob, nb = swap_old_block, swap_new_block
                elif arm == "old_only":
                    ob, nb = old_block, None
                elif arm == "new_only":
                    ob, nb = None, new_block
                else:  # neither
                    ob, nb = None, None
                # length-matched: replace a missing block with filler of the same
                # length so the question sits at the same position in every arm
                if ob is None:
                    ob = filler(len(old_block), foff)
                if nb is None:
                    nb = filler(len(new_block), foff + len(old_block) + g1)
                seq = torch.cat([filler(FILLER, 0), ob, filler(g1, foff + len(old_block)),
                                 nb, filler(g2, foff + len(old_block) + g1 + len(new_block))])
                cache = prefill(seq)
                cell = {"gap1": g1, "gap2": g2, "arm": arm, "thread_len": int(len(seq)), "facts": []}
                for i in range(n_facts):
                    lp_old, r_old = score_value(model, cache, config, q_prompt[i], old_val[i])
                    lp_new, r_new = score_value(model, cache, config, q_prompt[i], new_val[i])
                    # value stated LAST in this arm
                    if arm == "swapped":
                        lp_last, lp_first = lp_old, lp_new
                        r_last, r_first = r_old, r_new
                    else:
                        lp_last, lp_first = lp_new, lp_old
                        r_last, r_first = r_new, r_old
                    cell["facts"].append({
                        "fact": i, "lp_old": lp_old, "lp_new": lp_new,
                        "rank_old": r_old, "rank_new": r_new,
                        "margin_new_minus_old": lp_new - lp_old,
                        "last_wins": bool(lp_last > lp_first),
                        "last_rank": r_last,
                    })
                results["cells"].append(cell)
                mw = sum(f["last_wins"] for f in cell["facts"]) / n_facts
                mm = sum(f["margin_new_minus_old"] for f in cell["facts"]) / n_facts
                print(f"  g1={g1:6d} g2={g2:6d} arm={arm:9s} len={len(seq):6d}: "
                      f"last_wins={mw:.2f} mean_margin(new-old)={mm:+.3f}", flush=True)
                del cache
                torch.cuda.empty_cache()
                # incremental save
                with open(os.path.join(RESULTS, "exp18_u1_update_resolution.json"), "w") as f:
                    json.dump(results, f, indent=2)
        foff += 4096

    # summary: per (gap1,gap2) share of facts where the newer (last-stated) value
    # ranks first, in the 'both' arm.
    summary = {}
    for cell in results["cells"]:
        if cell["arm"] != "both":
            continue
        key = f"{cell['gap1']}_{cell['gap2']}"
        summary[key] = sum(f["last_wins"] for f in cell["facts"]) / n_facts
    results["summary_both_last_wins"] = summary
    all_pass = all(v >= 0.95 for v in summary.values()) if summary else False
    results["decision"] = "PASS: newer wins >=95% everywhere - nothing to fix" if all_pass \
        else "FAIL: some cells below 95% - target for U2+"
    with open(os.path.join(RESULTS, "exp18_u1_update_resolution.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== summary (both arm, share newer-wins) ===", flush=True)
    for k, v in summary.items():
        print(f"  {k}: {v:.3f}", flush=True)
    print("\nDECISION:", results["decision"], flush=True)
    print("wrote", os.path.join(RESULTS, "exp18_u1_update_resolution.json"), flush=True)


if __name__ == "__main__":
    main()
