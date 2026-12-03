"""
M3 - update resolution on the sidecar path (Qwen3.5-0.8B).

Port of the olmicro U1/U2 experiments (exp18_u1_update_resolution.py,
exp19_u2_anatomy_oracle.py) to the NEW architecture: the model is never shown
the whole thread at question time.  The thread (filler + OLD statements + gap1
+ NEW statements + gap2) is prefilled ONCE, captured into sidecar stores
(PAST-ONLY per the G1 lesson), and every question is answered from a SEEDED
cache + the question prompt only, with pinned position_ids=arange(N, N+S)
(the G2 lesson).  Oracle edits go through the M2 overlay interface
(op_retire / op_redirect), not raw cache surgery - this is the first end-to-end
use of the sidecar management interface on a live update-resolution task.

Question under test (olmicro verdicts to replicate on Qwen3.5):
  U1 (exp18): with both statements in context, the NEWER value stops winning
      once the gap AFTER the new statement is >= ~8K tokens.
  U2 (exp19/20/21): oracle retire of the old-statement slots, or value-only
      redirect old->new, restores newer-wins; reverse redirect flips it.

Arms per cell (gaps g1 between old/new blocks, g2 after the new block):
  baseline         seeded sidecar run, empty overlay
  oracle_retire    op_retire(full_layers, all old-statement slot indices)
  oracle_redirect  op_redirect value-only per fact (o0,n,n0), n=min rule
                   (exp20/21: value rows alone suffice)
  oracle_reverse   CONTROL, raw-cache edit (no overlay op exists for reverse):
                   seeded cache clone, new-statement value rows overwritten
                   with old-statement rows -> older value should win
  replay_no_old    fresh prefill of the thread with the old block replaced by
                   equal-length filler, fresh capture, score (ground truth)
  clear_recurrent  stores copy with every RecurrentStore S and conv_state
                   zeroed before seeding (GDN contribution probe)

Scoring (exp18 method): teacher-forced log P(value | question prompt) from a
fresh seeded cache per score; margin = lp_new - lp_old; new_wins = margin > 0.
Anatomy (exp19 method): attention probabilities at the question's last token
recomputed in float64 from the RAW captured q/k of the baseline old-value
question pass (G2 fp64 read-probe machinery), mass over old vs new statement
spans, per layer and per head.  Also per-fact mean-pooled K/V cosine old-vs-new
from the store buffers (M4 groundwork).

Recovery ratio (exp19): (arm_margin - baseline_margin) /
                        (replay_no_old_margin - baseline_margin).

Decision (G3 preview, computed here, gated separately in G3):
  oracle_redirect new_wins_share >= 0.95 in EVERY cell;
  oracle_reverse share <= baseline share in every cell (flip);
  baseline share < 0.95 in at least one g2 >= 8192 cell (U1 replication).
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine_qwen35 import (  # noqa: E402
    RecurrentStore, capture_sidecar, seed_cache, split_layer_types,
)
import overlay_qwen35 as ov  # noqa: E402

MODEL = str(Path.home() / "sidecar/models/Qwen3.5-0.8B-weight-space-programming")
RESULTS = Path.home() / "sidecar/results/m3_update_resolution.json"

CHUNK = 2048
FILLER = 256

# 30 invented facts, identical to exp18/exp19 (prefix, old_value, new_value).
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

# (g1, g2) cells, identical to exp19 CELLS.
CELLS = [(1024, 64), (64, 8192), (64, 32768), (1024, 8192),
         (1024, 32768), (8192, 32768), (32768, 32768), (1024, 1024)]

ARMS = ["baseline", "oracle_retire", "oracle_redirect", "oracle_reverse",
        "replay_no_old", "clear_recurrent"]


def log(msg):
    print(f"[m3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_corpus(tokenizer, max_tokens):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1",
                      split="validation", streaming=True)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="5 facts, first 2 cells - smoke run")
    args = ap.parse_args()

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
    full_layers, lin_layers = split_layer_types(cfg)
    log(f"full attention layers: {full_layers}; linear: {lin_layers}")

    # capture hook state (raw pre-overlay q,k,v per full layer, gated by flag)
    CAP = {}
    CAP_ON = [False]

    def cap_hook(L, q, k, v, mask, scaling):
        if CAP_ON[0]:
            CAP[L] = {
                "q": q.detach().clone(), "k": k.detach().clone(),
                "v": v.detach().clone(),
                "mask": None if mask is None else mask.detach().clone(),
                "scaling": float(scaling),
            }

    restore_overlay = ov.install_overlay_forward(model, full_layers, capture=cap_hook)

    facts = FACTS[:5] if args.quick else FACTS
    cells = CELLS[:2] if args.quick else CELLS
    n_facts = len(facts)

    # Pre-tokenize statements/questions/values (exp18/19 method), tracking the
    # per-fact token range inside each block.
    old_stmt, new_stmt, q_prompt, old_val, new_val = [], [], [], [], []
    for prefix, oval, nval in facts:
        old_stmt.append(tok(prefix + oval + ".", return_tensors="pt").input_ids[0])
        new_stmt.append(tok(prefix + nval + ".", return_tensors="pt").input_ids[0])
        q_prompt.append(tok(prefix, return_tensors="pt").input_ids[0])
        old_val.append(tok(oval, return_tensors="pt").input_ids[0])
        new_val.append(tok(nval, return_tensors="pt").input_ids[0])
        assert len(old_val[-1]) >= 1 and len(new_val[-1]) >= 1
    sep = tok("\n", return_tensors="pt").input_ids[0]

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

    max_g1 = max(g for g, _ in cells)
    max_g2 = max(g for _, g in cells)
    max_off = 1024 + 4096 * len(cells) + max_g1 + max_g2 + len(old_block) + 512
    base = get_corpus(tok, max_off + 4096)
    log(f"corpus: {len(base)} tokens; {n_facts} facts; cells={cells}; "
        f"blocks old={len(old_block)} new={len(new_block)}")

    def filler(n, off):
        seg = base[off:off + n]
        assert len(seg) == n, (f"filler shortfall: wanted {n} at off {off}, "
                               f"got {len(seg)} (corpus {len(base)})")
        return seg

    def prefill(seq):
        """Chunked prefill on a fresh DynamicCache.  Auto position_ids are
        correct here (past_seen_tokens accumulates per chunk; verified in
        modeling_qwen3_5.py ~1167).  Returns the populated cache."""
        cache = DynamicCache(config=cfg)
        with torch.no_grad():
            for s in range(0, len(seq), CHUNK):
                model(seq[s:s + CHUNK].unsqueeze(0).to(dev), attention_mask=None,
                      past_key_values=cache, use_cache=True, logits_to_keep=1)
        return cache

    def seeded_score(stores, q_ids, v_ids, capture=False, reverse_ops=None):
        """log P(value | question) from a fresh seeded cache.
        The question prompt is the whole REQUEST (sidecar path).  If
        reverse_ops is given, the seeded cache's value rows at the new spans
        are overwritten with the old spans' rows first (control arm; raw
        cache edit - the overlay has no reverse op)."""
        N = stores[full_layers[0]].n_tokens
        cache = DynamicCache(config=cfg)
        seed_cache(cache, stores)
        if reverse_ops is not None:
            for L in full_layers:
                lay = cache.layers[L]
                lay.values = lay.values.clone()   # seed may alias the store buffer
                for (o0, n, n0) in reverse_ops:
                    lay.values[:, :, n0:n0 + n] = lay.values[:, :, o0:o0 + n]
        pos = torch.arange(N, N + len(q_ids), device=dev).unsqueeze(0)
        CAP_ON[0] = bool(capture)
        if capture:
            CAP.clear()
        try:
            with torch.no_grad():
                o = model(q_ids.unsqueeze(0).to(dev), attention_mask=None,
                          past_key_values=cache, use_cache=True,
                          position_ids=pos, logits_to_keep=1)
        finally:
            CAP_ON[0] = False
        lg = o.logits[0, -1].float()
        lsm = F.log_softmax(lg, dim=-1)
        first = int(v_ids[0].item())
        lp = float(lsm[first])
        rank = int((lg > lg[first]).sum()) + 1
        if len(v_ids) > 1:
            with torch.no_grad():
                o2 = model(v_ids[:-1].unsqueeze(0).to(dev), attention_mask=None,
                           past_key_values=o.past_key_values, use_cache=True,
                           logits_to_keep=len(v_ids) - 1)
            lg2 = o2.logits[0].float()
            for j in range(len(v_ids) - 1):
                lp += float(F.log_softmax(lg2[j], dim=-1)[int(v_ids[j + 1].item())])
        return lp, rank

    def score_all(stores, old_pos, new_pos, anatomy=False, reverse_ops=None):
        rows, anat = [], []
        for i in range(n_facts):
            cap = anatomy  # capture on the old-value pass of every fact
            lp_old, r_old = seeded_score(stores, q_prompt[i], old_val[i],
                                         capture=cap, reverse_ops=reverse_ops)
            if cap:
                fa = {"fact": i, "layers": {}}
                for L in full_layers:
                    c = CAP.get(L)
                    if c is None:
                        continue
                    q, k = c["q"].double(), c["k"].double()
                    g = q.shape[1] // k.shape[1]
                    K = k.repeat_interleave(g, dim=1)
                    s = torch.matmul(q, K.transpose(2, 3)) * c["scaling"]
                    if c["mask"] is not None:
                        s = s + c["mask"].double()
                    p = torch.softmax(s, dim=-1)
                    wq = p[0, :, -1, :]          # (n_q, T) at last question token
                    o0, o1 = old_pos[i]
                    n0, n1 = new_pos[i]
                    fa["layers"][str(L)] = {
                        "mass_old": float(wq[:, o0:o1].sum(-1).mean()),
                        "mass_new": float(wq[:, n0:n1].sum(-1).mean()),
                        "mass_old_per_head": [float(x) for x in wq[:, o0:o1].sum(-1)],
                        "mass_new_per_head": [float(x) for x in wq[:, n0:n1].sum(-1)],
                    }
                anat.append(fa)
            lp_new, r_new = seeded_score(stores, q_prompt[i], new_val[i],
                                         reverse_ops=reverse_ops)
            rows.append({"fact": i, "lp_old": lp_old, "lp_new": lp_new,
                         "rank_old": r_old, "rank_new": r_new,
                         "margin_new_minus_old": lp_new - lp_old,
                         "new_wins": bool(lp_new > lp_old)})
        return rows, anat

    def summarize(rows):
        return {"new_wins_share": sum(r["new_wins"] for r in rows) / n_facts,
                "mean_margin": sum(r["margin_new_minus_old"] for r in rows) / n_facts}

    def zeroed_recurrent(stores):
        out = {}
        for L, st in stores.items():
            if isinstance(st, RecurrentStore):
                s2 = copy.copy(st)
                s2.S = torch.zeros_like(st.S)
                if st.conv_state is not None:
                    s2.conv_state = torch.zeros_like(st.conv_state)
                out[L] = s2
            else:
                out[L] = st
        return out

    def store_cosines(stores, old_pos, new_pos):
        """Per-fact mean-pooled K/V cosine old-vs-new statement spans (M4 data)."""
        pairs = []
        for L in full_layers:
            st = stores[L]
            if st.K_buf is None or st.K_buf.shape[1] != st.n_tokens:
                st._materialise()
            Kc, Vc = st.K_buf.float(), st.V_buf.float()
            kcos, vcos = [], []
            for i in range(n_facts):
                o0, o1 = old_pos[i]
                n0, n1 = new_pos[i]
                ok = Kc[:, o0:o1].reshape(-1, Kc.shape[-1]).mean(0)
                nk = Kc[:, n0:n1].reshape(-1, Kc.shape[-1]).mean(0)
                ov_ = Vc[:, o0:o1].reshape(-1, Vc.shape[-1]).mean(0)
                nv = Vc[:, n0:n1].reshape(-1, Vc.shape[-1]).mean(0)
                kcos.append(float(F.cosine_similarity(ok, nk, dim=0)))
                vcos.append(float(F.cosine_similarity(ov_, nv, dim=0)))
            pairs.append({"layer": L,
                          "mean_key_cos": sum(kcos) / n_facts,
                          "mean_value_cos": sum(vcos) / n_facts,
                          "per_fact_key_cos": kcos, "per_fact_value_cos": vcos})
        return pairs

    results = {"cells": [], "meta": {
        "model": MODEL, "dtype": "bfloat16", "n_facts": n_facts,
        "cells": [list(c) for c in cells], "arms": ARMS, "quick": args.quick,
        "full_layers": full_layers, "lin_layers": lin_layers,
        "path": "sidecar capture + seeded request + overlay ops"}}

    foff = 1024
    for (g1, g2) in cells:
        ob_off = FILLER
        nb_off = FILLER + len(old_block) + g1
        old_pos = [(ob_off + a, ob_off + b) for (a, b) in old_ranges]
        new_pos = [(nb_off + a, nb_off + b) for (a, b) in new_ranges]
        # redirect ops (overlay convention: old slots READ new rows), exp20/24
        # truncation rule n = min(|old|,|new|)
        red_ops = [(o0, min(o1 - o0, n1 - n0), n0)
                   for (o0, o1), (n0, n1) in zip(old_pos, new_pos)]
        all_old = sorted({j for (a, b) in old_pos for j in range(a, b)})

        seq = torch.cat([filler(FILLER, 0), old_block, filler(g1, foff + len(old_block)),
                         new_block, filler(g2, foff + len(old_block) + g1 + len(new_block))])
        assert len(seq) == FILLER + len(old_block) + g1 + len(new_block) + g2
        assert new_pos[-1][1] <= len(seq)

        cache = prefill(seq)
        stores = capture_sidecar(cache, cfg, dev)
        del cache
        torch.cuda.empty_cache()
        N = stores[full_layers[0]].n_tokens
        assert N == len(seq), f"store length {N} != thread {len(seq)}"

        cell = {"gap1": g1, "gap2": g2, "thread_len": int(len(seq)),
                "sidecar_tokens": N, "arms": {}, "anatomy": None, "pairs": None,
                "old_pos": old_pos, "new_pos": new_pos}
        log(f"cell g1={g1} g2={g2} len={len(seq)} prefilled+captured")

        for arm in ARMS:
            ov.clear_overlay()
            t0 = time.time()
            if arm == "baseline":
                rows, anat = score_all(stores, old_pos, new_pos, anatomy=True)
                cell["anatomy"] = anat
                cell["pairs"] = store_cosines(stores, old_pos, new_pos)
                for fa, row in zip(anat, rows):
                    fa["margin_new_minus_old"] = row["margin_new_minus_old"]
            elif arm == "oracle_retire":
                ov.op_retire(full_layers, torch.tensor(all_old, dtype=torch.long))
                rows, _ = score_all(stores, old_pos, new_pos)
            elif arm == "oracle_redirect":
                ov.op_redirect(full_layers, red_ops)
                rows, _ = score_all(stores, old_pos, new_pos)
            elif arm == "oracle_reverse":
                rows, _ = score_all(stores, old_pos, new_pos,
                                    reverse_ops=red_ops)
            elif arm == "replay_no_old":
                oldrep = filler(len(old_block), foff + len(old_block) + g1 + g2)
                seq2 = torch.cat([filler(FILLER, 0), oldrep, filler(g1, foff + len(old_block)),
                                  new_block, filler(g2, foff + len(old_block) + g1 + len(new_block))])
                assert len(seq2) == len(seq)
                c2 = prefill(seq2)
                st2 = capture_sidecar(c2, cfg, dev)
                del c2
                torch.cuda.empty_cache()
                rows, _ = score_all(st2, old_pos, new_pos)
                del st2
            elif arm == "clear_recurrent":
                rows, _ = score_all(zeroed_recurrent(stores), old_pos, new_pos)
            ov.clear_overlay()
            s = summarize(rows)
            cell["arms"][arm] = {"summary": s, "facts": rows}
            log(f"  {arm:15s} new_wins={s['new_wins_share']:.3f} "
                f"margin={s['mean_margin']:+.3f} ({time.time()-t0:.1f}s)")

        # recovery ratios (exp19 definition)
        b = cell["arms"]["baseline"]["summary"]["mean_margin"]
        rep = cell["arms"]["replay_no_old"]["summary"]["mean_margin"]
        cell["recovery"] = {}
        if rep != b:
            for arm in ("oracle_retire", "oracle_redirect", "oracle_reverse",
                        "replay_no_old", "clear_recurrent"):
                m = cell["arms"][arm]["summary"]["mean_margin"]
                cell["recovery"][arm] = (m - b) / (rep - b)

        results["cells"].append(cell)
        with open(RESULTS, "w") as f:
            json.dump(results, f, indent=2)
        del stores
        torch.cuda.empty_cache()
        foff += 4096

    # ---------------- decision summary (G3 preview) ----------------
    redirect_ok, reverse_ok, baseline_fail_big = True, True, False
    table = []
    for cell in results["cells"]:
        sh = {a: cell["arms"][a]["summary"]["new_wins_share"] for a in ARMS}
        mg = {a: cell["arms"][a]["summary"]["mean_margin"] for a in ARMS}
        row = {"gap1": cell["gap1"], "gap2": cell["gap2"],
               "share": sh, "margin": mg, "recovery": cell["recovery"]}
        table.append(row)
        if sh["oracle_redirect"] < 0.95:
            redirect_ok = False
        if sh["oracle_reverse"] > sh["baseline"]:
            reverse_ok = False
        if cell["gap2"] >= 8192 and sh["baseline"] < 0.95:
            baseline_fail_big = True
        log(f"summary g1={cell['gap1']:6d} g2={cell['gap2']:6d}: "
            + " ".join(f"{a}={sh[a]:.2f}" for a in ARMS))

    results["summary"] = table
    results["decision"] = {
        "u1_replicated_big_gap": baseline_fail_big,
        "redirect_newer_wins_ge_095_every_cell": redirect_ok,
        "reverse_never_beats_baseline": reverse_ok,
        "verdict": ("PASS: sidecar+overlay oracle restores newer-wins"
                    if redirect_ok and reverse_ok else
                    "FAIL: see per-cell table"),
    }
    with open(RESULTS, "w") as f:
        json.dump(results, f, indent=2)
    restore_overlay()
    log("DECISION: " + json.dumps(results["decision"]))
    log("wrote " + str(RESULTS))


if __name__ == "__main__":
    main()
