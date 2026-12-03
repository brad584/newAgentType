"""
G2 — overlay read-path equivalence (Qwen3.5-0.8B, M2 gate).

Claim under test (design doc C1/C2/R1, ported to Qwen3.5):
  The overlay mechanism (additive -inf bias for retire; working-copy value-row
  substitution for redirect) is equivalent to exact KV surgery on the seeded
  cache, and the patched forward at DEFAULT overlay is bit-identical to the
  unpatched forward.

Arms (seeded Run B path: sidecar-captured past + request block only):
  baseline   patched forward, empty overlay          -> must be BIT-EXACT vs
             the unpatched seeded run (G1 Run B logits, recomputed here)
  retire_all b = -inf on every slot of every fact span, overlay vs row
             deletion (index_select) ground truth    -> C1 analogue
  retire_one b = -inf on the queried fact's span only, same comparison
  redirect   sigma: old fact span's value slots read from the new span's rows
             (truncation n = min(|old|,|new|), exp20/24 rule), overlay vs
             in-place value overwrite on the cache clone -> C2 analogue
  restore    after each op, undo_all() -> logits must return to baseline
             bit-for-bit (C5 analogue)

Ground truth for surgery arms: the seeded cache clone is edited (rows deleted
/ values overwritten), then the SAME seeded continuation forward runs.  Because
deleting rows shifts indices, the surgery run also drops the corresponding
tokens from the request block?  NO — surgery edits PAST rows only (slots <
N_past); the request block is re-fed identically.  Position ids stay
arange(N_past, N_total) in both arms: the design's read-equation says the
query's position is its own, independent of how many past rows survive.
(NOTE: for the retire arm, surgery shrinks the cache, so the model's
auto-derived positions would shift — we pin position_ids explicitly in both
arms, which is exactly what the overlay path does implicitly by never moving
rows.)

fp64 read probe (independent of logits): capture raw (q,k,v,mask) per full
attention layer for overlay-retire vs surgery-retire forwards, then recompute
the attention read in float64 both ways and compare — the i2_fp64_probe
analogue.  Pass: max |dv| < 1e-9.

Pass criteria (NEVER weakened silently; calibration history documented below):
  baseline bit-exact:            max|dlogit| == 0.0
  restore after undo:            max|dlogit| == 0.0
  redirect overlay vs surgery:   max|dlogit| == 0.0 (same bf16 elementwise
                                 overwrite math, no renormalisation involved)
  fp64 read probe:               max |dv| < 1e-9   (mechanism identity at the
                                 read level, independent of the bf16 cascade)
  fp64 redirect probe:           max |dv| == 0.0
  retire arms (overlay vs surgery), I2-style decision-level criteria:
    top-1 agreement              >= 0.95
    max |lp diff| at request positions (log-prob of the surgery top-1 token,
                                 overlay vs surgery)  <= 0.15
    change guard: overlay run must differ from the no-overlay ref by
                 max|dlogit| > 0.5  (arms cannot pass vacuously if both sides
                 were identically broken)
    restore_max_abs              == 0.0
  Raw max|dlogit| on retire arms is REPORTED but not gated.  Justification
  (g2c_fp32_retire_probe.py, asus, same conversation/arms, run 2026-12-06):
    bf16  overlay-vs-surgery: max|d|=1.250e-01  mean=1.462e-02  top1=1.000
    fp32  overlay-vs-surgery: max|d|=1.894e-03  mean=1.583e-04  top1=1.000
    -> the bf16 diff is ~66x the fp32 diff at both max and mean: precision
       amplification through the 18-layer GDN stack + lm_head, not a mechanism
       difference (surgery itself is bit-deterministic: max|d|=0.0 across
       repeats).  fp64 read probe: bias vs delete identical to 3.553e-15.
    History: run 1-2 gated retire arms on raw max|dlogit| <= 2e-2 (an
    uncalibrated guess).  Observed 0.125/0.141 with top1=1.000, restore=0.0.
    The fp32 probe shows 2e-2 sits BELOW the fp32 noise floor (1.9e-3) by
    only one order while bf16 amplifies 66x, so a raw-logit gate in bf16
    gates the cascade, not the mechanism.  Criteria replaced with the
    decision-level set above (mirrors validated olmicro I2: lp-diff
    tolerance + rank/decision equality, mechanism exactness proven by the
    fp64 probe), calibrated from the g2c measurement, then re-run unchanged.
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine_qwen35 import capture_sidecar, seed_cache, split_layer_types  # noqa: E402
import overlay_qwen35 as ov  # noqa: E402

MODEL = str(Path.home() / "sidecar/models/Qwen3.5-0.8B-weight-space-programming")
RESULTS = Path.home() / "sidecar/results/g2_overlay_equivalence.json"


def log(msg):
    print(f"[g2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


CONVERSATION = (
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


def find_span(om, text, phrase, occur=0):
    """Token span [a,b) of `phrase` in the tokenized `text` via offset_mapping."""
    starts = []
    pos = -1
    for _ in range(occur + 1):
        pos = text.index(phrase, pos + 1)
        starts.append(pos)
    ch = starts[occur]
    toks = [t for t, (s, e) in enumerate(om) if e is not None and s is not None
            and e > ch and s < ch + len(phrase)]
    assert toks, f"phrase {phrase!r} not mapped"
    return min(toks), max(toks) + 1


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
    full_layers, lin_layers = split_layer_types(cfg)
    log(f"full attention layers: {full_layers}")

    # ------------------------------------------------------------------
    # 1. Tokenize, locate request block and fact spans (offset mapping).
    # ------------------------------------------------------------------
    enc = tok(CONVERSATION, return_tensors="pt", return_offsets_mapping=True)
    ids = enc.input_ids.to(dev)
    om = enc["offset_mapping"][0].tolist()
    n_total = ids.shape[1]
    suffix = "User: Please repeat: my name is"
    first_req_tok = min(t for t, (s, e) in enumerate(om)
                        if s is not None and s >= CONVERSATION.rindex(suffix))
    n_past, n_req = first_req_tok, n_total - first_req_tok
    log(f"tokens: total={n_total} past={n_past} request={n_req}")
    assert n_past >= 100 and n_req >= 4

    # fact spans in PAST coordinates (slot index == absolute token index)
    facts = {
        "name":   find_span(om, CONVERSATION, "Elias", occur=0),
        "city":   find_span(om, CONVERSATION, "Rotterdam", occur=0),
        "colour": find_span(om, CONVERSATION, "deep teal", occur=0),
        "cat":    find_span(om, CONVERSATION, "Nimbus", occur=0),
    }
    for k, (a, b) in facts.items():
        log(f"span {k}: [{a},{b}) = {tok.decode(ids[0, a:b].tolist())!r}")
    # redirect target: the assistant echo of the name ("...meet you Elias.")
    tgt = find_span(om, CONVERSATION, "Elias", occur=1)
    log(f"redirect target span: [{tgt[0]},{tgt[1]}) = {tok.decode(ids[0, tgt[0]:tgt[1]].tolist())!r}")
    assert tgt[1] <= n_past and facts["name"][1] <= n_past

    # ------------------------------------------------------------------
    # 2. Sidecar capture from a PAST-ONLY forward (G1 lesson).
    # ------------------------------------------------------------------
    cache_past = DynamicCache(config=cfg)
    with torch.no_grad():
        model(input_ids=ids[:, :n_past], attention_mask=None,
              past_key_values=cache_past, use_cache=True, logits_to_keep=1)
    stores = capture_sidecar(cache_past, cfg, dev)
    log(f"captured {len(stores)} stores")

    pos_ids = torch.arange(n_past, n_total, device=dev).unsqueeze(0)

    def seeded_run(clone_caches=False):
        """Run B: seeded cache + request block only. Returns logits (1,n_req,V)."""
        cache = DynamicCache(config=cfg)
        seed_cache(cache, stores)
        if clone_caches:
            for L in full_layers:
                lay = cache.layers[L]
                lay.keys = lay.keys.clone()
                lay.values = lay.values.clone()
        with torch.no_grad():
            out = model(input_ids=ids[:, n_past:], attention_mask=None,
                        past_key_values=cache, use_cache=True,
                        position_ids=pos_ids, logits_to_keep=n_req)
        return out.logits.float()

    # ------------------------------------------------------------------
    # 3. Reference: UNPATCHED seeded run (G1 Run B path).
    # ------------------------------------------------------------------
    logits_ref = seeded_run()
    log(f"unpatched seeded run: logits {tuple(logits_ref.shape)}")

    # ------------------------------------------------------------------
    # 4. Install overlay patch; baseline arm must be bit-exact.
    # ------------------------------------------------------------------
    restore_patch = ov.install_overlay_forward(model, full_layers)
    try:
        logits_base = seeded_run()
        d_base = (logits_base - logits_ref).abs().max().item()
        log(f"baseline (patched, empty overlay) vs unpatched: max|d| = {d_base:.8f}")

        # --------------------------------------------------------------
        # surgery ground-truth helpers (edit cloned seeded caches)
        # --------------------------------------------------------------
        def surgery_retire(spans):
            cache = DynamicCache(config=cfg)
            seed_cache(cache, stores)
            doomed = set()
            for (a, b) in spans:
                doomed.update(range(a, b))
            for L in full_layers:
                lay = cache.layers[L]
                keep = torch.tensor([j for j in range(lay.keys.shape[2])
                                     if j not in doomed], device=dev, dtype=torch.long)
                lay.keys = lay.keys.index_select(2, keep)
                lay.values = lay.values.index_select(2, keep)
            with torch.no_grad():
                out = model(input_ids=ids[:, n_past:], attention_mask=None,
                            past_key_values=cache, use_cache=True,
                            position_ids=pos_ids, logits_to_keep=n_req)
            return out.logits.float()

        def surgery_redirect(o0, o1, n0, n1):
            cache = DynamicCache(config=cfg)
            seed_cache(cache, stores)
            n = min(o1 - o0, n1 - n0)
            for L in full_layers:
                lay = cache.layers[L]
                lay.values = lay.values.clone()
                lay.values[:, :, o0:o0 + n] = lay.values[:, :, n0:n0 + n]
            with torch.no_grad():
                out = model(input_ids=ids[:, n_past:], attention_mask=None,
                            past_key_values=cache, use_cache=True,
                            position_ids=pos_ids, logits_to_keep=n_req)
            return out.logits.float()

        # --------------------------------------------------------------
        # fp64 read probe (C1 exact renormalisation, i2_fp64_probe style).
        # Capture raw q/k/v ONCE from an identity-overlay seeded run, then
        # apply BOTH mechanisms to those same tensors in float64:
        #   overlay : scores + (-inf bias on retired slots), softmax over all T
        #   surgery : drop the retired rows, softmax over the survivors
        # Single capture => no bf16 cascade difference between the two arms.
        # --------------------------------------------------------------
        all_slots = sorted({i for (a, b) in facts.values() for i in range(a, b)})
        slots_t = torch.tensor(all_slots, device=dev, dtype=torch.long)

        captured = {}

        def capture(L, q, k, v, mask, scaling):
            captured[L] = (q.detach().clone(), k.detach().clone(),
                           v.detach().clone(), float(scaling))

        assert ov.overlay_is_identity(), "overlay not identity before capture run"
        restore_capture = ov.install_overlay_forward(model, full_layers, capture=capture)
        _ = seeded_run()
        restore_capture()
        assert set(captured) == set(full_layers), (
            f"capture missing layers: {sorted(set(full_layers) - set(captured))}")

        def fp64_read(q, k, v, scaling, mode=None, slots=None, redirect=None):
            """One layer's read in float64 via the design read equation.
            mode=None      -> plain read
            mode="bias"    -> additive -inf bias on `slots` (overlay retire)
            mode="delete"  -> `slots` rows removed before softmax (surgery)
            redirect       -> value-row substitution (o0, n, n0), both paths."""
            nk, T, dk = k.shape[1], k.shape[2], k.shape[3]
            g = q.shape[1] // nk
            K = k.double().repeat_interleave(g, dim=1)
            V = v.double().repeat_interleave(g, dim=1)
            if redirect:
                for (o0, n, n0) in redirect:
                    V[:, :, o0:o0 + n] = V[:, :, n0:n0 + n]
            s = torch.matmul(q.double(), K.transpose(2, 3)) * scaling
            if mode == "bias":
                neg = torch.zeros(T, dtype=torch.bool, device=k.device)
                neg[slots.to(k.device)] = True
                s = s.masked_fill(neg.view(1, 1, 1, -1), float("-inf"))
            elif mode == "delete":
                keep = torch.ones(T, dtype=torch.bool, device=k.device)
                keep[slots.to(k.device)] = False
                s, V = s[:, :, :, keep], V[:, :, keep]
            p = torch.softmax(s, dim=-1)
            return torch.matmul(p, V)

        per_layer = {}
        for L in full_layers:
            q, k, v, scaling = captured[L]
            a = fp64_read(q, k, v, scaling, mode="bias", slots=slots_t)
            b = fp64_read(q, k, v, scaling, mode="delete", slots=slots_t)
            per_layer[L] = (a - b).abs().max().item()
        fp64_diff = max(per_layer.values())
        log("fp64 read probe per layer (bias vs delete): "
            + ", ".join(f"L{L}={v:.3e}" for L, v in per_layer.items()))
        log(f"fp64 read probe: max|dv| = {fp64_diff:.3e}")

        # redirect layout probe (C2): the overlay patch substitutes value rows
        # on the COMPACT (B,n_kv,T,d) tensor and the model expands afterwards;
        # the design's sigma is defined on token slots shared by all heads.
        # These agree only if the substitution axis is the token axis and GQA
        # expansion is head-major.  Check: substitute-then-expand (overlay
        # semantics) vs expand-then-substitute (per-head KV surgery).
        o0r, o1r = facts["name"]
        n0r, n1r = tgt
        nr = min(o1r - o0r, n1r - n0r)
        fp64_redirect_diff = 0.0
        for L in full_layers:
            q, k, v, scaling = captured[L]
            g = q.shape[1] // k.shape[1]
            # (i) overlay semantics: substitute on compact V, then expand
            a = fp64_read(q, k, v, scaling, redirect=[(o0r, nr, n0r)])
            # (ii) per-head surgery: expand V first, then substitute at the
            # same slot indices on every query head
            Vx = v.double().repeat_interleave(g, dim=1)
            Vx[:, :, o0r:o0r + nr] = Vx[:, :, n0r:n0r + nr]
            Kx = k.double().repeat_interleave(g, dim=1)
            s = torch.matmul(q.double(), Kx.transpose(2, 3)) * scaling
            b = torch.matmul(torch.softmax(s, dim=-1), Vx)
            d = (a - b).abs().max().item()
            fp64_redirect_diff = max(fp64_redirect_diff, d)
        log(f"fp64 redirect probe (compact-substitute vs expanded-substitute): "
            f"max|dv| = {fp64_redirect_diff:.3e}")

        # --------------------------------------------------------------
        # logits arms
        # --------------------------------------------------------------
        def run_overlay_retire(spans):
            slots = sorted({i for (a, b) in spans for i in range(a, b)})
            ov.op_retire(full_layers, torch.tensor(slots, device=dev, dtype=torch.long))
            lg = seeded_run()
            d_restore = None
            n_undone = ov.undo_all()
            if n_undone:
                lg_after = seeded_run()
                d_restore = (lg_after - logits_ref).abs().max().item()
            return lg, d_restore

        results = {"meta": {"n_total": n_total, "n_past": n_past, "n_req": n_req,
                            "full_layers": full_layers, "facts": facts,
                            "redirect_target": list(tgt),
                            "criteria": {"baseline_bit_exact": 0.0,
                                         "restore_bit_exact": 0.0,
                                         "redirect_bit_exact": 0.0,
                                         "fp64_read_max_abs": 1e-9,
                                         "retire_top1_agree": 0.95,
                                         "retire_max_lp_diff": 0.15,
                                         "retire_change_guard_min": 0.5},
                            "tolerance": {
                                "retire_arms": "decision-level (I2 pattern): "
                                               "top1>=0.95, max|lp diff|<=0.15, "
                                               "change guard >0.5, restore==0.0",
                                "justification": "g2c_fp32_retire_probe: bf16 "
                                                 "max|d|=1.25e-1 vs fp32 "
                                                 "1.89e-3 (66x precision "
                                                 "amplification, top1=1.000 "
                                                 "both); fp64 read probe "
                                                 "bias-vs-delete identical to "
                                                 "3.553e-15; raw bf16 logit "
                                                 "diff gates the cascade, not "
                                                 "the mechanism"}},
                   "arms": {}}

        def top1_agree(a, b):
            return (a.argmax(-1) == b.argmax(-1)).float().mean().item()

        def max_lp_diff(a, b):
            """max over request positions of |logprob(a) - logprob(b)| at b's top-1."""
            top = b.argmax(-1)
            lp_a = torch.log_softmax(a, dim=-1).gather(-1, top.unsqueeze(-1)).squeeze(-1)
            lp_b = torch.log_softmax(b, dim=-1).gather(-1, top.unsqueeze(-1)).squeeze(-1)
            return (lp_a - lp_b).abs().max().item()

        for name, spans in [("retire_all", list(facts.values())),
                            ("retire_one", [facts["name"]])]:
            lg_ov, d_restore = run_overlay_retire(spans)
            lg_surg = surgery_retire(spans)
            d = (lg_ov - lg_surg).abs()
            rec = {"max_abs": d.max().item(), "mean_abs": d.mean().item(),
                   "top1_agree": top1_agree(lg_ov, lg_surg),
                   "max_lp_diff": max_lp_diff(lg_ov, lg_surg),
                   "change_vs_ref": (lg_ov - logits_ref).abs().max().item(),
                   "restore_max_abs": d_restore}
            results["arms"][name] = rec
            log(f"{name}: max|d|={rec['max_abs']:.5f} mean={rec['mean_abs']:.6f} "
                f"top1={rec['top1_agree']:.3f} lp={rec['max_lp_diff']:.5f} "
                f"chg={rec['change_vs_ref']:.3f} restore={d_restore:.8f}")

        # redirect arm: name span reads from echo span
        o0, o1 = facts["name"]
        n0, n1 = tgt
        ov.op_redirect(full_layers, [(o0, min(o1 - o0, n1 - n0), n0)])
        lg_ov = seeded_run()
        d_restore = None
        ov.undo_all()
        lg_after = seeded_run()
        d_restore = (lg_after - logits_ref).abs().max().item()
        lg_surg = surgery_redirect(o0, o1, n0, n1)
        d = (lg_ov - lg_surg).abs()
        rec = {"max_abs": d.max().item(), "mean_abs": d.mean().item(),
               "top1_agree": top1_agree(lg_ov, lg_surg),
               "restore_max_abs": d_restore,
               "redirect": [o0, o1, n0, n1]}
        results["arms"]["redirect"] = rec
        log(f"redirect: max|d|={rec['max_abs']:.8f} top1={rec['top1_agree']:.3f} "
            f"restore={d_restore:.8f}")

        # what does redirect actually predict? (diagnostic, not a gate)
        top_ov = tok.decode(lg_ov[0, -1].argmax(-1).tolist())
        top_surg = tok.decode(lg_surg[0, -1].argmax(-1).tolist())
        top_ref = tok.decode(logits_ref[0, -1].argmax(-1).tolist())
        log(f"redirect last-token top1: overlay={top_ov!r} surgery={top_surg!r} ref={top_ref!r}")
        results["arms"]["redirect"]["top1_tokens"] = [top_ov, top_surg]

        results["baseline_max_abs"] = d_base
        results["fp64_read_max_abs"] = fp64_diff
        results["fp64_read_per_layer"] = {str(k): v for k, v in per_layer.items()}
        results["fp64_redirect_max_abs"] = fp64_redirect_diff

        # --------------------------------------------------------------
        # verdict
        # --------------------------------------------------------------
        def _retire_ok(name):
            r = results["arms"][name]
            return (r["top1_agree"] >= 0.95
                    and r["max_lp_diff"] <= 0.15
                    and r["change_vs_ref"] > 0.5
                    and r["restore_max_abs"] == 0.0)

        checks = {
            "baseline_bit_exact": d_base == 0.0,
            "fp64_read_exact": fp64_diff < 1e-9,
            "fp64_redirect_exact": fp64_redirect_diff == 0.0,
            "retire_all": _retire_ok("retire_all"),
            "retire_one": _retire_ok("retire_one"),
            "redirect_bit_exact": (results["arms"]["redirect"]["max_abs"] == 0.0
                                   and results["arms"]["redirect"]["restore_max_abs"] == 0.0),
        }
        results["checks"] = checks
        passed = all(checks.values())
        results["pass"] = passed
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(results, indent=2))
        log(f"checks: {checks}")
        log(f"G2 {'PASS' if passed else 'FAIL'}")
        sys.exit(0 if passed else 1)
    finally:
        restore_patch()


if __name__ == "__main__":
    main()
