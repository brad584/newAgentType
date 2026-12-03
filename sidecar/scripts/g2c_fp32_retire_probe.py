"""
G2c — decisive probe: is the bf16 retire-arm logits diff (0.125) accumulation
noise amplified by the GDN stack, or a real mechanism difference?

Loads the model in fp32, replays the G2 retire_all arm (overlay -inf bias vs
cache row deletion) and reports max|dlogit|.  Expect ~1e-4 (olmicro I2 fp32
retire diffs were 7e-5..3.5e-4) if the bf16-amplification story is true.
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine_qwen35 import capture_sidecar, seed_cache, split_layer_types  # noqa: E402
import overlay_qwen35 as ov  # noqa: E402

MODEL = str(Path.home() / "sidecar/models/Qwen3.5-0.8B-weight-space-programming")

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
SPANS = [(5, 6), (10, 11), (58, 60), (66, 67)]  # verified in G2 runs 1-2


def log(msg):
    print(f"[g2c {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from transformers.cache_utils import DynamicCache

    torch.manual_seed(0)
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = tok(CONVERSATION, return_tensors="pt", return_offsets_mapping=True)
    ids_cpu = enc.input_ids
    n_total = ids_cpu.shape[1]
    suffix = "User: Please repeat: my name is"
    om = enc["offset_mapping"][0].tolist()
    first_req_tok = min(t for t, (s, e) in enumerate(om)
                        if s is not None and s >= CONVERSATION.rindex(suffix))
    n_past, n_req = first_req_tok, n_total - first_req_tok

    for dtype in (torch.float32, torch.bfloat16):
        log(f"=== dtype {dtype} ===")
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL, dtype=dtype, attn_implementation="eager").to(dev)
        model.eval()
        cfg = model.config
        full_layers, _ = split_layer_types(cfg)
        ids = ids_cpu.to(dev)
        pos_ids = torch.arange(n_past, n_total, device=dev).unsqueeze(0)

        cache_past = DynamicCache(config=cfg)
        with torch.no_grad():
            model(input_ids=ids[:, :n_past], attention_mask=None,
                  past_key_values=cache_past, use_cache=True, logits_to_keep=1)
        stores = capture_sidecar(cache_past, cfg, dev)

        def seeded_run():
            cache = DynamicCache(config=cfg)
            seed_cache(cache, stores)
            with torch.no_grad():
                out = model(input_ids=ids[:, n_past:], attention_mask=None,
                            past_key_values=cache, use_cache=True,
                            position_ids=pos_ids, logits_to_keep=n_req)
            return out.logits.float()

        ref = seeded_run()  # clean store (post-fix)

        def surgery_retire():
            cache = DynamicCache(config=cfg)
            seed_cache(cache, stores)
            doomed = set()
            for (a, b) in SPANS:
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

        # determinism control: same surgery twice
        s1, s2 = surgery_retire(), surgery_retire()
        log(f"surgery determinism: max|d| = {(s1 - s2).abs().max().item():.3e}")

        restore_patch = ov.install_overlay_forward(model, full_layers)
        try:
            slots = torch.tensor(sorted({i for (a, b) in SPANS for i in range(a, b)}),
                                 device=dev, dtype=torch.long)
            ov.op_retire(full_layers, slots)
            o1 = seeded_run()
            n_undo = ov.undo_all()
            base = seeded_run()  # store still clean; overlay empty
            log(f"undo_all = {n_undo}; restore vs ref: "
                f"max|d| = {(base - ref).abs().max().item():.3e}")
        finally:
            restore_patch()
            ov.clear_overlay()

        d_os = (o1 - s1).abs()
        d_or = (o1 - ref).abs()
        a_o, a_s = o1.argmax(-1), s1.argmax(-1)
        t1_os = (a_o == a_s).float().mean().item()
        # decision-level: log-prob of the surgery top-1 token, per request position
        lp_o = torch.log_softmax(o1, dim=-1).gather(-1, a_s.unsqueeze(-1)).squeeze(-1)
        lp_s = torch.log_softmax(s1, dim=-1).gather(-1, a_s.unsqueeze(-1)).squeeze(-1)
        lp_diff = (lp_o - lp_s).abs()
        # top-5 set overlap
        k = 5
        top5_o = o1.topk(k, dim=-1).indices
        top5_s = s1.topk(k, dim=-1).indices
        # per-position: for each of o1's top-k, is it in s1's top-k?
        overlap = ((top5_o.unsqueeze(-1) == top5_s.unsqueeze(-2)).any(-1)
                   .float().sum().item() / (top5_o.shape[0] * top5_o.shape[1] * k))
        log(f"overlay vs surgery: max|d| = {d_os.max().item():.3e} "
            f"mean = {d_os.mean().item():.3e} top1 = {t1_os:.3f}")
        log(f"  decision-level: max|lp(top1_s) diff| = {lp_diff.max().item():.3e} "
            f"mean = {lp_diff.mean().item():.3e}  top5 overlap = {overlap:.4f}")
        log(f"overlay vs ref    : max|d| = {d_or.max().item():.3e} "
            f"mean = {d_or.mean().item():.3e}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
