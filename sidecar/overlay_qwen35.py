"""
M2 — overlay read path (Qwen3.5-0.8B): "mutate the read, not the store".

Design doc (docs/resources/Sidecar management interface design and maths.md),
read equation per full_attention layer:

    s_i = tau * <q, k_i> + b_i        b_i in R u {-inf}, per TOKEN, head-shared
    p_i = softmax(s)_i
    o   = sum_i p_i * v_{sigma(i)}    sigma: {1..N} -> {1..N}, sparse redirect

Control ops implemented here touch NOTHING but the read:
  retire  -> b_i = -inf on a set of slots (softmax renormalises over the rest)
  redirect-> value rows substituted in a WORKING COPY of V (stored rows intact)
  restore -> event log replays previous overlay state in reverse (bit-for-bit)

Injection point — VERIFIED on asus, transformers 5.15.1,
transformers/models/qwen3_5/modeling_qwen3_5.py:
  * eager_attention_forward @ line 604 — module-level function; body adds
    `attention_mask` to attn_weights before the softmax and returns
    (attn_output, attn_weights).  Additive float mask == the design's bias b.
  * call site 1: line 683, Qwen3_5Attention.forward — `module` is the
    Qwen3_5Attention instance, which sets self.layer_idx in __init__ (~634).
  * call site 2: line 923, Qwen3_5VisionAttention.forward — that class has NO
    layer_idx attribute (verified: __init__ sets num_key_value_groups=1 only),
    and text prompts bypass the vision tower (G0/G1).  The getattr guard below
    excludes it regardless.

Slot indexing: inside a forward, `key`/`value` are (B, n_kv, T, d) where
T = (rows already in the cache) + (rows this call appends).  For a seeded
continuation run that means slot index i == absolute conversation token index
for i < N_seed, and N_seed + j for the j-th token of the new request.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Callable

import torch

MODELING_MODULE = "transformers.models.qwen3_5.modeling_qwen3_5"


# ---------------------------------------------------------------------------
# overlay state
# ---------------------------------------------------------------------------
@dataclass
class LayerOverlay:
    """Per-layer read state.  Empty == identity read (design R1 no-op)."""

    retire: torch.Tensor | None = None            # LongTensor of slot indices
    redirect: list[tuple[int, int, int]] = field(default_factory=list)
    # redirect entries (o0, n, n0): value rows [o0, o0+n) read from rows
    # [n0, n0+n).  Truncation rule n = min(|old span|, |new span|) — exp20/24.

    def is_identity(self) -> bool:
        return self.retire is None and not self.redirect

    def clone(self) -> "LayerOverlay":
        return LayerOverlay(
            retire=None if self.retire is None else self.retire.clone(),
            redirect=list(self.redirect),
        )


# layer_idx -> LayerOverlay  (module-global, consumed by the patched forward)
OVERLAY: dict[int, LayerOverlay] = {}

# undo log: list of (layer_idx, previous LayerOverlay | None)
_EVENT_LOG: list[tuple[int, LayerOverlay | None]] = []


def _get(layer: int) -> LayerOverlay:
    ov = OVERLAY.get(layer)
    if ov is None:
        ov = LayerOverlay()
        OVERLAY[layer] = ov
    return ov


def _record(layer: int) -> None:
    prev = OVERLAY.get(layer)
    _EVENT_LOG.append((layer, None if prev is None else prev.clone()))


# ---------------------------------------------------------------------------
# control operations (read-side only)
# ---------------------------------------------------------------------------
def op_retire(layers, slots: torch.Tensor) -> None:
    """b = -inf on `slots` (LongTensor of slot indices) for each layer."""
    for L in layers:
        _record(L)
        ov = _get(L)
        cur = ov.retire
        ov.retire = slots if cur is None else torch.cat([cur, slots]).unique().sort().values


def op_redirect(layers, ops: list[tuple[int, int, int]]) -> None:
    """Append value-slot redirects (o0, n, n0) per layer."""
    for L in layers:
        _record(L)
        _get(L).redirect.extend(ops)


def op_soft_downweight(layers, beta: float) -> None:
    """Design-doc soft down-weight: uniform additive bias beta on ALL slots is
    a no-op after softmax, so the interface applies it only to a retired set
    being revived; modelled as removing -inf and adding beta on those slots."""
    for L in layers:
        _record(L)
        ov = _get(L)
        if ov.retire is not None:
            # not expressible as pure retire; store as explicit bias instead
            raise NotImplementedError(
                "soft down-weight needs a dense bias channel; M3+ scope")


def clear_overlay() -> None:
    OVERLAY.clear()
    _EVENT_LOG.clear()


def undo_last() -> bool:
    if not _EVENT_LOG:
        return False
    layer, prev = _EVENT_LOG.pop()
    if prev is None:
        OVERLAY.pop(layer, None)
    else:
        OVERLAY[layer] = prev
    return True


def undo_all() -> int:
    n = 0
    while undo_last():
        n += 1
    return n


def overlay_is_identity() -> bool:
    return all(ov.is_identity() for ov in OVERLAY.values())


# ---------------------------------------------------------------------------
# the patch
# ---------------------------------------------------------------------------
def install_overlay_forward(
    model: torch.nn.Module,
    attn_layers: list[int],
    capture: Callable | None = None,
) -> Callable[[], None]:
    """Replace the module-global eager_attention_forward with an overlay-aware
    wrapper.  With OVERLAY empty the wrapper is a pass-through (G2 checks this
    is bit-exact).

    capture(L, query, key, value, attention_mask, scaling), if given, is called
    with the RAW (pre-overlay) tensors and the layer's softmax scaling for
    layer L — used by the fp64 read probe.
    """
    mm = sys.modules[MODELING_MODULE]
    orig = mm.eager_attention_forward
    attn_set = set(attn_layers)

    def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        L = getattr(module, "layer_idx", None)
        if L in attn_set:
            if capture is not None:
                capture(L, query, key, value, attention_mask, scaling)
            ov = OVERLAY.get(L)
            if ov is not None and not ov.is_identity():
                if ov.retire is not None:
                    S, T = query.shape[2], key.shape[2]
                    bias = torch.zeros(1, 1, S, T, dtype=query.dtype, device=query.device)
                    bias[..., ov.retire.to(query.device)] = float("-inf")
                    attention_mask = bias if attention_mask is None else attention_mask + bias
                if ov.redirect:
                    value = value.clone()
                    for (o0, n, n0) in ov.redirect:
                        value[:, :, o0:o0 + n] = value[:, :, n0:n0 + n]
        return orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kw)

    mm.eager_attention_forward = wrapped

    def restore() -> None:
        mm.eager_attention_forward = orig

    return restore
