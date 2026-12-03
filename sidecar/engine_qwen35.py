"""Layer-managed memory sidecar engine for Qwen3.5-0.8B (Qwen3_5 hybrid).

Port of engine.py (olmicro) to the measured Qwen3.5 architecture. Every shape,
dtype, norm and recurrence below was verified against the installed
transformers 5.15.1 modeling_qwen3_5.py + cache_utils.py on asus (see
/memories/session/qwen35-phase.md). No guesses.

Measured architecture facts (Qwen3.5-0.8B, commit 2fc0636):
  - 24 hidden layers; layer_types: linear x3 then (linear x3, full) repeating.
    full_attention at layers [3,7,11,15,19,23]; linear_attention elsewhere.
  - full attention: 8 Q heads / 2 KV heads (GQA groups=4), head_dim 256,
    partial rotary width 64 (GLM-style), per-head q_norm/k_norm RMSNorm(256,
    eps 1e-6) with (1+w) weight, sigmoid output gate, scaling 256**-0.5.
    Cache (DynamicLayer): .keys/.values, shape (1, 2, T, 256) bf16, sequence
    dim = -2.  K stored POST-norm POST-RoPE; V stored raw.
  - linear attention (GatedDeltaNet): 16 value heads == 16 key heads (no GQA),
    head_k_dim=head_v_dim=128, conv kernel 4 over 6144 channels
    (= key_dim*2 + value_dim = 2048+2048+2048).
    Cache (LinearAttentionLayer): conv_states {0: (1,6144,4) bf16},
    recurrent_states {0: (1,16,128,128) fp32}.

Recurrent head (GatedDeltaNet), S in R^{H x dk x dv}, H=16, dk=dv=128, fp32.
Exact per-token recurrence (torch_recurrent_gated_delta_rule, verified):
    q_t = l2norm(q_raw_t, eps=1e-6) * (1/sqrt(dk))      # scale applied to q
    k_t = l2norm(k_raw_t, eps=1e-6)
    alpha_t = exp(g_t),  g_t = -exp(A_log) * softplus(a_t + dt_bias)   (in (0,1))
    beta_t  = sigmoid(b_t)
    S   <- alpha_t * S
    kv_mem = sum_k S[k,:] * k_t[k]                     # S^T k after decay
    u_t    = beta_t * (v_t - kv_mem)                   # correction
    S   <- S + k_t (x) u_t
    out_t = sum_k q_t[k] * S[k,:]                      # q already scaled
    G_t   = G_{t-1} + log alpha_t                      # decay clock
    append slot (k_t, u_t, G_t)
  Slot form:  S_t = sum_{i<=t} exp(G_t - G_i) k_i u_i^T

Attention head (full_attention layer), stored per KV head (2 heads, dk=dv=256):
    write:  append slot (k_t, v_t)   # k post-norm post-RoPE, v raw
    read:   GQA expand KV->Q (groups=4), softmax(q.k*scaling) over causal slots.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


# ---------------------------------------------------------------------------
# Linear-attention (GatedDeltaNet) store
# ---------------------------------------------------------------------------
@dataclass
class RecurrentStore:
    """Slot table + materialised S + conv state for one GDN layer (batched over
    the 16 value heads).  S is the fixed-size memory that fully summarises the
    past for a linear-attention layer, so seeding it reproduces the model."""

    n_heads: int
    dk: int
    dv: int
    device: torch.device
    conv_channels: int = 0                 # 6144 for Qwen3.5 GDN; 0 disables conv
    conv_kernel: int = 4
    dtype: torch.dtype = torch.float32
    S: torch.Tensor = field(init=False)          # (H, dk, dv) materialised read index
    G: torch.Tensor = field(init=False)          # (H,) decay clock (sum log alpha)
    slots_k: list = field(init=False, default_factory=list)   # per-token (H, dk) l2-normed
    slots_u: list = field(init=False, default_factory=list)   # per-token (H, dv) correction
    slots_g: list = field(init=False, default_factory=list)   # per-token (H,) clock AFTER step
    n_tokens: int = field(init=False, default=0)

    def __post_init__(self):
        self.S = torch.zeros(self.n_heads, self.dk, self.dv, device=self.device, dtype=self.dtype)
        self.G = torch.zeros(self.n_heads, device=self.device, dtype=self.dtype)
        # conv state (last conv_kernel raw mixed_qkv columns), cache dtype bf16
        self.conv_state: torch.Tensor | None = (
            torch.zeros(1, self.conv_channels, self.conv_kernel, device=self.device, dtype=torch.bfloat16)
            if self.conv_channels else None
        )
        # chunk-commit log (design note's chunk protocol)
        self.chunk_k: list = []
        self.chunk_v: list = []
        self.chunk_alpha: list = []
        self.chunk_beta: list = []

    # -- exact per-token step (matches torch_recurrent_gated_delta_rule) -----
    def write(self, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor):
        """One token step. k (H, dk) ALREADY l2-normalised, v (H, dv),
        alpha/beta (H,).  alpha = exp(g) in (0,1)."""
        self.S = self.S * alpha[:, None, None]
        kv_mem = torch.einsum("hdv,hd->hv", self.S, k)      # S^T k after decay
        u = beta[:, None] * (v - kv_mem)                    # correction
        self.S = self.S + torch.einsum("hd,hv->hdv", k, u)
        self.G = self.G + torch.log(alpha)
        self.slots_k.append(k)
        self.slots_u.append(u)
        self.slots_g.append(self.G.clone())
        self.n_tokens += 1

    def read(self, q_raw: torch.Tensor) -> torch.Tensor:
        """Exact linear read at one position: o = S^T (l2norm(q)*scale).
        q_raw (H, dk) pre-norm -> o (H, dv)."""
        q = self._prep_q(q_raw)
        return torch.einsum("hdv,hd->hv", self.S, q)

    def read_batch(self, q_all_raw: torch.Tensor) -> torch.Tensor:
        """Exact read for a chunk of queries against the FINAL state.
        q_all_raw (H, T, dk) -> (H, T, dv).  Only valid once the chunk's writes
        are committed (verification, not the in-chunk causal read)."""
        q = self._prep_q(q_all_raw)
        return torch.einsum("hdv,htd->htv", self.S, q)

    def _prep_q(self, q_raw: torch.Tensor) -> torch.Tensor:
        q = l2norm(q_raw.float(), dim=-1, eps=1e-6)
        return q * (1.0 / math.sqrt(self.dk))

    # -- chunk commit protocol (design note) --------------------------------
    def commit_chunk(self, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor,
                     beta: torch.Tensor, S_new: torch.Tensor):
        """Chunk-commit: the model ran its chunk kernel with initial_state = this
        store's S; S_new is the kernel's final state.  Replace S, advance the
        clock, append the chunk's raw (k,v,alpha,beta) to the log.
        k (T,H,dk) l2-normalised, v (T,H,dv), alpha/beta (T,H), S_new (H,dk,dv)."""
        T = k.shape[0]
        self.S = S_new.to(self.dtype)
        self.G = self.G + torch.log(alpha.to(self.dtype)).sum(dim=0)
        self.chunk_k.append(k.to(self.dtype))
        self.chunk_v.append(v.to(self.dtype))
        self.chunk_alpha.append(alpha.to(self.dtype))
        self.chunk_beta.append(beta.to(self.dtype))
        self.n_tokens += T

    def rebuild_S_from_slots(self) -> torch.Tensor:
        """S_rebuilt = sum_i exp(G - g_i) k_i u_i^T  (validates the slot form)."""
        K = torch.stack(self.slots_k, dim=1)   # (H, T, dk)
        U = torch.stack(self.slots_u, dim=1)   # (H, T, dv)
        g = torch.stack(self.slots_g, dim=1)   # (H, T)
        w = torch.exp(self.G[:, None] - g)     # (H, T)
        return torch.einsum("ht,htd,htv->hdv", w, K, U)

    def replay_chunk_log(self):
        """Recompute per-token slots (k,u,g) from the raw chunk-commit log."""
        self.slots_k, self.slots_u, self.slots_g = [], [], []
        S = torch.zeros(self.n_heads, self.dk, self.dv, device=self.device, dtype=self.dtype)
        G = torch.zeros(self.n_heads, device=self.device, dtype=self.dtype)
        for kc, vc, ac, bc in zip(self.chunk_k, self.chunk_v, self.chunk_alpha, self.chunk_beta):
            for t in range(kc.shape[0]):
                k, v, alpha, beta = kc[t], vc[t], ac[t], bc[t]
                S = S * alpha[:, None, None]
                kv_mem = torch.einsum("hdv,hd->hv", S, k)
                u = beta[:, None] * (v - kv_mem)
                S = S + torch.einsum("hd,hv->hdv", k, u)
                G = G + torch.log(alpha)
                self.slots_k.append(k)
                self.slots_u.append(u)
                self.slots_g.append(G.clone())
        return S

    # -- cache interop ------------------------------------------------------
    @classmethod
    def from_cache_layer(cls, layer, device: torch.device) -> "RecurrentStore":
        """Capture a store from a populated LinearAttentionLayer cache object.
        recurrent_states {0:(1,H,dk,dv)} fp32, conv_states {0:(1,C,k)} bf16."""
        rec = layer.recurrent_states[0]
        H, dk, dv = rec.shape[1], rec.shape[2], rec.shape[3]
        conv = layer.conv_states[0] if getattr(layer, "conv_states", None) else None
        store = cls(H, dk, dv, device,
                    conv_channels=(conv.shape[1] if conv is not None else 0),
                    conv_kernel=(conv.shape[-1] if conv is not None else 0),
                    dtype=torch.float32)
        store.S = rec[0].to(device=device, dtype=torch.float32).clone()
        if conv is not None:
            store.conv_state = conv.to(device=device).clone()
        return store

    def seed_cache_layer(self, layer) -> None:
        """Write this store's S + conv state into a fresh LinearAttentionLayer so
        the model continues exactly.  Sets the init/has_previous_state flags the
        GDN forward checks (has_previous_state -> use_precomputed_states).

        BUGFIX (G2 run 1): LinearAttentionLayer.update_recurrent_state does
        `recurrent_states[idx].copy_(new)` IN PLACE (cache_utils.py, "copy
        instead of assigning, to preserve the static address for cudagraphs").
        `self.S.unsqueeze(0)` is a VIEW of the store's own S, so without a
        clone every seeded forward overwrote the sidecar store with the
        post-request state.  AttentionStore is safe by contrast: DynamicLayer.
        update() rebinds via torch.cat and seed_cache_layer's torch.stack
        already allocates fresh tensors."""
        layer.recurrent_states[0] = self.S.unsqueeze(0).to(torch.float32).clone()
        layer.is_recurrent_states_initialized[0] = True
        if self.conv_state is not None:
            layer.conv_states[0] = self.conv_state.clone()
            layer.is_conv_states_initialized[0] = True
            layer.conv_kernel_size[0] = self.conv_kernel
        layer.has_previous_state[0] = True
        layer.record_past = False

    def save(self, path: str):
        def _cat(lst):
            return torch.stack(lst).cpu() if lst else None
        torch.save({
            "n_heads": self.n_heads, "dk": self.dk, "dv": self.dv,
            "conv_channels": self.conv_channels, "conv_kernel": self.conv_kernel,
            "S": self.S.cpu(), "G": self.G.cpu(),
            "conv_state": self.conv_state.cpu() if self.conv_state is not None else None,
            "slots_k": _cat(self.slots_k), "slots_u": _cat(self.slots_u),
            "slots_g": _cat(self.slots_g),
            "chunk_k": [c.cpu() for c in self.chunk_k],
            "chunk_v": [c.cpu() for c in self.chunk_v],
            "chunk_alpha": [c.cpu() for c in self.chunk_alpha],
            "chunk_beta": [c.cpu() for c in self.chunk_beta],
            "n_tokens": self.n_tokens,
        }, path)

    @classmethod
    def load(cls, path: str, device: torch.device) -> "RecurrentStore":
        d = torch.load(path, map_location="cpu", weights_only=False)
        store = cls(d["n_heads"], d["dk"], d["dv"], device,
                    conv_channels=d.get("conv_channels", 0),
                    conv_kernel=d.get("conv_kernel", 0))
        store.S = d["S"].to(device)
        store.G = d["G"].to(device)
        store.n_tokens = d["n_tokens"]
        if d.get("conv_state") is not None:
            store.conv_state = d["conv_state"].to(device)
        if d["slots_k"] is not None:
            store.slots_k = [t.to(device) for t in d["slots_k"]]
            store.slots_u = [t.to(device) for t in d["slots_u"]]
            store.slots_g = [t.to(device) for t in d["slots_g"]]
        store.chunk_k = [c.to(device) for c in d.get("chunk_k", [])]
        store.chunk_v = [c.to(device) for c in d.get("chunk_v", [])]
        store.chunk_alpha = [c.to(device) for c in d.get("chunk_alpha", [])]
        store.chunk_beta = [c.to(device) for c in d.get("chunk_beta", [])]
        return store


# ---------------------------------------------------------------------------
# Full-attention store (GQA)
# ---------------------------------------------------------------------------
@dataclass
class AttentionStore:
    """Slot log + exact/top-K softmax read for one full_attention layer.
    Stored per KV head (n_kv_heads=2, dk=dv=256); reads expand KV->Q via GQA."""

    n_kv_heads: int
    groups: int                    # n_q_heads // n_kv_heads (4 for Qwen3.5)
    dk: int
    dv: int
    device: torch.device
    scaling: float
    dtype: torch.dtype = torch.bfloat16   # match cache dtype for bit-exact seeding
    K_slots: list = field(init=False, default_factory=list)   # per-token (n_kv, dk)
    V_slots: list = field(init=False, default_factory=list)   # per-token (n_kv, dv)
    n_tokens: int = field(init=False, default=0)

    def __post_init__(self):
        self.K_buf: torch.Tensor | None = None   # (n_kv, T, dk)
        self.V_buf: torch.Tensor | None = None

    @property
    def n_q_heads(self) -> int:
        return self.n_kv_heads * self.groups

    def write(self, k: torch.Tensor, v: torch.Tensor):
        self.K_slots.append(k)
        self.V_slots.append(v)
        self.n_tokens += 1

    def write_chunk(self, k_all: torch.Tensor, v_all: torch.Tensor):
        """Bulk append.  k_all (T, n_kv, dk) post-norm post-RoPE, v_all (T, n_kv, dv) raw."""
        T = k_all.shape[0]
        self.K_slots.extend(k_all.unbind(0))
        self.V_slots.extend(v_all.unbind(0))
        self.n_tokens += T

    def _materialise(self):
        self.K_buf = torch.stack(self.K_slots, dim=1)  # (n_kv, T, dk)
        self.V_buf = torch.stack(self.V_slots, dim=1)

    def _expand(self, buf: torch.Tensor) -> torch.Tensor:
        """(n_kv, T, d) -> (n_q, T, d) via GQA repeat (matches repeat_kv)."""
        if self.groups == 1:
            return buf
        nk, T, d = buf.shape
        return buf[:, None, :, :].expand(nk, self.groups, T, d).reshape(nk * self.groups, T, d)

    # -- cache interop ------------------------------------------------------
    @classmethod
    def from_cache_layer(cls, layer, device: torch.device, groups: int) -> "AttentionStore":
        """Capture from a populated DynamicLayer: .keys/.values (1,n_kv,T,d) bf16."""
        K, V = layer.keys, layer.values
        _, n_kv, T, dk = K.shape
        dv = V.shape[-1]
        store = cls(n_kv, groups, dk, dv, device, scaling=dk ** -0.5, dtype=K.dtype)
        store.K_slots = [K[0, :, t, :].clone() for t in range(T)]
        store.V_slots = [V[0, :, t, :].clone() for t in range(T)]
        store.n_tokens = T
        return store

    def seed_cache_layer(self, layer) -> None:
        """Write stored K/V into a fresh DynamicLayer so the model continues
        exactly (update() will cat the new request's K/V on top).

        PERF (M3): torch.stack over 10^4-10^5 slot tensors per layer per seeded
        run is the dominant cost when scoring many questions from one capture.
        Reuse the materialised buffer when it is current.  Safe because
        DynamicLayer.update() REBINDS via torch.cat (never writes in place), so
        the buffer cannot be mutated by a seeded forward; callers that edit the
        seeded cache in place must clone first (see m3 reverse arm)."""
        if self.K_buf is None or self.V_buf is None or self.K_buf.shape[1] != self.n_tokens:
            self._materialise()
        K = self.K_buf.unsqueeze(0)                         # (1,n_kv,T,dk)
        V = self.V_buf.unsqueeze(0)
        layer.keys = K.to(layer.device if getattr(layer, "device", None) else K.device)
        layer.values = V.to(layer.keys.device)
        layer.is_initialized = True

    # -- exact reads (query tensors are per-Q-head, (n_q, S, dk)) -----------
    def read_exact_offset(self, q_all: torch.Tensor) -> torch.Tensor:
        """Exact causal read for a NEW request against a pre-seeded slot log.
        q_all (n_q, S, dk).  Slot j of the new request sees all N stored slots
        plus new slots 0..j.  Returns (n_q, S, dv)."""
        self._materialise()
        nq, S, dk = q_all.shape
        N = self.n_tokens - S
        assert N >= 0 and self.n_tokens == N + S
        Kb = self._expand(self.K_buf.float())   # (n_q, N+S, dk)
        Vb = self._expand(self.V_buf.float())
        logits = torch.einsum("htd,hnd->htn", q_all.float(), Kb) * self.scaling
        new_idx = torch.arange(S, device=q_all.device)[:, None]
        slot_idx = torch.arange(self.n_tokens, device=q_all.device)[None, :]
        disallowed = (slot_idx >= N + new_idx + 1) & (slot_idx >= N)
        logits = logits.masked_fill(disallowed[None], float("-inf"))
        p = torch.softmax(logits, dim=-1)
        return torch.einsum("htn,hnd->htd", p, Vb)

    def read_exact_causal(self, q_all: torch.Tensor, block: int = 512) -> torch.Tensor:
        """Full-sequence exact causal softmax read (equivalence reference).
        q_all (n_q, T, dk) -> (n_q, T, dv).  Blocked over queries."""
        self._materialise()
        nq, T, dk = q_all.shape
        Kb = self._expand(self.K_buf.float())
        Vb = self._expand(self.V_buf.float())
        outs = []
        sidx = torch.arange(T, device=q_all.device)[None, :]
        for t0 in range(0, T, block):
            t1 = min(T, t0 + block)
            qb = q_all[:, t0:t1].float()
            logits = torch.einsum("htd,hnd->htn", qb, Kb) * self.scaling
            qidx = torch.arange(t0, t1, device=q_all.device)[:, None]
            logits = logits.masked_fill((sidx > qidx)[None], float("-inf"))
            p = torch.softmax(logits, dim=-1)
            outs.append(torch.einsum("htn,hnd->htd", p, Vb))
        return torch.cat(outs, dim=1)

    def read_topk_causal(self, q_all: torch.Tensor, K: int, W: int = 0):
        """Full-sequence causal top-K read.  q_all (n_q,T,dk).
        Returns (out (n_q,T,dv), p_D (T,n_q), bound (T,n_q))."""
        self._materialise()
        nq, T, dk = q_all.shape
        N = self.n_tokens
        assert N >= T
        Kb = self._expand(self.K_buf.float())
        Vb = self._expand(self.V_buf.float())
        out = torch.zeros(nq, T, self.dv, device=q_all.device, dtype=torch.float32)
        p_D = torch.zeros(T, nq, device=q_all.device)
        bound = torch.zeros(T, nq, device=q_all.device)
        for t in range(T):
            n_avail = t + 1 + (N - T)
            logits = torch.einsum("hd,hnd->hn", q_all[:, t].float(), Kb[:, :n_avail]) * self.scaling
            k_eff = min(K, n_avail)
            keep = torch.zeros(nq, n_avail, device=q_all.device, dtype=torch.bool)
            keep.scatter_(1, torch.topk(logits, k_eff, dim=-1).indices, True)
            if W > 0:
                keep[:, max(0, n_avail - W):] = True
            p = torch.softmax(logits.masked_fill(~keep, float("-inf")), dim=-1)
            out[:, t] = torch.einsum("hn,hnd->hd", p, Vb[:, :n_avail])
            m = logits.max(dim=-1, keepdim=True).values
            e = torch.exp(logits - m)
            Z = e.sum(dim=-1)
            p_D[t] = 1.0 - (e * keep).sum(dim=-1) / Z
            if n_avail > k_eff:
                s_K = torch.topk(logits, k_eff, dim=-1).values[:, -1]
                bound[t] = (n_avail - k_eff) * torch.exp(s_K - m.squeeze(-1)) / (e * keep).sum(dim=-1)
        return out, p_D, bound

    def read_topk(self, q: torch.Tensor, K: int, W: int = 0):
        """Sidecar read at one position: top-K slots union hot tier (recent W).
        q (n_q, dk).  Returns (out (n_q,dv), max p_D, max bound)."""
        self._materialise()
        N = self.n_tokens
        Kb = self._expand(self.K_buf.float())
        Vb = self._expand(self.V_buf.float())
        logits = torch.einsum("hd,hnd->hn", q.float(), Kb) * self.scaling
        keep = torch.zeros(self.n_q_heads, N, device=q.device, dtype=torch.bool)
        k_eff = min(K, N)
        keep.scatter_(1, torch.topk(logits, k_eff, dim=-1).indices, True)
        if W > 0:
            keep[:, max(0, N - W):] = True
        p = torch.softmax(logits.masked_fill(~keep, float("-inf")), dim=-1)
        o = torch.einsum("hn,hnd->hd", p, Vb)
        with torch.no_grad():
            m = logits.max(dim=-1, keepdim=True).values
            e = torch.exp(logits - m)
            Z = e.sum(dim=-1)
            e_kept = e * keep
            p_D = 1.0 - e_kept.sum(dim=-1) / Z
            if N > k_eff:
                s_K = torch.topk(logits, k_eff, dim=-1).values[:, -1]
                sum_kept = (torch.exp(logits - m) * keep).sum(dim=-1)
                bound = (N - k_eff) * torch.exp(s_K - m.squeeze(-1)) / sum_kept
            else:
                bound = torch.zeros(self.n_q_heads, device=q.device)
        return o, float(p_D.max()), float(bound.max())

    def save(self, path: str):
        torch.save({
            "n_kv_heads": self.n_kv_heads, "groups": self.groups,
            "dk": self.dk, "dv": self.dv, "scaling": self.scaling,
            "K": torch.stack(self.K_slots).cpu() if self.K_slots else None,
            "V": torch.stack(self.V_slots).cpu() if self.V_slots else None,
            "n_tokens": self.n_tokens,
        }, path)

    @classmethod
    def load(cls, path: str, device: torch.device) -> "AttentionStore":
        d = torch.load(path, map_location="cpu", weights_only=False)
        store = cls(d["n_kv_heads"], d["groups"], d["dk"], d["dv"], device,
                    scaling=d["scaling"])
        store.n_tokens = d["n_tokens"]
        if d["K"] is not None:
            store.K_slots = [t.to(device) for t in d["K"]]
            store.V_slots = [t.to(device) for t in d["V"]]
        return store


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """Matches transformers/models/qwen3_5 l2norm (FLA-aligned)."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def split_layer_types(config) -> tuple[list[int], list[int]]:
    """Return (full_attn_layers, linear_attn_layers) from config.layer_types."""
    lt = config.get_text_config(decoder=True).layer_types
    full = [i for i, t in enumerate(lt) if t == "full_attention"]
    lin = [i for i, t in enumerate(lt) if t == "linear_attention"]
    return full, lin


def capture_sidecar(cache, config, device: torch.device) -> dict[int, object]:
    """Extract one store per layer from a populated DynamicCache after a full run."""
    full, lin = split_layer_types(config)
    stores: dict[int, object] = {}
    for L in full:
        stores[L] = AttentionStore.from_cache_layer(cache.layers[L], device, groups=4)
    for L in lin:
        stores[L] = RecurrentStore.from_cache_layer(cache.layers[L], device)
    return stores


def seed_cache(cache, stores: dict[int, object]) -> None:
    """Write sidecar stores into a fresh DynamicCache (same layer layout) so the
    model runs the new request with the past supplied by the sidecar."""
    for L, store in stores.items():
        store.seed_cache_layer(cache.layers[L])
