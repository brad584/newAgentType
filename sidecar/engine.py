"""The layer-managed memory sidecar: engine implementing the design note's interface.

One independent store per (layer, head). Stores are batched over heads for speed.

Recurrent head (Gated DeltaNet), repo convention S in R^{dk x dv}:
    write:  u_t = beta_t (v_t - alpha_t S_{t-1}^T k_t)
            S_t = alpha_t S_{t-1} + k_t u_t^T
            G_t = G_{t-1} + log alpha_t
            append slot (k_t, u_t, G_t)
    read:   o_t = S_t^T q_t          (exact; S is the materialised read index)

    Slot form (design note, transposed):  S_t = sum_i exp(G_t - G_i) k_i u_i^T

Attention head:
    write:  append slot (k_t, v_t, tau_t)
    read:   top-K by logit union hot tier (most recent W slots), softmax over that
            set, sum values.  Also returns the left-out softmax mass p_D and the
            note's bound  p_D <= (N-K) e^{s_(K)} / sum_{kept} e^{s_i}.

Everything here is fp32; the model keeps the decisions (projections, gates, norms).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


@dataclass
class RecurrentStore:
    """Slot table + materialised matrix S for one GDN layer (batched over heads)."""

    n_heads: int
    dk: int
    dv: int
    device: torch.device
    dtype: torch.dtype = torch.float32
    S: torch.Tensor = field(init=False)          # (H, dk, dv) materialised read index
    G: torch.Tensor = field(init=False)          # (H,) decay clock
    slots_k: list = field(init=False, default_factory=list)   # per-token (H, dk)
    slots_u: list = field(init=False, default_factory=list)   # per-token (H, dv)
    slots_g: list = field(init=False, default_factory=list)   # per-token (H,)
    n_tokens: int = field(init=False, default=0)

    def __post_init__(self):
        self.S = torch.zeros(self.n_heads, self.dk, self.dv, device=self.device, dtype=self.dtype)
        self.G = torch.zeros(self.n_heads, device=self.device, dtype=self.dtype)
        # chunk-commit log (design note's chunk protocol); per-token lists stay for
        # the decode path
        self.chunk_k: list = []
        self.chunk_v: list = []
        self.chunk_alpha: list = []
        self.chunk_beta: list = []

    def write(self, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor):
        """One token step. k (H, dk) l2-normalised, v (H, dv), alpha/beta (H,).

        Forms the correction u against the decayed state, updates S and G, appends the slot.
        """
        self.S = self.S * alpha[:, None, None]
        kv_mem = torch.einsum("hdv,hd->hv", self.S, k)      # S^T k after decay
        u = beta[:, None] * (v - kv_mem)                    # correction
        self.S = self.S + torch.einsum("hd,hv->hdv", k, u)
        self.G = self.G + torch.log(alpha)
        self.slots_k.append(k)
        self.slots_u.append(u)
        self.slots_g.append(self.G.clone())
        self.n_tokens += 1

    def read(self, q: torch.Tensor) -> torch.Tensor:
        """Exact linear read: o = S^T q.  q (H, dk) -> o (H, dv)."""
        return torch.einsum("hdv,hd->hv", self.S, q)

    def read_batch(self, q_all: torch.Tensor) -> torch.Tensor:
        """Exact linear read for a chunk of queries against the FINAL state.

        q_all: (H, T, dk) -> (H, T, dv).  Only valid when the chunk's writes have
        already been committed (used by the chunk protocol's verification, not by
        the in-chunk causal read, which the model's chunk kernel handles).
        """
        return torch.einsum("hdv,htd->htv", self.S, q_all)

    def commit_chunk(self, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor,
                     beta: torch.Tensor, S_new: torch.Tensor):
        """The design note's chunk-commit protocol for recurrent heads.

        The model ran its usual chunk kernel with initial_state = this store's S;
        S_new is the kernel's final state.  Commit: replace S, advance the clock,
        and append the chunk's raw (k, v, alpha, beta) to the slot log.  Per-token
        corrections u_i can be recomputed from the raw log when a rebuild or a
        targeted delete is needed (rebuild_S_from_chunk_log).

        k (T, H, dk) l2-normalised, v (T, H, dv), alpha/beta (T, H), S_new (H, dk, dv).
        """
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
        """Recompute per-token slots (k, u, g) from the raw chunk-commit log.

        The chunk protocol stores raw (k, v, alpha, beta) per chunk and the final
        S; this replays the exact recurrence over the log to recover each token's
        correction u_i and clock g_i, so the slot-form claim can be validated on
        the chunk path.  Fills slots_k/slots_u/slots_g.
        """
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

    def save(self, path: str):
        """Persist the whole store: slot/chunk logs + materialised S + clock G."""
        def _cat(lst):
            return torch.stack(lst).cpu() if lst else None
        torch.save({
            "n_heads": self.n_heads, "dk": self.dk, "dv": self.dv,
            "S": self.S.cpu(), "G": self.G.cpu(),
            "slots_k": _cat(self.slots_k),
            "slots_u": _cat(self.slots_u),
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
        store = cls(d["n_heads"], d["dk"], d["dv"], device)
        store.S = d["S"].to(device)
        store.G = d["G"].to(device)
        store.n_tokens = d["n_tokens"]
        if d["slots_k"] is not None:
            store.slots_k = [t.to(device) for t in d["slots_k"]]
            store.slots_u = [t.to(device) for t in d["slots_u"]]
            store.slots_g = [t.to(device) for t in d["slots_g"]]
        store.chunk_k = [c.to(device) for c in d.get("chunk_k", [])]
        store.chunk_v = [c.to(device) for c in d.get("chunk_v", [])]
        store.chunk_alpha = [c.to(device) for c in d.get("chunk_alpha", [])]
        store.chunk_beta = [c.to(device) for c in d.get("chunk_beta", [])]
        return store


@dataclass
class AttentionStore:
    """Slot log + exact/top-K softmax read for one full-attention layer (batched over heads)."""

    n_heads: int
    dk: int
    dv: int
    device: torch.device
    scaling: float
    dtype: torch.dtype = torch.float32
    K_slots: list = field(init=False, default_factory=list)   # per-token (H, dk)
    V_slots: list = field(init=False, default_factory=list)   # per-token (H, dv)
    n_tokens: int = field(init=False, default=0)

    def __post_init__(self):
        self.K_buf: torch.Tensor | None = None   # (H, T, dk) grown lazily
        self.V_buf: torch.Tensor | None = None

    def write(self, k: torch.Tensor, v: torch.Tensor):
        self.K_slots.append(k)
        self.V_slots.append(v)
        self.n_tokens += 1

    def write_chunk(self, k_all: torch.Tensor, v_all: torch.Tensor):
        """Bulk append a whole chunk.  k_all (T, H, dk), v_all (T, H, dv)."""
        T = k_all.shape[0]
        self.K_slots.extend(k_all.unbind(0))
        self.V_slots.extend(v_all.unbind(0))
        self.n_tokens += T

    def _materialise(self):
        self.K_buf = torch.stack(self.K_slots, dim=1)  # (H, T, dk)
        self.V_buf = torch.stack(self.V_slots, dim=1)

    def save(self, path: str):
        torch.save({
            "n_heads": self.n_heads, "dk": self.dk, "dv": self.dv,
            "scaling": self.scaling,
            "K": torch.stack(self.K_slots).cpu() if self.K_slots else None,
            "V": torch.stack(self.V_slots).cpu() if self.V_slots else None,
            "n_tokens": self.n_tokens,
        }, path)

    @classmethod
    def load(cls, path: str, device: torch.device) -> "AttentionStore":
        d = torch.load(path, map_location="cpu", weights_only=False)
        store = cls(d["n_heads"], d["dk"], d["dv"], device, scaling=d["scaling"])
        store.n_tokens = d["n_tokens"]
        if d["K"] is not None:
            store.K_slots = [t.to(device) for t in d["K"]]
            store.V_slots = [t.to(device) for t in d["V"]]
        return store

    def read_exact_offset(self, q_all: torch.Tensor) -> torch.Tensor:
        """Exact causal read for a NEW request against a pre-seeded slot log.

        q_all: (H, S, dk) queries of the new request.  Slot j of the new request
        is written before its own read, and sees all N stored slots plus new
        slots 0..j.  Returns (H, S, dv).
        """
        self._materialise()
        H, S, dk = q_all.shape
        N = self.n_tokens - S          # slots from the restored past
        assert N >= 0 and self.n_tokens == N + S
        logits = torch.einsum("htd,hnd->htn", q_all, self.K_buf) * self.scaling  # (H,S,N+S)
        # causal mask over the new-request block: query j may not see slots N+j+1..
        new_idx = torch.arange(S, device=q_all.device)[:, None]
        slot_idx = torch.arange(self.n_tokens, device=q_all.device)[None, :]
        disallowed = (slot_idx >= N + new_idx + 1) & (slot_idx >= N)
        logits = logits.masked_fill(disallowed[None], float("-inf"))
        p = torch.softmax(logits, dim=-1)
        return torch.einsum("htn,hnd->htd", p, self.V_buf)

    def read_exact_causal(self, q_all: torch.Tensor, block: int = 512) -> torch.Tensor:
        """Full-sequence exact causal softmax read (equivalence reference).

        q_all: (H, T, dk).  Returns (H, T, dv).  Slot t is written before the read at t.
        Blocked over queries: the full (H, T, T) logit tensor is 34 GB at T=32K.
        """
        self._materialise()
        H, T, dk = q_all.shape
        outs = []
        sidx = torch.arange(T, device=q_all.device)[None, :]
        for t0 in range(0, T, block):
            t1 = min(T, t0 + block)
            qb = q_all[:, t0:t1]
            logits = torch.einsum("htd,hnd->htn", qb, self.K_buf) * self.scaling  # (H,B,T)
            qidx = torch.arange(t0, t1, device=q_all.device)[:, None]
            logits = logits.masked_fill((sidx > qidx)[None], float("-inf"))
            p = torch.softmax(logits, dim=-1)
            outs.append(torch.einsum("htn,hnd->htd", p, self.V_buf))
        return torch.cat(outs, dim=1)

    def read_topk_causal(self, q_all: torch.Tensor, K: int, W: int = 0):
        """Full-sequence causal top-K read: position t sees only slots 0..t.

        q_all: (H, T, dk).  Returns (out (H, T, dv), p_D (T, H), bound (T, H)).
        """
        self._materialise()
        H, T, dk = q_all.shape
        N = self.n_tokens
        assert N >= T
        out = torch.zeros(H, T, self.dv, device=q_all.device, dtype=torch.float32)
        p_D = torch.zeros(T, H, device=q_all.device)
        bound = torch.zeros(T, H, device=q_all.device)
        for t in range(T):
            n_avail = t + 1 + (N - T)  # slots written before/at t (prompt offset if store pre-seeded)
            # per-token logits: the full (H,T,N) tensor is 34 GB at T=32K
            logits = torch.einsum("hd,hnd->hn", q_all[:, t], self.K_buf[:, :n_avail]) * self.scaling
            k_eff = min(K, n_avail)
            keep = torch.zeros(H, n_avail, device=q_all.device, dtype=torch.bool)
            keep.scatter_(1, torch.topk(logits, k_eff, dim=-1).indices, True)
            if W > 0:
                keep[:, max(0, n_avail - W):] = True
            p = torch.softmax(logits.masked_fill(~keep, float("-inf")), dim=-1)
            out[:, t] = torch.einsum("hn,hnd->hd", p, self.V_buf[:, :n_avail])
            m = logits.max(dim=-1, keepdim=True).values
            e = torch.exp(logits - m)
            Z = e.sum(dim=-1)
            p_D[t] = 1.0 - (e * keep).sum(dim=-1) / Z
            if n_avail > k_eff:
                s_K = torch.topk(logits, k_eff, dim=-1).values[:, -1]
                bound[t] = (n_avail - k_eff) * torch.exp(s_K - m.squeeze(-1)) / (e * keep).sum(dim=-1)
        return out, p_D, bound

    def read_topk_tail_causal(self, q_all: torch.Tensor, K: int, W: int = 0):
        """Causal top-K read with a truncated-Gaussian tail summary (exp7 proposal).

        The left-out tail is approximated from four fixed-size running means per
        head over ALL slots seen so far (k_bar, v_bar, C = mean kk^T, M = mean vk^T):

            mu = q.k_bar,  var = q.C.q - mu^2,  kappa = M.q - mu.v_bar
            z = (c - mu - var)/sigma,  c = K-th largest logit
            Z_D = N e^{mu+var/2} Phi(z)
            n_D = N e^{mu+var/2} [ v_bar Phi(z) + kappa (Phi(z) - phi(z)/sigma) ]
            o = (sum_kept e^{s_i} v_i + n_D) / (sum_kept e^{s_i} + Z_D)

        Tail math runs in fp64 with a clamped exponent: fp32 cancellation makes
        var negative and e^{mu+var/2} overflows (measured NaN source, exp7).
        Returns (out (H,T,dv), p_D (T,H), bound (T,H)) like read_topk_causal.
        """
        self._materialise()
        H, T, dk = q_all.shape
        N = self.n_tokens
        assert N >= T
        out = torch.zeros(H, T, self.dv, device=q_all.device, dtype=torch.float32)
        p_D = torch.zeros(T, H, device=q_all.device)
        bound = torch.zeros(T, H, device=q_all.device)
        # fixed-size running summary (fp64), updated incrementally per slot
        ksum = torch.zeros(H, dk, dtype=torch.float64, device=q_all.device)
        vsum = torch.zeros(H, self.dv, dtype=torch.float64, device=q_all.device)
        Csum = torch.zeros(H, dk, dk, dtype=torch.float64, device=q_all.device)
        Msum = torch.zeros(H, self.dv, dk, dtype=torch.float64, device=q_all.device)
        n_seen = 0
        K64 = self.K_buf.double()
        V64 = self.V_buf.double()
        sqrt2 = math.sqrt(2.0)
        sqrt2pi = math.sqrt(2.0 * math.pi)
        for t in range(T):
            n_avail = t + 1 + (N - T)
            while n_seen < n_avail:
                k = K64[:, n_seen]
                v = V64[:, n_seen]
                ksum += k
                vsum += v
                Csum += torch.einsum("hi,hj->hij", k, k)
                Msum += torch.einsum("hi,hj->hij", v, k)
                n_seen += 1
            # per-token logits: the full (H,T,N) tensor is 34 GB at T=32K
            logits = torch.einsum("hd,hnd->hn", q_all[:, t], self.K_buf[:, :n_avail]) * self.scaling
            k_eff = min(K, n_avail)
            topv, topi = torch.topk(logits, k_eff, dim=-1)
            keep = torch.zeros(H, n_avail, device=q_all.device, dtype=torch.bool)
            keep.scatter_(1, topi, True)
            if W > 0:
                keep[:, max(0, n_avail - W):] = True
            m = logits.max(dim=-1, keepdim=True).values
            e = torch.exp(logits - m)
            e_k = (e * keep).double()
            den = e_k.sum(dim=-1, keepdim=True)
            num = torch.einsum("hn,hnd->hd", e_k, V64[:, :n_avail])
            # tail summary over ALL slots (fixed-size variant; matched the oracle in exp7)
            n_all = torch.full((H, 1), float(n_avail), dtype=torch.float64, device=q_all.device)
            k_bar = ksum / n_all
            v_bar = vsum / n_all
            C = Csum / n_all[:, :, None]
            M = Msum / n_all[:, :, None]
            q64 = q_all[:, t].double() * self.scaling
            mu = (q64 * k_bar).sum(-1, keepdim=True)
            var = (torch.einsum("hd,hij,hj->h", q64, C, q64)[:, None] - mu * mu).clamp(min=1e-12)
            sigma = var.sqrt()
            kappa = torch.einsum("hij,hj->hi", M, q64) - mu * v_bar
            c = topv[:, -1:].double()
            z = (c - mu - var) / sigma
            Phi_z = 0.5 * (1.0 + torch.erf(z / sqrt2))
            phi_z = torch.exp(-0.5 * z * z) / sqrt2pi
            expo = (mu + var / 2 - m.double()).clamp(max=60.0)
            pref = n_all * torch.exp(expo)
            Z_D = pref * Phi_z
            n_D = pref * (v_bar * Phi_z + kappa * (Phi_z - phi_z / sigma))
            out[:, t] = ((num + n_D) / (den + Z_D)).float()
            Z = e.sum(dim=-1)
            p_D[t] = 1.0 - e_k.sum(dim=-1) / Z
            if n_avail > k_eff:
                s_K = topv[:, -1]
                bound[t] = (n_avail - k_eff) * torch.exp(s_K - m.squeeze(-1)) / e_k.sum(dim=-1)
        return out, p_D, bound

    def read_topk(self, q: torch.Tensor, K: int, W: int = 0) -> tuple[torch.Tensor, float, float]:
        """Sidecar read at one position: top-K slots union hot tier (most recent W).

        q: (H, dk).  All slots 0..n_tokens-1 are candidates (current token already written).
        Returns (output (H, dv), actual left-out mass p_D per head max, note's bound max).
        """
        self._materialise()
        N = self.n_tokens
        logits = torch.einsum("hd,hnd->hn", q, self.K_buf) * self.scaling  # (H, N)
        keep = torch.zeros(self.n_heads, N, device=q.device, dtype=torch.bool)
        k_eff = min(K, N)
        idx = torch.topk(logits, k_eff, dim=-1).indices
        keep.scatter_(1, idx, True)
        if W > 0:
            keep[:, max(0, N - W):] = True
        # softmax over kept set
        kept_logits = logits.masked_fill(~keep, float("-inf"))
        p = torch.softmax(kept_logits, dim=-1)
        o = torch.einsum("hn,hnd->hd", p, self.V_buf)
        # actual left-out mass and the note's analytic bound
        with torch.no_grad():
            m = logits.max(dim=-1, keepdim=True).values
            e = torch.exp(logits - m)
            Z = e.sum(dim=-1)
            e_kept = e * keep
            p_D = 1.0 - e_kept.sum(dim=-1) / Z                      # (H,)
            # bound: (N - K) e^{s_(K)} / sum_{kept} e^{s_i}, s_(K) = K-th largest logit
            if N > k_eff:
                s_K = torch.topk(logits, k_eff, dim=-1).values[:, -1]
                sum_kept = (torch.exp(logits - m) * keep).sum(dim=-1)
                bound = (N - k_eff) * torch.exp(s_K - m.squeeze(-1)) / sum_kept
            else:
                bound = torch.zeros(self.n_heads, device=q.device)
        return o, float(p_D.max()), float(bound.max())
