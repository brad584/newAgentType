"""Experiment 16 (queue #10): slot form under CHANNEL-WISE decay (Gated DeltaNet-2).

GDN-2 replaces the scalar decay gate with a per-channel vector alpha_t in
(0,1)^{dk}. Derivation (see FINDINGS): with D_t = diag(alpha_t),

    S_t = D_t S_{t-1} (I - a_t k_t k_t^T) + b_t v_t k_t^T
        = D_t S_{t-1} + u_t k_t^T,     u_t = b_t v_t - a_t D_t S_{t-1} k_t

and the slot form holds exactly with a VECTOR clock G_t = sum_j log alpha_j:

    S_t = sum_{i<=t} diag(exp(G_t - g_i)) k_i u_i^T
    o_t = S_t^T q_t = sum_i u_i (exp(G_t - g_i) * k_i)^T q_t

This script verifies numerically (synthetic gates, random unit keys, fp64):
  1. dense recurrence vs slot-table rebuild: relative Frobenius error
  2. single-slot deletion (rank-1 downdate with per-channel weights)
  3. collection bound: drop slots whose max-channel weight < eps; measure the
     read error and the bound sum_i max_c w_ic ||u_i||
  4. error propagation: approximate writes (ignore slots below eps inside the
     write read) — final state error vs the scalar-gate behaviour
  5. the max-channel rule: heads with one slow channel accumulate error along
     that channel even when most channels forget fast
"""
import numpy as np

rng = np.random.default_rng(0)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_stream(T, dk, dv, alpha_bias, channel_spread=0.0):
    K = unit(rng.standard_normal((T, dk)))
    V = rng.standard_normal((T, dv))
    # scalar-like gates when channel_spread=0; per-channel spread otherwise
    a = sigmoid(rng.standard_normal((T, dk)) * channel_spread + rng.standard_normal((T, 1)) + alpha_bias)
    alpha = np.clip(a, 1e-6, 1 - 1e-9)
    beta = sigmoid(rng.standard_normal(T))
    return K, V, alpha, beta


def dense_run2(K, V, alpha, beta, mode="hybrid"):
    """S in (dk, dv); D_t multiplies ROWS (key channels)."""
    T, dk = K.shape
    dv = V.shape[1]
    S = np.zeros((dk, dv))
    for t in range(T):
        k = K[t]
        a, b = (2 * beta[t], 1.0) if mode == "hybrid" else (beta[t], beta[t])
        DS = alpha[t][:, None] * S          # D_t S
        u = b * V[t] - a * (DS.T @ k)       # correction (dv,)
        S = DS + np.outer(k, u)
    return S


def slot_run_correct(K, V, alpha, beta, mode="hybrid", write_eps=0.0):
    """u_t = b_t v_t - a_t (D_t S_{t-1})^T k_t, with S_{t-1} = sum_i diag(e^{G_{t-1}-g_i}) k_i u_i^T.

    (D_t S_{t-1})^T k = sum_i (alpha_t * e^{G_{t-1}-g_i}) . k_i  weighted u_i sum
                      = sum_i e^{G_t - g_i} (per-channel) dotted into k_i, times u_i.
    """
    T, dk = K.shape
    dv = V.shape[1]
    U = np.zeros((T, dv))
    Glog = np.cumsum(np.log(alpha), axis=0)
    for t in range(T):
        k = K[t]
        a, b = (2 * beta[t], 1.0) if mode == "hybrid" else (beta[t], beta[t])
        if t == 0:
            r = np.zeros(dv)
        else:
            w = np.exp(Glog[t] - Glog[:t])       # (t, dk): D_t applied => clock at t
            if write_eps > 0:
                w = np.where(w.max(axis=1, keepdims=True) >= write_eps, w, 0.0)
            coef = (K[:t] * w) @ k               # (t,)
            r = coef @ U[:t]
        U[t] = b * V[t] - a * r
    return U, Glog


def rebuild(K, U, Glog, upto=None):
    T = len(Glog) if upto is None else upto
    w = np.exp(Glog[T - 1] - Glog[:T])           # (T, dk)
    return ((K[:T] * w).T @ U[:T])               # (dk, dv)


print("=== 1. exact equivalence: dense channel-wise recurrence vs slot table ===")
for spread in (0.0, 0.5, 1.0):
    for bias in (5.0, 8.0):
        K, V, alpha, beta = make_stream(3000, 64, 64, bias, channel_spread=spread)
        S = dense_run2(K, V, alpha, beta)
        U, G = slot_run_correct(K, V, alpha, beta)
        S_slots = rebuild(K, U, G)
        rel = np.linalg.norm(S - S_slots) / np.linalg.norm(S)
        print(f"spread={spread} bias={bias}: mean alpha={alpha.mean():.5f}  rel err={rel:.2e}")

print()
print("=== 2. single-slot deletion = rank-1 downdate with per-channel weights ===")
K, V, alpha, beta = make_stream(500, 32, 32, 6.0, channel_spread=0.5)
S = dense_run2(K, V, alpha, beta)
U, G = slot_run_correct(K, V, alpha, beta)
w = np.exp(G[-1] - G)
i = 400
S_down = S - np.outer(K[i] * w[i], U[i])
mask = np.ones(500, bool); mask[i] = False
S_without = ((K[:500][mask] * w[mask]).T @ U[mask])
print(f"rel err downdate vs rebuild-without-slot: {np.linalg.norm(S_down - S_without) / np.linalg.norm(S_without):.2e}")

print()
print("=== 3. collection: drop slots with max-channel weight < eps ===")
K, V, alpha, beta = make_stream(3000, 64, 64, 5.0, channel_spread=0.5)
U, G = slot_run_correct(K, V, alpha, beta)
w = np.exp(G[-1] - G)
wmax = w.max(axis=1)
unorm = np.linalg.norm(U, axis=1)
qs = unit(rng.standard_normal((100, 64)))
for eps in (1e-1, 1e-2, 1e-3, 1e-4):
    keep = wmax >= eps
    bound = np.sum(wmax[~keep] * unorm[~keep])
    errs = []
    for q in qs:
        coef = (K * w) @ q
        full = coef @ U
        approx = (coef * keep) @ U
        errs.append(np.linalg.norm(full - approx))
    print(f"eps={eps:<7g} kept {keep.sum():5d}/3000  max abs read err={max(errs):.2e}  bound={bound:.2e}")

print()
print("=== 4. error propagation with approximate writes (eps threshold inside write) ===")
for eps in (1e-1, 1e-2, 1e-3):
    K, V, alpha, beta = make_stream(3000, 64, 64, 5.0, channel_spread=0.5)
    U, G = slot_run_correct(K, V, alpha, beta)
    U2, _ = slot_run_correct(K, V, alpha, beta, write_eps=eps)
    S1, S2 = rebuild(K, U, G), rebuild(K, U2, G)
    print(f"write eps={eps:<6g} final rel spectral err = {np.linalg.norm(S1 - S2, 2) / np.linalg.norm(S1, 2):.2e}")

print()
print("=== 5. one slow channel: error accumulates along it even when others forget ===")
T, dk, dv = 3000, 64, 64
K = unit(rng.standard_normal((T, dk)))
V = rng.standard_normal((T, dv))
alpha = np.full((T, dk), 0.9)          # fast channels
alpha[:, 0] = 0.99999                  # one slow channel
beta = sigmoid(rng.standard_normal(T))
U, G = slot_run_correct(K, V, alpha, beta)
# per-channel state norm growth: S[c, :] weight of oldest slots
w = np.exp(G[-1] - G)
print(f"oldest-slot weight, fast channel 32: {w[0, 32]:.2e}   slow channel 0: {w[0, 0]:.2e}")
print(f"=> collection must use the MAX-channel weight; the slow channel keeps the slot alive")
# error sup bound per channel: alpha_bar = max_c alpha_c = 0.99999 -> diverges along channel 0
print(f"scalar bound with mean alpha ({alpha.mean():.4f}) would say sup err <= {0.99999*2*1e-3/(1-alpha.mean()):.1e}")
print(f"per-channel bound, channel 0: {0.99999*2*1e-3/(1-0.99999):.1e}  <- the binding one")
