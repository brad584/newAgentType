"""Numerical checks for the layer-managed memory sidecar note.

Conventions (Gated DeltaNet, scalar gates per head):
    S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,   S in R^{dv x dk},  ||k_t|| = 1
    read(q) = S q
Slot form:
    u_t = beta_t (v_t - alpha_t * read_{t-1}(k_t)),  slot t = (k_t, u_t, G_t)
    G_t = sum_{j<=t} log alpha_j,  weight of slot i at time t: w_i(t) = exp(G_t - G_i)
    read_t(q) = sum_i w_i(t) u_i (k_i . q)
"""
import numpy as np

import sys
rng = np.random.default_rng(0)
MODE = sys.argv[1] if len(sys.argv) > 1 else "gdn"


def gates(beta_t):
    # (erase strength a_t, write strength b_t)
    if MODE == "gdn":       # original Gated DeltaNet: a = b = beta
        return beta_t, beta_t
    return 2.0 * beta_t, 1.0  # Olmo Hybrid form: a = 2 beta, b = 1

print("MODE =", MODE)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_stream(T, dk, dv, alpha_bias):
    K = unit(rng.standard_normal((T, dk)))
    V = rng.standard_normal((T, dv))
    alpha = sigmoid(rng.standard_normal(T) + alpha_bias)
    beta = sigmoid(rng.standard_normal(T))
    return K, V, alpha, beta


def dense_run(K, V, alpha, beta):
    T, dk = K.shape
    dv = V.shape[1]
    S = np.zeros((dv, dk))
    for t in range(T):
        k = K[t]
        a, b = gates(beta[t])
        S = alpha[t] * (S - a * np.outer(S @ k, k)) + b * np.outer(V[t], k)
    return S


def slot_run(K, V, alpha, beta, write_eps=0.0):
    """Slot recurrence. If write_eps > 0 the read inside each write ignores slots with weight < write_eps."""
    T, dk = K.shape
    dv = V.shape[1]
    U = np.zeros((T, dv))
    G = np.cumsum(np.log(alpha))
    for t in range(T):
        k = K[t]
        if t == 0:
            r = np.zeros(dv)
        else:
            w = np.exp(G[t - 1] - G[:t])
            if write_eps > 0:
                w = np.where(w >= write_eps, w, 0.0)
            r = (w * (K[:t] @ k)) @ U[:t]
        a, b = gates(beta[t])
        U[t] = b * V[t] - alpha[t] * a * r
    return U, G


def slot_read(K, U, G, q, t_now=None, mask=None):
    t_now = len(G) - 1 if t_now is None else t_now
    w = np.exp(G[t_now] - G[: t_now + 1])
    c = w * (K[: t_now + 1] @ q)
    if mask is not None:
        c = c * mask
    return c @ U[: t_now + 1], c


print("=== 1. Exact equivalence: dense state vs slot table ===")
for alpha_bias in (5.0, 8.0):
    K, V, alpha, beta = make_stream(3000, 64, 64, alpha_bias)
    S = dense_run(K, V, alpha, beta)
    U, G = slot_run(K, V, alpha, beta)
    w = np.exp(G[-1] - G)
    S_slots = (U * w[:, None]).T @ K
    rel = np.linalg.norm(S - S_slots) / np.linalg.norm(S)
    print(f"alpha_bias={alpha_bias}: mean alpha={alpha.mean():.5f}  rel. Frobenius error={rel:.2e}  rank(S)={np.linalg.matrix_rank(S)}")

print()
print("=== 2. Top-k truncation of the LINEAR read (slots ranked by |contribution|) ===")
for alpha_bias in (5.0, 8.0):
    K, V, alpha, beta = make_stream(3000, 64, 64, alpha_bias)
    U, G = slot_run(K, V, alpha, beta)
    T = len(G)
    qs = np.concatenate([K[rng.integers(T - 300, T, 50)], unit(rng.standard_normal((50, 64)))])
    print(f"alpha_bias={alpha_bias} (mean alpha {alpha.mean():.5f})")
    for topk in (16, 64, 256, 1024):
        errs = []
        for q in qs:
            full, c = slot_read(K, U, G, q)
            score = np.abs(c) * np.linalg.norm(U, axis=1)
            keep = np.zeros(T)
            keep[np.argsort(-score)[:topk]] = 1.0
            approx, _ = slot_read(K, U, G, q, mask=keep)
            errs.append(np.linalg.norm(full - approx) / np.linalg.norm(full))
        print(f"  top-{topk:<5d} median rel. read error = {np.median(errs):.3f}")

print()
print("=== 3. Decay-threshold deletion: error vs bound ===")
for alpha_bias in (5.0, 8.0):
    K, V, alpha, beta = make_stream(3000, 64, 64, alpha_bias)
    U, G = slot_run(K, V, alpha, beta)
    T = len(G)
    w = np.exp(G[-1] - G)
    unorm = np.linalg.norm(U, axis=1)
    qs = unit(rng.standard_normal((100, 64)))
    print(f"alpha_bias={alpha_bias} (mean alpha {alpha.mean():.5f})")
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        keep = (w >= eps).astype(float)
        bound = np.sum(w * unorm * (1 - keep))
        errs, fulls = [], []
        for q in qs:
            full, _ = slot_read(K, U, G, q)
            approx, _ = slot_read(K, U, G, q, mask=keep)
            errs.append(np.linalg.norm(full - approx))
            fulls.append(np.linalg.norm(full))
        print(f"  eps={eps:<7g} kept {int(keep.sum()):5d}/{T} slots  max abs error={max(errs):.2e}  bound={bound:.2e}  (typical |read|={np.median(fulls):.2f})")

print()
print("=== 4. Deleting one slot = rank-1 downdate of the dense view ===")
K, V, alpha, beta = make_stream(500, 32, 32, 6.0)
S = dense_run(K, V, alpha, beta)
U, G = slot_run(K, V, alpha, beta)
w = np.exp(G[-1] - G)
i = 400
S_down = S - w[i] * np.outer(U[i], K[i])
mask = np.ones(500)
mask[i] = 0
S_without = ((U * (w * mask)[:, None]).T) @ K
print(f"rel. error between downdated dense view and slot table without slot {i}: {np.linalg.norm(S_down - S_without) / np.linalg.norm(S_without):.2e}")

print()
print("=== 5. Error propagation when the read inside each write is approximate ===")
for alpha_bias in (5.0, 8.0):
    K, V, alpha, beta = make_stream(3000, 64, 64, alpha_bias)
    U, G = slot_run(K, V, alpha, beta)
    w = np.exp(G[-1] - G)
    S = (U * w[:, None]).T @ K
    print(f"alpha_bias={alpha_bias} (mean alpha {alpha.mean():.5f})")
    for eps in (1e-1, 1e-2, 1e-3):
        U2, _ = slot_run(K, V, alpha, beta, write_eps=eps)
        S2 = (U2 * w[:, None]).T @ K
        print(f"  write-path threshold eps={eps:<6g} rel. spectral error of final state = {np.linalg.norm(S - S2, 2) / np.linalg.norm(S, 2):.2e}")

print()
print("=== 6. Capacity: linear read on a fixed matrix vs sharp read over slots (dk = dv = 64) ===")
dk = dv = 64
print(f"{'N stored':>9} | {'delta-rule matrix':>18} | {'softmax, all slots':>18} | {'softmax, top-32':>16}")
for N in (32, 64, 128, 512, 2048, 8192):
    K = unit(rng.standard_normal((N, dk)))
    V = unit(rng.standard_normal((N, dv)))
    S = np.zeros((dv, dk))
    for t in range(N):
        k = K[t]
        S = S - np.outer(S @ k, k) + np.outer(V[t], k)
    idx = rng.integers(0, N, min(N, 200))
    R = (S @ K[idx].T).T
    cos_delta = np.mean(np.sum(unit(R) * V[idx], axis=1))
    temp = 32.0
    logits = temp * (K[idx] @ K.T)
    P = np.exp(logits - logits.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    cos_soft = np.mean(np.sum(unit(P @ V) * V[idx], axis=1))
    top = np.argsort(-logits, axis=1)[:, :32]
    cos_top = []
    for r, row in enumerate(top):
        l = logits[r, row]
        p = np.exp(l - l.max())
        p /= p.sum()
        cos_top.append(np.dot(unit(p @ V[row]), V[idx[r]]))
    print(f"{N:>9} | {cos_delta:>18.3f} | {cos_soft:>18.3f} | {np.mean(cos_top):>16.3f}")
print("(values are mean cosine similarity between the retrieved and the stored value; 1.0 = perfect recall)")

print()
print("=== 7. Recency prior in a sharp read over slots (dk = dv = 64, 3,000 slots, sharpness 32) ===")
dk = dv = 64
T = 3000
lam = 32.0
K7 = unit(rng.standard_normal((T, dk)))
V7 = unit(rng.standard_normal((T, dv)))
alpha7 = sigmoid(rng.standard_normal(T) + 5.0)
G7 = np.cumsum(np.log(alpha7))
forget = -(G7[-1] - G7)  # accumulated forgetting since each write, >= 0

PRIORS = ("none", "raw decay", "floored at 4", "log-compressed")


def prior(kind, f):
    if kind == "none":
        return np.zeros_like(f)
    if kind == "raw decay":      # logit bias = G - g_i, unbounded
        return -f
    if kind == "floored at 4":   # bias never below -4
        return -np.minimum(f, 4.0)
    return -np.log1p(f)          # bias = -log(1 + forgetting)


def sharp_read(q, Kmat, Vmat, bias):
    logits = lam * (Kmat @ q) + bias
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return p @ Vmat


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


print("A. Recall of a unique item, by how many tokens ago it was written (mean cosine to the stored value)")
print(f"{'tokens ago':>11} | {'forgetting':>10} | " + " | ".join(f"{p:>14}" for p in PRIORS))
for ago in (10, 100, 300, 1000, 2000, 2900):
    idxs = range(T - 1 - ago - 5, T - 1 - ago + 5)
    row = []
    for kind in PRIORS:
        b = prior(kind, forget)
        row.append(np.mean([cos(sharp_read(K7[i], K7, V7, b), V7[i]) for i in idxs]))
    print(f"{ago:>11} | {forget[T - 1 - ago]:>10.1f} | " + " | ".join(f"{r:>14.3f}" for r in row))

print()
print("B. Same key written twice with different values: does the read return the NEWER value? (cosine to newer value)")
print(f"{'newer / older written (tokens ago)':>36} | " + " | ".join(f"{p:>14}" for p in PRIORS))
for new_ago, old_ago in ((10, 60), (10, 1000), (500, 550), (2000, 2050), (2000, 2900)):
    res = {k: [] for k in PRIORS}
    for _ in range(20):
        kstar = unit(rng.standard_normal(dk))
        v_old, v_new = unit(rng.standard_normal(dv)), unit(rng.standard_normal(dv))
        K2 = np.vstack([K7, kstar, kstar])
        V2 = np.vstack([V7, v_old, v_new])
        f2 = np.concatenate([forget, [forget[T - 1 - old_ago], forget[T - 1 - new_ago]]])
        for kind in PRIORS:
            res[kind].append(cos(sharp_read(kstar, K2, V2, prior(kind, f2)), v_new))
    print(f"{str(new_ago) + ' / ' + str(old_ago):>36} | " + " | ".join(f"{np.mean(res[k]):>14.3f}" for k in PRIORS))

print()
print("C. Same case, but the write OVERWROTE the older slot instead of appending (cosine to newer value)")
print(f"{'newer written (tokens ago)':>36} | " + " | ".join(f"{p:>14}" for p in PRIORS))
for new_ago in (10, 500, 2000, 2900):
    res = {k: [] for k in PRIORS}
    for _ in range(20):
        kstar = unit(rng.standard_normal(dk))
        v_new = unit(rng.standard_normal(dv))
        K2 = np.vstack([K7, kstar])
        V2 = np.vstack([V7, v_new])
        f2 = np.concatenate([forget, [forget[T - 1 - new_ago]]])
        for kind in PRIORS:
            res[kind].append(cos(sharp_read(kstar, K2, V2, prior(kind, f2)), v_new))
    print(f"{new_ago:>36} | " + " | ".join(f"{np.mean(res[k]):>14.3f}" for k in PRIORS))