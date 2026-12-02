"""Numerical checks for the sidecar management interface design.

Every formula the design document relies on is checked here in float64.
Run: python3 interface_check.py   (numpy only, fixed seed, ~seconds)

Checks
  C1  Retire by additive bias -inf == softmax renormalised over kept slots == slot removal
  C2  Value redirect: o = sum_i p_i v_sigma(i) == read over overwritten V; p unchanged; restore exact
  C3  Soft down-weight: closed form for old-slot mass after bias beta; beta for a target ratio
  C4  Top-K read error: o - o_hat = p_D (o_D - o_hat); ||o - o_hat|| <= 2 p_D max||v||
  C5  Event log: apply then undo in reverse order restores the overlay bit for bit; ops commute only where stated
  C6  Gated DeltaNet: slot-table identity holds; deleting a span's slot terms != replay without the span;
      replay is the only exact purge, cost = suffix length
  C7  Decision rule: act iff p >= C_FA/(C_FA+C_miss); call judge iff min(p C_miss,(1-p) C_FA) > c_J
  C8  MinHash: P[min-hash equal] = Jaccard; LSH banding P = 1-(1-s^r)^b
  C9  Overlay memory overhead against the measured KV footprint
"""
import numpy as np

rng = np.random.default_rng(20261202)
OK = []


def report(name, cond, detail):
    OK.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")


def softmax(x):
    m = np.max(x[np.isfinite(x)])
    e = np.exp(x - m)
    e[~np.isfinite(x)] = 0.0
    return e / e.sum()


def read(q, K, V, bias=None, sigma=None, tau=None):
    """Attention read for one head with the interface overlay.
    o = sum_i softmax(tau*q.k_i + b_i) v_{sigma(i)}"""
    d = K.shape[1]
    tau = d ** -0.5 if tau is None else tau
    s = tau * (K @ q)
    if bias is not None:
        s = s + bias
    p = softmax(s)
    idx = np.arange(len(K)) if sigma is None else sigma
    return p @ V[idx], p


# ---------------------------------------------------------------- C1
N, d, dv = 400, 128, 128
K = rng.standard_normal((N, d)); V = rng.standard_normal((N, dv)); q = rng.standard_normal(d) * 3
old = np.arange(100, 112)  # a 12-token old statement
bias = np.zeros(N); bias[old] = -np.inf
o_bias, p_bias = read(q, K, V, bias=bias)
keep = np.setdiff1d(np.arange(N), old)
o_remove, _ = read(q, K[keep], V[keep])                 # exp20 implementation: index_select
s = (d ** -0.5) * (K @ q); w = np.exp(s - s.max()); w[old] = 0; w /= w.sum()
o_renorm = w @ V
err = max(np.abs(o_bias - o_remove).max(), np.abs(o_bias - o_renorm).max())
report("C1 retire", err < 1e-12 and p_bias[old].sum() == 0.0,
       f"max |bias - removal|, |bias - renormalised| = {err:.2e}; mass on retired slots = {p_bias[old].sum()}")

# ---------------------------------------------------------------- C2
new = np.arange(300, 312)
sigma = np.arange(N); sigma[old] = new                   # value-only redirect, keys untouched
o_sig, p_sig = read(q, K, V, sigma=sigma)
V_over = V.copy(); V_over[old] = V[new]                  # exp20 'redirect_values' implementation
o_over, p_over = read(q, K, V_over)
_, p_base = read(q, K, V)
mass_same = np.abs(p_sig - p_base).max()
o_restore, _ = read(q, K, V, sigma=np.arange(N))
o_base, _ = read(q, K, V)
report("C2 redirect", np.abs(o_sig - o_over).max() < 1e-12 and mass_same == 0.0 and np.array_equal(o_restore, o_base),
       f"|sigma read - overwritten V| = {np.abs(o_sig - o_over).max():.2e}; max change in weights = {mass_same}; "
       f"restore bit-exact = {np.array_equal(o_restore, o_base)}")
# mass delivered to new values = p_old + p_new
delivered = p_sig[old].sum() + p_sig[new].sum()
report("C2b mass delivered", abs(delivered - (p_base[old].sum() + p_base[new].sum())) < 1e-15,
       f"new value now carries old+new mass = {delivered:.4f} (old {p_base[old].sum():.4f} + new {p_base[new].sum():.4f})")

# ---------------------------------------------------------------- C3
def mass_after(M_o, beta):
    return M_o * np.exp(beta) / (M_o * np.exp(beta) + 1.0 - M_o)

max_err = 0.0
for _ in range(200):
    qq = rng.standard_normal(d) * rng.uniform(0.5, 5)
    beta = rng.uniform(-8, 4)
    _, p0 = read(qq, K, V)
    b = np.zeros(N); b[old] = beta
    _, p1 = read(qq, K, V, bias=b)
    M_o, M_n = p0[old].sum(), p0[new].sum()
    max_err = max(max_err, abs(p1[old].sum() - mass_after(M_o, beta)))
    # ratio identity: old/new after = e^beta * M_o / M_n
    max_err = max(max_err, abs(p1[old].sum() / p1[new].sum() - np.exp(beta) * M_o / M_n) / (np.exp(beta) * M_o / M_n))
report("C3 soft bias", max_err < 1e-10, f"max error of closed forms over 200 random queries = {max_err:.2e}")
beta_eq = np.log(0.14 / 0.29)
report("C3b exp19 numbers", True,
       f"old mass 0.29 vs new 0.14 (exp19): beta to equalise = ln(0.14/0.29) = {beta_eq:.3f}; "
       f"for old:new = 1:10, beta = {np.log(0.1 * 0.14 / 0.29):.3f}")

# ---------------------------------------------------------------- C4
worst = 0.0
for _ in range(300):
    qq = rng.standard_normal(d) * rng.uniform(0.5, 6)
    o, p = read(qq, K, V)
    k = rng.integers(5, N)
    top = np.argsort(-p)[:k]
    pD = 1 - p[top].sum()
    o_hat = (p[top] / p[top].sum()) @ V[top]
    drop = np.setdiff1d(np.arange(N), top)
    o_D = (p[drop] / p[drop].sum()) @ V[drop] if pD > 0 else o_hat
    ident = np.abs((o - o_hat) - pD * (o_D - o_hat)).max()
    bound = 2 * pD * np.linalg.norm(V, axis=1).max()
    lhs = np.linalg.norm(o - o_hat)
    worst = max(worst, ident)
    if lhs > bound + 1e-12:
        worst = np.inf
report("C4 top-K bound", worst < 1e-10, f"identity residual max = {worst:.2e}; bound never violated in 300 trials")

# ---------------------------------------------------------------- C5
class Overlay:
    def __init__(self, n):
        self.bias = np.zeros(n); self.sigma = np.arange(n); self.log = []

    def apply(self, op, slots, arg=None):
        prev = (self.bias[slots].copy(), self.sigma[slots].copy())
        if op == "retire":
            self.bias[slots] = -np.inf
        elif op == "soft":
            self.bias[slots] = arg
        elif op == "redirect":
            self.sigma[slots] = arg
        self.log.append((op, slots, prev))

    def undo(self):
        op, slots, (b, sg) = self.log.pop()
        self.bias[slots] = b; self.sigma[slots] = sg

ov = Overlay(N)
b0, s0 = ov.bias.copy(), ov.sigma.copy()
ov.apply("redirect", old, new)
ov.apply("soft", np.arange(200, 210), -2.0)
ov.apply("retire", old)
o_full, _ = read(q, K, V, bias=ov.bias, sigma=ov.sigma)
o_ret_only, _ = read(q, K, V, bias=np.where(np.isin(np.arange(N), old), -np.inf, ov.bias))
retire_overrides = np.abs(o_full - o_ret_only).max() < 1e-12
for _ in range(3):
    ov.undo()
report("C5 event log", np.array_equal(ov.bias, b0) and np.array_equal(ov.sigma, s0) and retire_overrides,
       f"undo in reverse restores overlay bit-exact = {np.array_equal(ov.bias, b0) and np.array_equal(ov.sigma, s0)}; "
       f"retire on a redirected slot overrides the redirect = {retire_overrides}")

# ---------------------------------------------------------------- C6  Gated DeltaNet (Olmicro gate form a=b=beta)
dk, dvv, T = 32, 32, 600
ks = rng.standard_normal((T, dk)); ks /= np.linalg.norm(ks, axis=1, keepdims=True)
vs = rng.standard_normal((T, dvv))
alphas = np.exp(-rng.uniform(0.0001, 0.002, T))   # slow-decay heads (measured steady retainers have mean alpha >= 0.998)
betas = rng.uniform(0.05, 1.5, T)

def gdn(idx):
    S = np.zeros((dvv, dk)); us = []
    for t in idx:
        u = betas[t] * vs[t] - alphas[t] * betas[t] * (S @ ks[t])   # u_t = b v - alpha a S k
        S = alphas[t] * S @ (np.eye(dk) - betas[t] * np.outer(ks[t], ks[t])) + betas[t] * np.outer(vs[t], ks[t])
        us.append(u)
    return S, us

S_full, us = gdn(range(T))
G = np.cumsum(np.log(alphas))
S_slot = sum(np.exp(G[-1] - G[i]) * np.outer(us[i], ks[i]) for i in range(T))
ident = np.abs(S_full - S_slot).max()
span = np.arange(200, 212)
S_naive = S_full - sum(np.exp(G[-1] - G[i]) * np.outer(us[i], ks[i]) for i in span)
S_replay, _ = gdn([t for t in range(T) if t not in set(span)])
effect = np.linalg.norm(S_full - S_replay)               # true effect of the span on the final state
rel = np.linalg.norm(S_naive - S_replay) / effect         # error of naive deletion, relative to that effect
report("C6 GDN slot identity", ident < 1e-10, f"max |S - sum_i e^(G_T-G_i) u_i k_i^T| = {ident:.2e}")
report("C6b GDN purge needs replay", rel > 0.1,
       f"span's true effect on S_T = {effect:.3f} (||S_T|| = {np.linalg.norm(S_full):.3f}); naive deletion of its slot terms "
       f"misses the replay result by {100 * rel:.0f}% of that effect; replay cost = {T - span[0]} tokens (suffix), not {len(span)}")
# fast-decay heads: the span's influence fades on its own
alphas_fast = np.exp(-rng.uniform(0.0005, 0.05, T))
a_keep = alphas.copy(); alphas[:] = alphas_fast
S_f, _ = gdn(range(T)); S_fr, _ = gdn([t for t in range(T) if t not in set(span)])
fade = np.linalg.norm(S_f - S_fr) / np.linalg.norm(S_f)
alphas[:] = a_keep
report("C6c fast-decay heads", fade < 1e-3,
       f"with -log(alpha) in [0.0005, 0.05], the span's effect on S_T after {T - span[-1] - 1} tokens is {fade:.1e} of ||S_T||")

# ---------------------------------------------------------------- C7  decisions
C_FA, C_miss, c_J = 5.0, 1.0, 0.1
ps = np.linspace(0, 1, 10001)
cost_act, cost_skip = (1 - ps) * C_FA, ps * C_miss
act = cost_act <= cost_skip
p_star = ps[np.argmax(act)]
report("C7 act threshold", abs(p_star - C_FA / (C_FA + C_miss)) < 1e-3,
       f"brute-force threshold {p_star:.4f} vs C_FA/(C_FA+C_miss) = {C_FA / (C_FA + C_miss):.4f}")
best_no_judge = np.minimum(cost_act, cost_skip)
call = best_no_judge > c_J                              # perfect judge: cost c_J, no error cost
lo, hi = ps[call][0], ps[call][-1]
report("C7b judge band", abs(lo - c_J / C_miss) < 1e-3 and abs(hi - (1 - c_J / C_FA)) < 1e-3,
       f"call judge for p in ({lo:.4f}, {hi:.4f}); closed form (c_J/C_miss, 1 - c_J/C_FA) = "
       f"({c_J / C_miss:.4f}, {1 - c_J / C_FA:.4f})")

# ---------------------------------------------------------------- C8  MinHash / LSH
U = 5000
A = set(rng.choice(U, 300, replace=False).tolist())
B = set(list(A)[:180]) | set(rng.choice(U, 150, replace=False).tolist())
J = len(A & B) / len(A | B)
n_h = 4000
eq = 0
for _ in range(n_h):
    perm = rng.permutation(U)
    eq += min(perm[list(A)]) == min(perm[list(B)])
report("C8 MinHash", abs(eq / n_h - J) < 0.03, f"Jaccard {J:.3f}; P[min-hash equal] estimated {eq / n_h:.3f} over {n_h} permutations")
r, b = 4, 16
sims = []
for s_true in (0.3, 0.5, 0.8):
    hits = 0
    for _ in range(4000):
        agree = rng.random((b, r)) < s_true            # each signature row agrees with prob s
        hits += np.any(agree.all(axis=1))
    sims.append((s_true, hits / 4000, 1 - (1 - s_true ** r) ** b))
report("C8b LSH banding", all(abs(a - c) < 0.03 for _, a, c in sims),
       "; ".join(f"s={s_:.1f}: sim {a:.3f} vs 1-(1-s^r)^b {c:.3f}" for s_, a, c in sims) + f" (r={r}, b={b})")

# ---------------------------------------------------------------- C9  overhead
kv_per_token = 2 * 2 * 8 * 128 * 4                       # 2 attn layers x (K,V) x 8 heads x 128 x fp32
gib_per_m = kv_per_token * 1e6 / 2 ** 30
overlay_per_token = 2 * 4                                # one fp32 bias per slot per attention layer
report("C9 overhead", abs(gib_per_m - 15.26) < 0.01,
       f"KV = {kv_per_token} B/token -> {gib_per_m:.2f} GiB per 1M tokens (matches measured 15.3); "
       f"bias overlay = {overlay_per_token} B/token = {100 * overlay_per_token / kv_per_token:.3f}% of KV")

print(f"\n{sum(OK)}/{len(OK)} checks passed")

# ---------------------------------------------------------------- C9b recurrent checkpoint size
state_bytes = 8 * 8 * 128 * 256 * 4                      # 8 GDN layers x 8 heads x d_k 128 x d_v 256 x fp32
report("C9b checkpoint", True, f"recurrent state per checkpoint = {state_bytes} B = {state_bytes / 2**20:.1f} MiB (conv states extra); "
       f"equals the KV of {state_bytes / kv_per_token:.0f} tokens")
print(f"{sum(OK)}/{len(OK)} checks passed (including C9b)")
