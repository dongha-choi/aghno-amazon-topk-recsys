"""E114 (r103 only): file-neighbour evidence weighted by user-user similarity (artifact + CF + Content)."""
import sys; from e102_lib import *; from e106_feats import C3; from e108_feats import make_B
from src.rerank_v4 import review_sim; from src.artifact import file_user_order
ev = Eval(103); X = ev.X.astype(np.float32).tocsr(); X.sort_indices(); ce = C3(); rev = review_sim(ev.fit); B = make_B(ce, X, ce.time_gram(ev.fit).cpu(), rev); ce.side = None; del rev; torch.cuda.empty_cache()
C = Content(); P = user_profile(X, C, dict(bge=1.0, clip=0.7)); P = P / (P.norm(dim=1, keepdim=True) + 1e-9)
o = file_user_order(); pos = np.empty(N_USERS, np.int64); pos[o] = np.arange(N_USERS); K = 20; off = np.array([k for k in range(-K, K + 1) if k])
q = pos[:, None] + off[None]; ok = (q >= 0) & (q < N_USERS); NBR = np.where(ok, o[np.clip(q, 0, N_USERS - 1)], 0); D = np.abs(off)[None] * np.ones((N_USERS, 1))
BS = 500; Z = []
Xt = X
def z(S, x):
    m = (x <= 0).float(); n = m.sum(1, keepdim=True); mu = (S * m).sum(1, keepdim=True) / n; sd = (((S - mu) ** 2 * m).sum(1, keepdim=True) / n).sqrt(); return (S - mu) / (sd + 1e-9)
# similarity tables (N_USERS x 40)
ov, co, af = (np.zeros((N_USERS, 2 * K), np.float32) for _ in range(3)); lens = np.diff(X.indptr)
for s0 in range(0, N_USERS, BS):
    us = np.arange(s0, min(s0 + BS, N_USERS)); x = torch.tensor(X[us].toarray(), device=DEV); S = z(x @ B, x).masked_fill(x > 0, 0); S = S.clamp(-3, 10)
    for c in range(2 * K):
        v = NBR[us, c]; xv = torch.tensor(X[v].toarray(), device=DEV); lv = xv.sum(1).clamp(min=1); new = xv * (x <= 0)
        ov[us, c] = ((x * xv).sum(1) / (x.sum(1).clamp(min=1) * lv).sqrt()).cpu().numpy(); af[us, c] = ((S * new).sum(1) / new.sum(1).clamp(min=1)).cpu().numpy()
        co[us, c] = (P[torch.as_tensor(us, device=DEV)] * P[torch.as_tensor(v, device=DEV)]).sum(1).float().cpu().numpy()
for a in (ov, co, af): a[~ok] = 0
print("tables", ov.mean(), co.mean(), af.mean(), flush=True)
cz = (co - co.mean()) / co.std(); az = (af - af.mean()) / af.std(); oz = (ov - ov.mean()) / ov.std()
def run(cfgs, ws=(0.2, 0.4, 0.7, 1.0)):
    R = np.zeros((len(cfgs), len(ws))); R0 = 0; Ms = []
    for p, f in cfgs:
        W = D ** -p * f() * ok; M = sp.csr_matrix((W.ravel().astype(np.float32), NBR.ravel(), np.arange(0, 2 * K * N_USERS + 1, 2 * K)), shape=(N_USERS, N_USERS)); Ms.append((M @ X).astype(np.float32).tocsr())
    for s0 in range(0, N_USERS, BS):
        us = np.arange(s0, min(s0 + BS, N_USERS)); x = torch.tensor(X[us].toarray(), device=DEV); v = torch.tensor(ev.V[us].toarray(), device=DEV); Sb = z(x @ B, x)
        R0 += v.gather(1, Sb.masked_fill(x > 0, -1e9).topk(20).indices).sum().item()
        for j, M in enumerate(Ms):
            N = z(torch.tensor(M[us].toarray(), device=DEV), x)
            for k, w in enumerate(ws): R[j, k] += v.gather(1, (Sb + w * N).masked_fill(x > 0, -1e9).topk(20).indices).sum().item()
    return R / ev.nv, R0 / ev.nv
one = lambda: 1.0
cfg = {f"ctrl p{p}": (p, one) for p in (0.5, 1.0, 1.5)}
for p in (0.5, 1.0):
    for nm, t in (("cos", cz), ("aff", az), ("ov", oz)):
        for g in (0.3, 0.8): cfg[f"{nm} p{p} g{g}"] = (p, (lambda t=t, g=g: np.exp(g * np.clip(t, -3, 3))))
    for g in (0.2, 0.4): cfg[f"all p{p} g{g}"] = (p, (lambda g=g: np.exp(g * np.clip(cz + az + oz, -6, 6))))
L = list(cfg); best = {}
for s in range(0, len(L), 5):
    R, r0 = run([cfg[k] for k in L[s:s + 5]])
    for k, r in zip(L[s:s + 5], R): best[k] = r.max(); print(f"{k:14s}", np.round(r, 5), "base", round(r0, 5), flush=True)
c = max(v for k, v in best.items() if k.startswith("ctrl")); n = max((v, k) for k, v in best.items() if not k.startswith("ctrl")); print("ctrl", c, "best", n, "gain", n[0] / c - 1)
