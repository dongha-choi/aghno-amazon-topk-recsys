"""E114 check: is the 1/d neighbour matrix identical to ce.smooth, and why does the control differ from E104's? (r103 only)"""
import sys; from e102_lib import *; from e101_feats import CE; from e106_feats import C3; from e108_feats import make_B
from src.rerank_v4 import review_sim; from src.artifact import file_user_order
ev = Eval(103); X = ev.X.astype(np.float32).tocsr(); X.sort_indices()
o = file_user_order(); print("order is permutation", len(o), len(np.unique(o)), N_USERS); pos = np.empty(N_USERS, np.int64); pos[o] = np.arange(N_USERS); K = 20; off = np.array([k for k in range(-K, K + 1) if k])
q = pos[:, None] + off[None]; ok = (q >= 0) & (q < N_USERS); NBR = np.where(ok, o[np.clip(q, 0, N_USERS - 1)], 0)
W = (1.0 / np.abs(off))[None] * ok; M = sp.csr_matrix((W.ravel().astype(np.float32), NBR.ravel(), np.arange(0, 2 * K * N_USERS + 1, 2 * K)), shape=(N_USERS, N_USERS))
ce = CE(); d = (M - ce.smooth.astype(np.float32)); print("max |M - smooth|", abs(d).max(), "sum", M.sum(), ce.smooth.sum(), flush=True)
hv = (ev.X.multiply(ev.V)).nnz; print("overlap history/val", hv, "(must be 0)", "fit rows", len(ev.fit), "nnz X", X.nnz)
_, Xs, B1 = ce.fit(ev.fit); B1 = B1.cpu(); del ce; torch.cuda.empty_cache()
c3 = C3(); B3 = make_B(c3, X, c3.time_gram(ev.fit).cpu(), review_sim(ev.fit)); del c3; B3 = B3.cpu(); torch.cuda.empty_cache()
def z1(t, x): x = x > 0; n = (~x).sum(1, keepdim=True); t = t.masked_fill(x, 0); mu = t.sum(1, keepdim=True) / n; sd = ((t - mu) ** 2 * ~x).sum(1, keepdim=True).div(n).sqrt(); return (t - mu) / (sd + 1e-9)
def z2(S, x): m = (x <= 0).float(); n = m.sum(1, keepdim=True); mu = (S * m).sum(1, keepdim=True) / n; sd = (((S - mu) ** 2 * m).sum(1, keepdim=True) / n).sqrt(); return (S - mu) / (sd + 1e-9)
N = (M @ X).astype(np.float32).tocsr(); ws = (0.05, 0.1, 0.2, 0.3)
for nm, P, Bc in (("E101 smoothed base", Xs, B1), ("E101 own base", X, B1), ("ce3 own base", X, B3), ("ce3 smoothed base", (X + 0.1 * N).tocsr(), B3)):
    B = Bc.to(DEV)
    for zn, z in (("z E104", z1), ("z E114", z2)):
        r = np.zeros(len(ws)); r0 = 0
        for s0 in range(0, N_USERS, 1000):
            us = np.arange(s0, min(s0 + 1000, N_USERS)); x = torch.tensor(X[us].toarray(), device=DEV); v = torch.tensor(ev.V[us].toarray(), device=DEV); b = z(torch.tensor(P[us].toarray(), dtype=torch.float32, device=DEV) @ B, x); n = z(torch.tensor(N[us].toarray(), device=DEV), x)
            r0 += v.gather(1, b.masked_fill(x > 0, -1e9).topk(20).indices).sum().item()
            for k, w in enumerate(ws): r[k] += v.gather(1, (b + w * n).masked_fill(x > 0, -1e9).topk(20).indices).sum().item()
        print(f"{nm:20s} {zn}", "base", round(r0 / ev.nv, 5), dict(zip(ws, np.round(r / ev.nv, 5))), flush=True)
    del B; torch.cuda.empty_cache()
