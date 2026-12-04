"""E116 (r103 only): group-level EASE (brand / category / embedding clusters). base = z(ce3) + 0.15 z(N) (E115 kernel K50 p0.5)."""
import sys; from e115_tune import *
from sklearn.cluster import MiniBatchKMeans
ev = Eval(103); X = ev.X.astype(np.float32).tocsr(); X.sort_indices(); c3 = C3(); B = make_B(c3, X, c3.time_gram(ev.fit).cpu(), review_sim(ev.fit)); del c3; torch.cuda.empty_cache()
N = (kernel(50, 0.5) @ X).astype(np.float32).tocsr(); C = Content(); G = {"store": C.L["store"], "cat": C.L["cat"]}
for n in ("bge", "clip"):
    for k in (500, 2000): G[f"{n}{k}"] = MiniBatchKMeans(k, random_state=0, n_init=1, batch_size=4096).fit_predict(C.E[n] / (np.linalg.norm(C.E[n], axis=1, keepdims=True) + 1e-9))
# base top lists on CPU are too big -> recompute per pass
def gscore(lab, lam, drop, bb):
    F = sp.csr_matrix((np.ones(N_ITEMS, np.float32), (np.arange(N_ITEMS), lab))); Y = (X @ F).tocsr(); Y.data = np.log1p(Y.data); nf = torch.tensor(np.asarray(Y.sum(0)).ravel(), device=DEV).clamp(min=1)
    Gm = torch.tensor((Y.T @ Y).toarray(), device=DEV); di = (nf / nf.mean()).pow(-bb); Gm *= di[:, None] * di[None]; Gm.diagonal().add_(lam + drop / (1 - drop) * Gm.diagonal().clone())
    P = torch.cholesky_inverse(torch.linalg.cholesky(Gm)); W = -P / P.diagonal()[None]; W.diagonal().zero_(); W *= di[:, None]; W /= di[None]
    sz = torch.tensor(np.bincount(lab, minlength=F.shape[1]), dtype=torch.float32, device=DEV)
    return Y, W, torch.as_tensor(lab.astype(np.int64), device=DEV), sz
ws = (0.05, 0.1, 0.2)
def run(names):
    S = [gscore(G[g], lam, dr, bb) for g, lam, dr, bb in names]; R = np.zeros((len(S), len(ws))); R0 = 0
    for s0 in range(0, N_USERS, 1000):
        us = np.arange(s0, min(s0 + 1000, N_USERS)); x = torch.tensor(X[us].toarray(), device=DEV); v = torch.tensor(ev.V[us].toarray(), device=DEV)
        b = zt(x @ B, x) + 0.15 * zt(torch.tensor(N[us].toarray(), device=DEV), x); R0 += v.gather(1, b.masked_fill(x > 0, -1e9).topk(20).indices).sum().item()
        for j, (Y, W, lab, sz) in enumerate(S):
            g = (torch.tensor(Y[us].toarray(), device=DEV) @ W)[:, lab]; g = zt(g, x)
            for k, w in enumerate(ws): R[j, k] += v.gather(1, (b + w * g).masked_fill(x > 0, -1e9).topk(20).indices).sum().item()
    return R / ev.nv, R0 / ev.nv
best = (0,)
for g in G:
    cf_ = [(g, lam, dr, bb) for lam in (100.0, 1000.0) for dr, bb in ((0.2, 0.0), (0.2, 0.3))]; 
    if G[g].max() > 9000: cf_ = cf_[2:]
    R, r0 = run(cf_)
    for c, r in zip(cf_, R):
        print(c, int(G[g].max()) + 1, np.round(r, 5), "base", round(r0, 5), flush=True); best = max(best, (float(r.max()), c))
    torch.cuda.empty_cache()
print("BEST", best, "gain", best[0] / r0 - 1)
