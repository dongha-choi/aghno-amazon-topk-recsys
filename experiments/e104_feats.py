"""E104(b): user-side ridge (dual of EASE) as candidate row features. Score of an unseen item = -A_ui, A = (K+lam I)^-1 X,
K = x D x' (item pop^-b) + wc <content profiles> + g * file-distance kernel (1/d, +-20).
  ur_z ur_pct : with the file kernel (ARTIFACT) ; un_z un_pct : same without file kernel (CF + Content)
Leak: the store's own history only; hyper-parameters from r103 (experiments/e104_best.json).
  python experiments/e104_feats.py r101 n101 ...  -> cache/e104_ur_<store>/"""
import sys; from e102_lib import *; from e101_feats import CE
from e063_simfeat import store_and_hist
from e099_cease import zp
CACHE = PROC / "cache"; UR_FEATS = ["ur_z", "ur_pct", "un_z", "un_pct"]; UR_ART = ["ur_z", "ur_pct"]
PB = json.load(open(ROOT / "experiments" / "e104_best.json"))["p"] if (ROOT / "experiments/e104_best.json").exists() else None


def solve_rows(X, C, smooth, p, u, i, iters=40, block=2500):
    """A at the candidate rows (u,i) only. X csr."""
    ni = np.maximum(np.asarray(X.sum(0)).ravel(), 1); Xw = (X @ sp.diags(np.sqrt((ni / ni.mean()) ** -p["b"]))).astype(np.float32).tocsr()
    E = user_profile(X, C, dict(bge=1.0, clip=0.7)) if p["wc"] else None
    Xt = torch.sparse_csr_tensor(torch.tensor(Xw.indptr), torch.tensor(Xw.indices.astype(np.int32)), torch.tensor(Xw.data), size=Xw.shape).to(DEV)
    K = torch.empty(N_USERS, N_USERS, device=DEV)
    for q in range(0, N_USERS, 1000):
        us = np.arange(q, min(q + 1000, N_USERS)); r = torch.sparse.mm(Xt, torch.tensor(Xw[us].toarray(), device=DEV).T).T
        if E is not None: r = r + p["wc"] * (E[us] @ E.T)
        if p["g"]: r = r + p["g"] * torch.tensor(smooth[us].toarray(), dtype=torch.float32, device=DEV)
        K[q:q + 1000] = r
    K.diagonal().add_(p["lam"]); out = np.empty(len(u), np.float32); o = np.argsort(i, kind="stable"); ib = np.searchsorted(i[o], np.arange(0, N_ITEMS + block, block))
    for k, q in enumerate(range(0, N_ITEMS, block)):
        Y = torch.tensor(X[:, q:q + block].toarray(), device=DEV).float(); x = torch.zeros_like(Y); r = Y.clone(); d = r.clone(); rs = (r * r).sum(0)
        for _ in range(iters):
            Kd = K @ d; al = rs / ((d * Kd).sum(0) + 1e-12); x += al * d; r -= al * Kd; rn = (r * r).sum(0); d = r + (rn / (rs + 1e-12)) * d; rs = rn
        t = o[ib[k]:ib[k + 1]]; out[t] = -x[torch.as_tensor(u[t], device=DEV), torch.as_tensor(i[t] - q, device=DEV)].cpu().numpy(); del Y, x, r, d
    del K; torch.cuda.empty_cache(); return out


def build(name, train, C, smooth):
    d = CACHE / f"e104_ur_{name}"
    if (d / "COMPLETE").exists(): return
    d.mkdir(parents=True, exist_ok=True); t0 = time.time(); ms, hist = store_and_hist(name, train)
    X = cf.to_csr(hist).astype(np.float32); X.data[:] = 1; X.sort_indices()
    u, i = np.asarray(ms.user_id, np.int64), np.asarray(ms.item_id, np.int64); assert (np.diff(u) >= 0).all()
    for k, p in (("ur", PB), ("un", {**PB, "g": 0.0})):
        v = solve_rows(X, C, smooth, p, u, i); assert np.isfinite(v).all(); z, pc = zp(u, v); np.save(d / f"{k}_z.npy", z); np.save(d / f"{k}_pct.npy", pc)
    (d / "COMPLETE").touch(); print(name, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    tr = load_train(); C = Content(); smooth = CE().smooth
    for s in sys.argv[1:]: build(s, tr, C, smooth)
