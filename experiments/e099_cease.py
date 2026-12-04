"""E099: collective EASE (X'X + 20*bge gram + 5*store gram, lambda 500 = E097 fixed) scores as candidate row features.
cease_raw / cease_z / cease_pct: own history profile (CF + Content). scease_z / scease_pct: profile + 0.1 * sum_{d<=20} (1/d) x_v over
file neighbours (artifact; dropped by --no-artifact is NOT handled here -> use only with artifact on).
Leak: B and profiles use only the store's OWN history; a user's hold-out pairs are in neither the Gram nor the profile.
  python experiments/e099_cease.py r101 n101 ...     -> cache/e099_cease_<store>/<col>.npy
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, pandas as pd, torch, scipy.sparse as sp
from src import cf
from src.artifact import file_user_order
from src.data import PROC, N_USERS, N_ITEMS, load_train, load_item_meta
from e063_simfeat import store_and_hist
CACHE = PROC / "cache"; DEV = "cuda"
CEASE_FEATS = ["cease_raw", "cease_z", "cease_pct", "scease_z", "scease_pct"]


def zp(u, x):
    st = np.flatnonzero(np.r_[True, u[1:] != u[:-1]]); n = np.diff(np.r_[st, len(u)]); g = np.repeat(np.arange(len(st)), n)
    mu = np.add.reduceat(x.astype(np.float64), st) / n; sd = np.sqrt(np.maximum(np.add.reduceat(x.astype(np.float64) ** 2, st) / n - mu ** 2, 0))
    o = np.lexsort((-x, g)); r = np.empty(len(u), np.int64); r[o] = np.arange(len(u)) - np.repeat(st, n)
    return ((x - mu[g]) / (sd[g] + 1e-9)).astype(np.float32), (r / np.maximum(n[g] - 1, 1)).astype(np.float32)


def weights(X):
    bg = np.load(PROC / "emb" / "bge.npy").astype(np.float32); bg -= bg.mean(0); bg /= np.linalg.norm(bg, axis=1, keepdims=True) + 1e-9
    F = torch.tensor(bg, device=DEV); G = (F @ F.T) * 20.0
    m = load_item_meta(["item_id", "store"]).set_index("item_id").reindex(range(N_ITEMS))
    k = torch.tensor(pd.factorize(m.store.astype(str))[0], device=DEV); G += (k[:, None] == k[None]).float() * 5.0
    G += torch.tensor((X.T @ X).toarray().astype(np.float32), device=DEV); G.diagonal().add_(500.0)
    P = torch.cholesky_inverse(torch.linalg.cholesky(G)); del G
    B = -P / P.diagonal()[None, :]; B.diagonal().zero_(); return B


def main():
    train = load_train(); order = file_user_order()
    for name in sys.argv[1:]:
        d = CACHE / f"e099_cease_{name}"
        if (d / "COMPLETE").exists(): continue
        d.mkdir(parents=True, exist_ok=True); t = time.time()
        ms, hist = store_and_hist(name, train); X = cf.to_csr(hist); X.data[:] = 1; B = weights(X)
        Xo = X[order]                                                     # rows in file order
        D = sp.diags([1.0 / abs(k) for k in range(-20, 21) if k], [k for k in range(-20, 21) if k], shape=(N_USERS, N_USERS), format="csr")
        Pr = X + 0.1 * (sp.csr_matrix((np.ones(N_USERS), (order, np.arange(N_USERS))), shape=(N_USERS, N_USERS)) @ (D @ Xo)).astype(np.float32)
        u, i = np.asarray(ms.user_id, np.int64), np.asarray(ms.item_id, np.int64)
        out = {f: np.empty(len(u), np.float32) for f in ("raw", "s")}
        for s0 in range(0, N_USERS, 1000):
            us = np.arange(s0, min(s0 + 1000, N_USERS)); a, b = np.searchsorted(u, s0), np.searchsorted(u, s0 + len(us))
            ui, ii = torch.as_tensor(u[a:b] - s0, device=DEV), torch.as_tensor(i[a:b], device=DEV)
            for f, M in (("raw", X), ("s", Pr)):
                out[f][a:b] = (torch.tensor(M[us].toarray(), dtype=torch.float32, device=DEV) @ B)[ui, ii].cpu().numpy()
        assert (np.diff(u) >= 0).all()
        np.save(d / "cease_raw.npy", out["raw"])
        for f, p in (("raw", "cease"), ("s", "scease")):
            z, pc = zp(u, out[f]); np.save(d / f"{p}_z.npy", z); np.save(d / f"{p}_pct.npy", pc)
        (d / "COMPLETE").touch(); del B; torch.cuda.empty_cache()
        print(name, len(u), f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
