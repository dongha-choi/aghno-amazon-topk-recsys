"""E044 extra columns for any candidate store, from the store's history only (no held-out labels):
  svd_score / svd_uz / svd_urank   PureSVD (lecture L19-20): X ~ U S V^T on the binary history, score = x_u V V^T
  kmu_lift50 / kmu_lift200        user k-means (lecture L17-18) on normalised SVD user factors: share of the user's
                                  cluster (others) holding the item / item's global share
  kmi_frac200                     item k-means on SVD item factors: share of the user's history in the item's cluster
  (+ fields chosen by the E043 audit, see EXTRA)
saved as cache/e044_x_<store>/<col>.npy (row order of the store) + COMPLETE.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from src.data import N_USERS, N_ITEMS

COLS = ["svd_score", "svd_uz", "svd_urank", "kmu_lift50", "kmu_lift200", "kmi_frac200"]
K_SVD = 256


def _within_user(uu, x):
    st = np.flatnonzero(np.r_[True, uu[1:] != uu[:-1]])
    n = np.diff(np.r_[st, len(uu)]); g = np.repeat(np.arange(len(st)), n)
    mu = np.bincount(g, x) / n
    sd = np.sqrt(np.maximum(np.bincount(g, x * x) / n - mu * mu, 0))
    z = ((x - mu[g]) / (sd[g] + 1e-6)).astype(np.float32)
    r = pd.Series(-x).groupby(g).rank(method="first").to_numpy().astype(np.float32)
    return z, r


def kmeans(Z, k, iters=25, seed=0):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.as_tensor(Z, device=dev, dtype=torch.float32)
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:k].to(dev)].clone()
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        C.zero_().index_add_(0, a, X)
        cnt = torch.bincount(a, minlength=k).clamp(min=1).unsqueeze(1).float()
        C /= cnt
    return torch.cdist(X, C).argmin(1).cpu().numpy()


def compute(user_id, item_id, hist):
    """user_id/item_id: store rows (any order); hist: DataFrame user_id, item_id (the store's history)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hu, hi = hist.user_id.to_numpy(), hist.item_id.to_numpy()
    X = sp.csr_matrix((np.ones(len(hu), np.float32), (hu, hi)), shape=(N_USERS, N_ITEMS)); X.data[:] = 1
    Xt = torch.sparse_csr_tensor(torch.as_tensor(X.indptr, dtype=torch.int64), torch.as_tensor(X.indices, dtype=torch.int64),
                                 torch.as_tensor(X.data), size=X.shape).to(dev)
    torch.manual_seed(0)
    _, s, V = torch.svd_lowrank(Xt.to_dense(), q=K_SVD, niter=4)          # V: items x k
    P = (Xt @ V)                                                          # users x k  (= U S)
    uu = np.asarray(user_id, np.int64); ii = np.asarray(item_id, np.int64)
    out = {}
    sc = np.empty(len(uu), np.float32)
    for a in range(0, len(uu), 4_000_000):
        u = torch.as_tensor(uu[a:a + 4_000_000], device=dev); i = torch.as_tensor(ii[a:a + 4_000_000], device=dev)
        sc[a:a + 4_000_000] = (P[u] * V[i]).sum(1).cpu().numpy()
    out["svd_score"] = sc
    o = np.argsort(uu, kind="stable"); z, r = _within_user(uu[o], sc[o].astype(np.float64))
    inv = np.empty_like(o); inv[o] = np.arange(len(o))
    out["svd_uz"], out["svd_urank"] = z[inv], r[inv]
    # clusters
    Pu = P[:, :64].cpu().numpy(); Pu /= np.linalg.norm(Pu, axis=1, keepdims=True) + 1e-9
    Vi = (V[:, :64] * s[:64]).cpu().numpy(); Vi /= np.linalg.norm(Vi, axis=1, keepdims=True) + 1e-9
    gshare = np.asarray(X.sum(0)).ravel() / N_USERS
    for k in (50, 200):
        cl = kmeans(Pu, k, seed=k)
        M = sp.csr_matrix((np.ones(N_USERS, np.float32), (cl, np.arange(N_USERS))), shape=(k, N_USERS)) @ X   # cluster x item counts
        M = M.toarray(); size = np.bincount(cl, minlength=k).astype(np.float64)
        own = np.asarray(X[uu, ii]).ravel()                                # 1 if the row item is in the user's history
        c = (M[cl[uu], ii] - own) / np.maximum(size[cl[uu]] - 1, 1)
        out[f"kmu_lift{k}"] = (c / np.maximum(gshare[ii], 1e-6)).astype(np.float32)
    icl = kmeans(Vi, 200, seed=7)
    ucnt = pd.Series(1, index=pd.MultiIndex.from_arrays([hu, icl[hi]])).groupby(level=[0, 1]).sum()
    n = np.bincount(hu, minlength=N_USERS).astype(np.float64)
    c = ucnt.reindex(pd.MultiIndex.from_arrays([uu, icl[ii]])).fillna(0).to_numpy()
    out["kmi_frac200"] = (c / np.maximum(n[uu], 1)).astype(np.float32)
    return out


def save(dirpath, user_id, item_id, hist, extra_fn=None):
    d = Path(dirpath); d.mkdir(parents=True, exist_ok=True)
    out = compute(user_id, item_id, hist)
    if extra_fn is not None:
        out.update(extra_fn(user_id, item_id, hist))
    for c, v in out.items():
        np.save(d / f"{c}.npy", np.asarray(v, np.float32))
    json.dump(sorted(out), open(d / "COMPLETE", "w"))
    return sorted(out)
