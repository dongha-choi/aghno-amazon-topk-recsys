"""E101: tune collective EASE on r103 (full-catalogue R@20, all users, history masked). r101/r102 are never read here.
G = W' W (W = D_u^-a X D_i^-b) + D_i-free side grams; B = argmin with zero diagonal; score = (X D_i^-b) B (D_i^+b)."""
import sys, json, time; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, pandas as pd, torch
from src import cf
from src.data import PROC, N_USERS, N_ITEMS, load_train, load_item_meta
from src.split import random_split
DEV = "cuda"; tr = load_train(); fit, val = random_split(tr, 0.1, seed=103); X = cf.to_csr(fit); X.data[:] = 1
gt = np.zeros(1); V = cf.to_csr(val); V.data[:] = 1
nv = np.minimum(np.asarray(V.sum(1)).ravel(), 20).sum()
def emb(n, c=True):
    e = np.load(PROC / "emb" / f"{n}.npy").astype(np.float32)
    if c: e -= e.mean(0)
    return torch.tensor(e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9), device=DEV)
Eb, Ec = emb("bge"), emb("clip"); m = load_item_meta(["item_id", "store", "categories"]).set_index("item_id").reindex(range(N_ITEMS))
st = torch.tensor(pd.factorize(m.store.astype(str))[0], device=DEV); ct = torch.tensor(pd.factorize(m.categories.astype(str))[0], device=DEV)
n_u = torch.tensor(np.asarray(X.sum(1)).ravel(), dtype=torch.float32, device=DEV); n_i = torch.tensor(np.asarray(X.sum(0)).ravel(), dtype=torch.float32, device=DEV).clamp(min=1)
import scipy.sparse as sp
def score(p):
    w = (n_u / n_u.mean()).pow(-p["a"]).cpu().numpy(); di = (n_i / n_i.mean()).pow(-p["b"])
    Xw = sp.diags(np.sqrt(w)) @ X; G = torch.tensor((Xw.T @ Xw).toarray().astype(np.float32), device=DEV)
    G *= di[:, None] * di[None]; dg = G.diagonal().clone()
    if p["bge"]: G.addmm_(Eb, Eb.T, alpha=p["bge"])
    if p["clip"]: G.addmm_(Ec, Ec.T, alpha=p["clip"])
    if p["store"]: G += (st[:, None] == st[None]) * p["store"]
    if p["cat"]: G += (ct[:, None] == ct[None]) * p["cat"]
    G.diagonal().add_(p["lam"] + p["drop"] / (1 - p["drop"]) * dg)
    P = torch.cholesky_inverse(torch.linalg.cholesky(G)); del G
    B = -P / P.diagonal()[None]; B.diagonal().zero_(); del P; hit = 0
    for s in range(0, N_USERS, 2000):
        x = torch.tensor(X[s:s + 2000].toarray(), dtype=torch.float32, device=DEV)
        o = ((x * di) @ B / di).masked_fill(x > 0, -1e9).topk(20).indices; hit += torch.tensor(V[s:s + 2000].toarray(), device=DEV).gather(1, o).sum().item()
    del B; return hit / nv
p = dict(a=0.0, b=0.0, bge=20.0, clip=0.0, store=5.0, cat=0.0, lam=500.0, drop=0.0); best = score(p); print("E097 config", round(best, 5), flush=True)
grid = [("lam", [100, 200, 1000]), ("a", [0.25, 0.5, 0.75]), ("b", [0.15, 0.3, 0.5]), ("drop", [0.2, 0.4]), ("bge", [5, 10, 50, 100, 200]), ("clip", [5, 20, 60]), ("store", [1, 2, 10, 20]), ("cat", [1, 5, 15]), ("lam", [50, 150, 300, 700]), ("b", [0.1, 0.2, 0.4, 0.6]), ("bge", [10, 30, 70, 150]), ("store", [1, 3, 8])]
t = time.time()
for k, vs in grid:
    for v in vs:
        if v == p[k]: continue
        try: r = score({**p, k: float(v)})
        except Exception as e: print(k, v, "fail", str(e)[:60]); torch.cuda.empty_cache(); continue
        print(k, v, round(r, 5), "*" if r > best else "", f"{time.time() - t:.0f}s", flush=True)
        if r > best: best, p = r, {**p, k: float(v)}
json.dump(dict(p=p, r103=best), open(ROOT / "experiments" / "e101_best.json", "w")); print(p, best)
