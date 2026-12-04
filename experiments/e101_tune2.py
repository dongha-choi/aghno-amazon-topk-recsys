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
from sklearn.feature_extraction.text import TfidfVectorizer
from src.artifact import file_user_order
mm = load_item_meta(["item_id", "title", "categories", "main_category"]).set_index("item_id").reindex(range(N_ITEMS))
TF = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english").fit_transform(mm.title.fillna("").astype(str))
print("title tfidf", TF.shape, flush=True); TG = torch.tensor((TF @ TF.T).toarray().astype(np.float32), device="cpu")
def plist(x):
    try: x = json.loads(x) if isinstance(x, str) else x
    except Exception: x = [x]
    return [str(y) for y in (x if x is not None else [])] if isinstance(x, (list, tuple, np.ndarray)) else [str(x)]
cp = mm.categories.map(plist); lv = [torch.tensor(pd.factorize(cp.map(lambda z: "|".join(z[:k])))[0], device=DEV) for k in (2, 3, 4)]
order = file_user_order(); pos = np.empty(N_USERS, int); pos[order] = np.arange(N_USERS)
O = [k for k in range(-20, 21) if k]; D = sp.diags([1.0 / abs(k) for k in O], O, shape=(N_USERS, N_USERS), format="csr")
NBR = sp.csr_matrix((np.ones(N_USERS), (order, np.arange(N_USERS))), shape=(N_USERS, N_USERS)) @ (D @ X[order])
NBR = NBR.tocsr().astype(np.float32)
def score(p):
    w = (n_u / n_u.mean()).pow(-p["a"]).cpu().numpy(); di = (n_i / n_i.mean()).pow(-p["b"])
    Xw = sp.diags(np.sqrt(w)) @ X; G = torch.tensor((Xw.T @ Xw).toarray().astype(np.float32), device=DEV)
    G *= di[:, None] * di[None]; dg = G.diagonal().clone()
    if p["bge"]: G.addmm_(Eb, Eb.T, alpha=p["bge"])
    if p["title"]: G.add_(TG.to(DEV), alpha=p["title"])
    for q, L in enumerate(lv):
        if p[f"c{q+2}"]: G += (L[:, None] == L[None]) * p[f"c{q+2}"]
    if p["clip"]: G.addmm_(Ec, Ec.T, alpha=p["clip"])
    if p["store"]: G += (st[:, None] == st[None]) * p["store"]
    if p["cat"]: G += (ct[:, None] == ct[None]) * p["cat"]
    G.diagonal().add_(p["lam"] + p["drop"] / (1 - p["drop"]) * dg)
    P = torch.cholesky_inverse(torch.linalg.cholesky(G)); del G
    B = -P / P.diagonal()[None]; B.diagonal().zero_(); del P; hit = 0
    for s in range(0, N_USERS, 2000):
        x = torch.tensor(X[s:s + 2000].toarray(), dtype=torch.float32, device=DEV)
        xx = x + p["beta"] * torch.tensor(NBR[s:s + 2000].toarray(), device=DEV) if p["beta"] else x
        o = ((xx * di) @ B / di).masked_fill(x > 0, -1e9).topk(20).indices; hit += torch.tensor(V[s:s + 2000].toarray(), device=DEV).gather(1, o).sum().item()
    del B; return hit / nv
p = dict(a=0.25, b=0.2, bge=10.0, clip=5.0, store=2.0, cat=1.0, lam=700.0, drop=0.0, title=0.0, c2=0.0, c3=0.0, c4=0.0, beta=0.0)
if len(sys.argv) > 1: p.update(json.loads(sys.argv[1]))
best = score(p); print("start", round(best, 5), flush=True); t = time.time()
grid = [("a", [0.0, 0.5, 0.75]), ("title", [2, 5, 10, 20, 40, 80]), ("c3", [0.1, 0.3, 1]), ("c2", [0.05, 0.2]), ("c4", [0.2, 0.5, 1.5]), ("cat", [0, 0.5, 2, 3]), ("store", [0.5, 1, 1.5, 3]), ("bge", [0, 3, 6, 15, 20]), ("clip", [0, 2, 10, 15]), ("lam", [400, 500, 900, 1200, 1600]), ("b", [0.1, 0.15, 0.25, 0.3]), ("drop", [0.1, 0.2]), ("a", [0.0, 0.1, 0.4, 0.6]), ("beta", [0.02, 0.05, 0.1, 0.2, 0.4]), ("title", [1, 5, 15, 30, 60])]
for k, vs in grid:
    for v in vs:
        if v == p[k]: continue
        r = score({**p, k: float(v)}); r = float(r)
        if r > best: best, p = r, {**p, k: float(v)}; print(k, v, round(r, 5), "*", f"{time.time() - t:.0f}s", flush=True)
    json.dump(dict(p=p, r103=float(best)), open(ROOT / "experiments" / "e101_best.json", "w"))
print(p, best, f"{time.time() - t:.0f}s")
