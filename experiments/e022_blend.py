"""E022 follow-up: does the 1d/7d window add anything on top of ItemKNN?

(a) score blend ItemKNN + lam * window (both cosine/shrink 100, same scale), R@20 / R@200
(b) control for "extra coverage": how many new holdout hits a different CF model (RP3beta a=0.4 b=0.2) adds over
    ItemKNN top-200, versus the window lists (E022 main: 1d 3,276 / 7d 3,467 / 30d 3,692).
Run: python experiments/e022_blend.py
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data import load_train, N_ITEMS
from src.split import random_split, to_gt
from src.metrics import recall_at_k
from src import cf

DAY = 86_400_000
T0 = time.time()
train = load_train()
fit, val = random_split(train, 0.2, seed=42)
gt = to_gt(val)
users = np.array(sorted(gt))
X = cf.to_csr(fit)
norm = np.sqrt(np.asarray(X.sum(0)).ravel().astype(np.float64))

f = fit.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
uid, it, ts = f.user_id.to_numpy(), f.item_id.to_numpy(), f.timestamp.to_numpy()
st = np.r_[0, np.flatnonzero(np.diff(uid)) + 1, len(uid)]
PI, PJ, DT = [], [], []
for s, e in zip(st[:-1], st[1:]):
    a, b = np.triu_indices(e - s, 1)
    PI.append(it[s:e][a]); PJ.append(it[s:e][b]); DT.append(np.abs(ts[s:e][b] - ts[s:e][a]))
PI, PJ, DT = np.concatenate(PI), np.concatenate(PJ), np.concatenate(DT)


def window(days):
    m = DT <= days * DAY
    C = sp.coo_matrix((np.ones(2 * m.sum(), np.float32), (np.r_[PI[m], PJ[m]], np.r_[PJ[m], PI[m]])),
                      shape=(N_ITEMS, N_ITEMS)).tocsr().tocoo()
    C.data = (C.data / (norm[C.row] * norm[C.col] + 100.0)).astype(np.float32)
    return C.tocsr()


def top200(score_fn):
    top = np.empty((len(users), 200), np.int32)
    for s in range(0, len(users), 2048):
        ub = users[s:s + 2048]
        S = score_fn(ub)
        r, c = X[ub].nonzero()
        S[r, c] = -np.inf
        part = np.argpartition(-S, 200, 1)[:, :200]
        top[s:s + 2048] = np.take_along_axis(part, np.argsort(-np.take_along_axis(S, part, 1), 1, kind="stable"), 1)
    return top


def rec(top):
    p = {int(u): r for u, r in zip(users, top)}
    return recall_at_k(p, gt, 20), recall_at_k(p, gt, 200)


def new_hits(top, ref):
    return int(sum(np.isin(np.setdiff1d(t, r), gt[int(u)]).sum() for u, t, r in zip(users, top, ref)))


rows = []
knn = cf.ItemKNN(k=None, shrink=100).fit(X)
Wk = knn.W
del knn
top_k = top200(lambda ub: np.asarray(X[ub] @ Wk))
rows.append(dict(model="ItemKNN", lam=0, r20=rec(top_k)[0], r200=rec(top_k)[1], new_hits_vs_knn200=0))
print(rows[-1], f"{time.time() - T0:.0f}s", flush=True)
for days in [1, 7]:
    Ww = window(days)
    for lam in [0.25, 0.5, 1.0, 2.0]:
        t = top200(lambda ub: np.asarray(X[ub] @ Wk) + lam * (X[ub] @ Ww).toarray())
        r20, r200 = rec(t)
        rows.append(dict(model=f"ItemKNN + lam*win{days}d", lam=lam, r20=r20, r200=r200,
                         new_hits_vs_knn200=new_hits(t, top_k)))
        print(rows[-1], f"{time.time() - T0:.0f}s", flush=True)
del Wk
rp3 = cf.RP3beta(alpha=0.4, beta=0.2).fit(X)
t = top200(lambda ub: rp3.score(X[ub]))
r20, r200 = rec(t)
rows.append(dict(model="RP3beta a0.4 b0.2 (control)", lam=None, r20=r20, r200=r200, new_hits_vs_knn200=new_hits(t, top_k)))
print(rows[-1], f"{time.time() - T0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(ROOT / "experiments" / "e022" / "blend.csv", index=False, float_format="%.5f")
