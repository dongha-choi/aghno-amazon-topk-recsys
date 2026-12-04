"""E002: Ordering Artifact analysis.

Orderings compared:
  file  : user rank by first appearance in train_reviews.jsonl
  id    : user_id order (= test.csv row order, since test.csv is sorted by user_id)
  random: random permutation (null baseline)
For a pair of users at rank distance d we measure:
  share  : P(the two users share >= 1 train item)
  jacc   : mean Jaccard of train item sets
  val_hit: for the random local split, fraction of user u's held-out items found in train of users within +-d
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy.sparse as sp

from src.data import load_train, load_reviews, N_USERS, N_ITEMS
from src.split import random_split

train = load_train()
rv = load_reviews(columns=["user_id", "item_id"])
first = rv.groupby("user_id")["file_pos"].min().sort_values()
file_order = first.index.to_numpy()
print("users contiguous in file? runs =", int((rv.user_id != rv.user_id.shift()).sum()), "users =", rv.user_id.nunique())
print("corr(user_id, file rank) =", np.corrcoef(file_order, np.arange(N_USERS))[0, 1])
rng = np.random.default_rng(0)
orders = {"file": file_order, "id": np.arange(N_USERS), "random": rng.permutation(N_USERS)}

def mat(df):
    return sp.csr_matrix((np.ones(len(df)), (df.user_id, df.item_id)), shape=(N_USERS, N_ITEMS))

X = mat(train)
deg = np.asarray(X.sum(1)).ravel()
D = [1, 2, 3, 5, 10, 20, 50, 100, 1000, 10000]
print("\n[pairwise item sharing by rank distance d]  share=P(overlap>=1), jacc=mean Jaccard")
for name, order in orders.items():
    Xo = X[order]; dg = deg[order]
    row = []
    for d in D:
        inter = np.asarray(Xo[:-d].multiply(Xo[d:]).sum(1)).ravel()
        jac = inter / (dg[:-d] + dg[d:] - inter)
        row.append(f"d={d}: {np.mean(inter>0):.3f}/{jac.mean():.4f}")
    print(f"{name:7s}", " | ".join(row))

# Predictive value: held-out items found among neighbours' train items
fit, val = random_split(train, 0.2, seed=42)
F = mat(fit); V = mat(val)
nval = V.sum()
print("\n[val_hit: share of held-out items present in fit-items of users within +-w ranks]  (avg #neighbour items in parens)")
for name, order in orders.items():
    Fo = F[order].tocsr(); Vo = V[order].tocsr()
    row = []
    for w in [1, 2, 5, 10, 20, 50]:
        # neighbour union via banded sum
        N = sp.csr_matrix(Fo.shape)
        for s in range(1, w + 1):
            up = sp.vstack([Fo[s:], sp.csr_matrix((s, N_ITEMS))]); dn = sp.vstack([sp.csr_matrix((s, N_ITEMS)), Fo[:-s]])
            N = N + up + dn
        N = (N > 0).astype(float)
        # exclude own fit items (can't be val anyway)
        hit = Vo.multiply(N).sum() / nval
        row.append(f"w={w}: {hit:.3f} ({N.sum()/N_USERS:.0f})")
    print(f"{name:7s}", " | ".join(row))

# Simple artifact recommender: score items by distance-weighted count in neighbours' fit items
from src.metrics import recall_at_k
from src.split import to_gt
gt = to_gt(val)
popc = np.bincount(fit.item_id, minlength=N_ITEMS).astype(float)
for name in ["file", "id", "random"]:
    order = orders[name]; Fo = F[order].tocsr()
    for w in [5, 20]:
        S = sp.csr_matrix(Fo.shape)
        for s in range(1, w + 1):
            wt = 1.0 / s
            S = S + wt * sp.vstack([Fo[s:], sp.csr_matrix((s, N_ITEMS))]) + wt * sp.vstack([sp.csr_matrix((s, N_ITEMS)), Fo[:-s]])
        S = S.toarray() + 1e-6 * popc / popc.max()  # pop tie-break
        S[Fo.nonzero()] = -np.inf
        top = np.argpartition(-S, 20, axis=1)[:, :20]
        preds = {int(order[r]): top[r].tolist() for r in range(N_USERS)}
        print(f"artifact-rec order={name:6s} w={w:2d} recall@20={recall_at_k(preds, gt):.4f}")
