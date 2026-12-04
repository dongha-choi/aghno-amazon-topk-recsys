"""E006b: alternative to BFS — item-major enumeration (or any process that adds all still-unseen reviewers of an item
at once: BFS also does this). Signature: for every item, its holders END in one contiguous trailing block in the file
(after the block no new holder of the item appears), while earlier holders are scattered.
Also: distance to the NEAREST earlier user sharing an item (chain / NN-ordering predicts 1).
Run: python experiments/e006b_item_major.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.data import load_train, N_USERS
from src import artifact as A

rng = np.random.default_rng(0)
train = load_train()
orders = {"file": A.file_user_order(), "random": rng.permutation(N_USERS)}
for name, order in orders.items():
    rank = np.empty(N_USERS, dtype=np.int64); rank[order] = np.arange(N_USERS)
    d = train[["user_id", "item_id"]].assign(r=lambda x: rank[x.user_id.to_numpy()]).sort_values(["item_id", "r"])
    lead, trail, first2, last2 = [], [], [], []
    for _, r in d.groupby("item_id")["r"]:
        r = r.to_numpy()
        dif = np.diff(r) == 1
        # trailing contiguous run length (ending at last holder) and leading run (starting at first holder)
        t = 1
        while t <= len(dif) and dif[-t]: t += 1
        l = 1
        while l <= len(dif) and dif[l - 1]: l += 1
        trail.append(t); lead.append(l); last2.append(dif[-1]); first2.append(dif[0])
    trail, lead = np.array(trail), np.array(lead)
    # runs that are NOT at the end of the item's holder list (interior runs of length>=2)
    print(f"[{name:6s}] P(last two holders adjacent)={np.mean(last2):.4f}  P(first two adjacent)={np.mean(first2):.4f} | "
          f"mean trailing run={trail.mean():.3f}  mean leading run={lead.mean():.3f}  "
          f"items with trailing run>=3: {(trail >= 3).sum()}  leading>=3: {(lead >= 3).sum()}")
    # nearest earlier sharing user
    import scipy.sparse as sp
    from src.cf import to_csr
    F = to_csr(train)[order].tocsr()
    near = np.full(N_USERS, -1)
    for dist in range(1, 51):
        S = np.asarray(F[dist:].multiply(F[:-dist]).sum(1)).ravel() > 0
        idx = np.flatnonzero(S) + dist
        sel = idx[near[idx] < 0]
        near[sel] = dist
    vc = pd.Series(near).value_counts()
    print(f"         nearest earlier sharer distance: d=1 {vc.get(1,0)/N_USERS:.3f}, d=2 {vc.get(2,0)/N_USERS:.3f}, "
          f"d<=5 {np.mean((near>0)&(near<=5)):.3f}, none within 50 {np.mean(near<0):.3f}")
