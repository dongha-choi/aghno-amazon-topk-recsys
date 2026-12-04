"""E006: is the train_reviews.jsonl user order a BFS (snowball) crawl order?

Hypothesis: pop parent v from a FIFO queue, walk v's items in block order (timestamp desc; reverse also checked),
append each item's not-yet-seen reviewers. A 15-core filter (and removal of test rows) may have been applied after.

(a) parent(u) = earliest user in file order (before u) sharing a train item with u; discovery item = the shared
    item(s); users with no earlier sharing user = seed candidates.
(b) BFS signatures vs random-order null, and vs alternatives:
      - FIFO: parent rank non-decreasing along the file
      - siblings (same parent) contiguous
      - sibling order follows the discovery item position in the parent block (Spearman; sign gives desc/asc)
      - DFS / nearest-neighbour chain predict parent = immediately preceding user and short parent distance
    Note: user-centric BFS and bipartite (user+item) BFS generate the same order up to tie-breaks, so they are not
    separable with this data; DFS and NN-chain are the real alternatives.
(c) restoration rule on the random split (fit only): if the nearest siblings left/right of u share parent v but u has
    no fit item in common with v, u's discovery item is presumably held out -> candidates = v's fit items whose block
    position lies between the siblings' discovery positions (not in u's fit). Measured standalone and on top of the
    best E005/E005b rule.
Run: python experiments/e006_bfs.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

from src.data import load_train, load_reviews, N_USERS, N_ITEMS
from src.split import random_split, to_gt
from src.metrics import recall_at_k

rng = np.random.default_rng(0)
train = load_train()
rv = load_reviews(columns=["user_id", "item_id"])
first = rv.groupby("user_id")["file_pos"].min().sort_values()
FILE_ORDER = first.index.to_numpy()
# position of each (user,item) inside the user's block (0 = first row = newest review)
rv["bpos"] = rv.groupby("user_id")["file_pos"].rank(method="first").astype(int) - 1
BPOS = rv.set_index(["user_id", "item_id"])["bpos"]


def parents(inter: pd.DataFrame, order: np.ndarray) -> pd.DataFrame:
    """For every user: rank, parent rank/user, #discovery items, discovery item (min block pos in parent) + its pos.

    inter: visible (user,item) pairs. order: user_ids in crawl order (rank = index).
    """
    rank = np.empty(N_USERS, dtype=np.int64)
    rank[order] = np.arange(N_USERS)
    d = inter[["user_id", "item_id"]].copy()
    d["r"] = rank[d.user_id.to_numpy()]
    h0 = d.groupby("item_id")["r"].min()
    d["h0"] = h0.reindex(d.item_id).to_numpy()
    c = d[d.h0 < d.r]
    pr = c.groupby("user_id")["h0"].min()
    out = pd.DataFrame({"user_id": np.arange(N_USERS), "r": rank})
    out["parent_r"] = pr.reindex(out.user_id).to_numpy()
    out["parent"] = np.where(out.parent_r.notna(), order[out.parent_r.fillna(0).astype(int)], -1)
    disc = c[c.h0 == pr.reindex(c.user_id).to_numpy()].copy()
    disc["parent"] = order[disc.h0.to_numpy()]
    disc["ppos"] = BPOS.reindex(pd.MultiIndex.from_arrays([disc.parent, disc.item_id])).to_numpy()
    g = disc.sort_values("ppos").groupby("user_id")
    out["n_disc"] = g.size().reindex(out.user_id).fillna(0).astype(int).to_numpy()
    out["disc_item"] = g["item_id"].first().reindex(out.user_id).to_numpy()
    out["disc_pos"] = g["ppos"].first().reindex(out.user_id).to_numpy()        # first in block (desc walk)
    out["disc_pos_last"] = g["ppos"].last().reindex(out.user_id).to_numpy()    # last in block (asc walk)
    return out.sort_values("r").reset_index(drop=True)


def signatures(P: pd.DataFrame, name: str) -> dict:
    s = {"order": name}
    has = P.parent_r.notna()
    s["seeds"] = int((~has).sum())
    q = P[has]
    pr = q.parent_r.to_numpy()
    s["P(parent_r non-decreasing)"] = float(np.mean(np.diff(pr) >= 0))
    s["Spearman(rank, parent_r)"] = float(spearmanr(q.r, pr).statistic)
    s["P(parent = previous user)"] = float(np.mean(q.r - q.parent_r == 1))
    s["median rank - parent_r"] = float(np.median(q.r - q.parent_r))
    # sibling contiguity: segments of identical parent along the file (seeds break segments)
    p_seq = P.parent.to_numpy()
    seg_start = np.r_[True, p_seq[1:] != p_seq[:-1]]
    segs = pd.Series(p_seq[seg_start])
    segs = segs[segs >= 0]
    n_par = P.loc[has, "parent"].nunique()
    s["segments per parent"] = float(len(segs) / n_par)
    multi = P[has].groupby("parent").size()
    multi = multi[multi >= 2].index
    one_seg = segs[segs.isin(multi)].value_counts()
    s["P(siblings in 1 segment | >=2 children)"] = float(np.mean(one_seg.reindex(multi).fillna(0).to_numpy() == 1))
    # sibling order vs discovery position in parent block
    rho = []
    for _, g in q.groupby("parent"):
        if len(g) >= 3 and g.disc_pos.nunique() > 1:
            rho.append(spearmanr(g.r, g.disc_pos).statistic)
    s["mean Spearman(sibling rank, disc pos)"] = float(np.nanmean(rho)) if rho else np.nan
    s["n parents (>=3 children)"] = len(rho)
    return s


def h(t):
    print("\n" + "=" * 8, t, "=" * 8, flush=True)


# ---------------------------------------------------------------- (a), (b) on full train
h("(a)+(b) full train")
P_file = parents(train, FILE_ORDER)
P_rand = parents(train, rng.permutation(N_USERS))
sig = pd.DataFrame([signatures(P_file, "file"), signatures(P_rand, "random")]).set_index("order").T
print(sig.to_string())
print("\n#discovery items per non-seed user (file):", P_file.n_disc[P_file.parent_r.notna()].describe().round(2).to_dict())
# how often is the parent the very first user (one connected crawl) and where are seeds located
seeds = P_file[P_file.parent_r.isna()]
print("seed ranks (first 20):", seeds.r.head(20).tolist(), "| seeds in first 1% of file:",
      int((seeds.r < N_USERS * 0.01).sum()))
# BFS levels: depth via parent chain
depth = np.zeros(N_USERS, dtype=int)
pr_arr = P_file.parent_r.to_numpy()
for i in range(N_USERS):
    depth[i] = 0 if np.isnan(pr_arr[i]) else depth[int(pr_arr[i])] + 1
print("BFS depth distribution (file):", pd.Series(depth).value_counts().sort_index().head(12).to_dict())
print("depth non-decreasing along file:", float(np.mean(np.diff(depth) >= 0)))

# reviewer order within the same (parent, discovery item): by their own review timestamp of that item?
q = P_file[P_file.parent_r.notna()].merge(train[["user_id", "item_id", "timestamp"]],
                                          left_on=["user_id", "disc_item"], right_on=["user_id", "item_id"])
rho = [spearmanr(g.r, g.timestamp).statistic for _, g in q.groupby(["parent", "disc_item"]) if len(g) >= 3]
print(f"within (parent, disc item) groups: mean Spearman(rank, child's timestamp on that item) = {np.nanmean(rho):+.3f} "
      f"(n={len(rho)})")
uid = [spearmanr(g.r, g.user_id).statistic for _, g in q.groupby(["parent", "disc_item"]) if len(g) >= 3]
print(f"within (parent, disc item) groups: mean Spearman(rank, child user_id) = {np.nanmean(uid):+.3f}")
P_file.to_parquet(ROOT / "data" / "processed" / "e006_parents_full.parquet")


# ---------------------------------------------------------------- (c) restoration on random split
h("(c) restoration rule, random split seed 42 (fit only)")
fit, val = random_split(train, 0.2, seed=42)
gt = to_gt(val)
VAL = set(zip(val.user_id, val.item_id))
P = parents(fit, FILE_ORDER)
fit_items = fit.groupby("user_id")["item_id"].apply(set).to_dict()
# parent block = parent's FIT items in file order (its val/test items are invisible, as at test time)
fpos = fit.merge(BPOS.rename("bpos").reset_index(), on=["user_id", "item_id"])
block = {u: g.sort_values("bpos")[["item_id", "bpos"]].to_numpy() for u, g in fpos.groupby("user_id")}

par = P.parent.to_numpy(); dpos = P.disc_pos.to_numpy(); users_by_rank = P.user_id.to_numpy()


def restore(K_side=3, max_width=None):
    """Return {user: [(item, width)]} restoration candidates."""
    cand = {}
    for r in range(1, N_USERS - 1):
        u = users_by_rank[r]
        # nearest left / right users (within K_side) that have a parent
        L = next((r - k for k in range(1, K_side + 1) if r - k >= 0 and par[r - k] >= 0), None)
        R = next((r + k for k in range(1, K_side + 1) if r + k < N_USERS and par[r + k] >= 0), None)
        if L is None or R is None or par[L] != par[R]:
            continue
        v = par[L]
        if v == u or v not in block:
            continue
        if par[r] == v:  # u's own link to v is visible -> nothing to restore
            continue
        lo, hi = sorted((dpos[L], dpos[R]))
        b = block[v]
        sel = b[(b[:, 1] >= lo) & (b[:, 1] <= hi), 0]
        sel = [int(i) for i in sel if i not in fit_items.get(u, ())]
        if not sel or (max_width is not None and len(sel) > max_width):
            continue
        cand[u] = [(i, len(sel)) for i in sel]
    return cand


rows = []
for K in [1, 2, 3]:
    for mw in [1, 2, 3, 5, 10, None]:
        c = restore(K, mw)
        n = sum(len(v) for v in c.values())
        hit = sum((u, i) in VAL for u, l in c.items() for i, _ in l)
        rows.append(dict(K_side=K, max_width=mw if mw else "all", users=len(c), cands=n,
                         cand_per_user=n / N_USERS, precision=hit / max(n, 1), recall=hit / len(val), hits=hit))
R = pd.DataFrame(rows)
print(R.round(4).to_string(index=False))
# precision by exact width (K=1)
c = restore(1, None)
w = pd.DataFrame([(u, i, wd, (u, i) in VAL) for u, l in c.items() for i, wd in l], columns=["u", "i", "width", "hit"])
print("precision by range width (K_side=1):",
      w.groupby(w.width.clip(upper=10)).agg(n=("hit", "size"), prec=("hit", "mean")).round(4).to_dict("index"))
# how much is NOT already a gap-fill candidate (w=5)?
from src import artifact as A
T = A.gap_tiers(fit, FILE_ORDER)
w["in_gap"] = [T[u, i] > 0 for u, i in zip(w.u, w.i)]
print("share of restoration candidates already gap-fill (w<=5):", round(w.in_gap.mean(), 4),
      "| precision of the NEW ones:", round(w[~w.in_gap].hit.mean(), 4), "n new:", int((~w.in_gap).sum()))
w.to_parquet(ROOT / "data" / "processed" / "e006_restore_seed42.parquet")
