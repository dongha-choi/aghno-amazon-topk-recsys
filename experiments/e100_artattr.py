"""E100 diagnostic (no training): does file-order adjacency depend on (a) attributes of the neighbour's review, (b) the item?
r101 fit only for attributes / clusteredness, hold-out pairs as outcome.
(a) rows = (u, v adjacent |d|<=3, i in F_v - F_u): P(i in val_u) by attribute of v's review of i, vs a control with v replaced by a
    random user (popularity/rating effects cancel): ratio file/control per attribute bin.
(b) item clusteredness c_i = (# adjacent-holder pairs d<=3 in fit) / expected under random order; reliability: split-half over disjoint
    file halves; P(hit) by c_i bin, within popularity bins."""
import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src.data import load_train, load_reviews, N_USERS, N_ITEMS
from src.split import random_split
from src.artifact import file_user_order
tr = load_train(); fit, val = random_split(tr, 0.1, seed=101)
rv = load_reviews(columns=["user_id", "item_id", "helpful_vote", "verified_purchase"]) if True else None
fit = fit.merge(rv.drop_duplicates(["user_id", "item_id"]), on=["user_id", "item_id"], how="left")
order = file_user_order(); pos = np.empty(N_USERS, int); pos[order] = np.arange(N_USERS)
fit["p"] = pos[fit.user_id]; fit = fit.sort_values(["user_id", "timestamp"])
g = fit.groupby("user_id"); fit["n"] = g.item_id.transform("size"); fit["rk"] = g.cumcount() / (fit.n - 1).clip(lower=1)
med = g.timestamp.median().reindex(range(N_USERS)); fit["pop"] = fit.groupby("item_id").item_id.transform("size")
fk = set((fit.user_id.astype(np.int64) * N_ITEMS + fit.item_id).tolist())
vk = np.sort((val.user_id.astype(np.int64) * N_ITEMS + val.item_id).to_numpy()); fka = np.sort(np.fromiter(fk, np.int64))
isin = lambda a, b: b[np.minimum(np.searchsorted(b, a), len(b) - 1)] == a
def rows(offs, perm=None):
    out = []
    P = fit.p.to_numpy() if perm is None else perm[fit.p.to_numpy()]
    inv = order if perm is None else order  # position -> user
    for d in offs:
        q = P + d; ok = (q >= 0) & (q < N_USERS); R = fit[ok]; u = order[q[ok]]
        k = u.astype(np.int64) * N_ITEMS + R.item_id.to_numpy(); nf = ~isin(k, fka)
        R = R[nf][["item_id", "rating", "helpful_vote", "verified_purchase", "timestamp", "rk", "n", "pop"]].copy()
        R["hit"] = isin(k[nf], vk); R["dt"] = np.abs(R.timestamp.to_numpy() - med.to_numpy()[u[nf]]) / 86400e3; out.append(R)
    return pd.concat(out)
offs = [-3, -2, -1, 1, 2, 3]; rng = np.random.default_rng(0)
A = rows(offs); C = pd.concat([rows(offs, rng.permutation(N_USERS)) for _ in range(6)])
print(f"file rows {len(A):,} hit {A.hit.mean()*1e3:.3f}permil | control {C.hit.mean()*1e3:.3f}")
def show(nm, fa):
    a = A.groupby(fa(A), observed=True).hit.agg(["mean", "sum", "size"]); c = C.groupby(fa(C), observed=True).hit.mean()
    print(f"-- {nm}"); [print(f"  {str(k):22s} rows {int(r['size']):8d} hits {int(r['sum']):5d} file {r['mean']*1e3:6.3f} ctrl {c.get(k, np.nan)*1e3:6.3f} excess {(r['mean']-c.get(k, 0))*1e3:6.3f}") for k, r in a.iterrows()]
show("rating", lambda D: D.rating)
show("verified", lambda D: D.verified_purchase)
show("helpful", lambda D: pd.cut(D.helpful_vote, [-1, 0, 1, 3, 10, 1e9]))
show("time rank in v's history", lambda D: pd.cut(D.rk, [-.01, 0, .2, .4, .6, .8, .999, 1]))
show("|t_vi - median t_u| days", lambda D: pd.cut(D.dt, [-1, 90, 365, 730, 1460, 1e9]))
show("year", lambda D: pd.to_datetime(D.timestamp, unit="ms").dt.year)
# (b) clusteredness
def clust(sel):
    S = fit[sel][["item_id", "p"]].sort_values(["item_id", "p"]); same = S.item_id.to_numpy()
    n = np.bincount(same, minlength=N_ITEMS); obs = np.zeros(N_ITEMS)
    for k in (1, 2, 3):
        s = (same[k:] == same[:-k]) & (np.diff(S.p.to_numpy(), 1)[:len(same) - 1] if False else True); d = S.p.to_numpy()[k:] - S.p.to_numpy()[:-k]
        obs += np.bincount(same[:-k][(same[k:] == same[:-k]) & (d <= 3)], minlength=N_ITEMS)
    return obs, n
half = N_USERS // 2
o1, n1 = clust(fit.p < half); o2, n2 = clust(fit.p >= half)
e1, e2 = n1 * (n1 - 1) / 2 * 2 * 3 / half, n2 * (n2 - 1) / 2 * 2 * 3 / half
print("obs/exp halves", o1.sum() / e1.sum(), o2.sum() / e2.sum())
# split-half reliability: rows = file positions by alternating blocks of 200 -> independent local runs
blk = (fit.p // 200) % 2
oa, na = clust(blk == 0); ob, nb = clust(blk == 1); ea, eb = na * (na - 1) * 3 / half, nb * (nb - 1) * 3 / half
tot = np.bincount(fit.item_id, minlength=N_ITEMS)
for lo, hi in ((10, 20), (20, 40), (40, 80), (80, 200), (200, 1e9)):
    m = (tot >= lo) & (tot < hi); la, lb = (oa[m] + 1) / (ea[m] + 1), (ob[m] + 1) / (eb[m] + 1)
    print(f"pop {lo}-{hi}: items {m.sum()} obs/exp {oa[m].sum()/ea[m].sum():.2f} split-half corr {np.corrcoef(la, lb)[0,1]:.3f} spearman {pd.Series(la).corr(pd.Series(lb), method='spearman'):.3f}")
o, n = clust(np.ones(len(fit), bool)); e = n * (n - 1) * 3 / N_USERS; c = (o + 1) / (e + 1)
A["c"] = c[A.item_id.to_numpy()]; C["c"] = c[C.item_id.to_numpy()]
show("item clusteredness quintile (within pop via rank)", lambda D: pd.cut(D.c, [0, .5, 1, 1.5, 2, 3, 100]))
for lo, hi in ((10, 30), (30, 60), (60, 150), (150, 1e9)):
    s = A[(A["pop"] >= lo) & (A["pop"] < hi)]; q = pd.qcut(s.c, 4, duplicates="drop"); print(lo, (s.groupby(q, observed=True).hit.mean() * 1e3).round(3).to_dict())
