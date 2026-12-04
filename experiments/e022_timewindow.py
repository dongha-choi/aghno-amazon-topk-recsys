"""E022: time-window co-purchase signal, standalone (no ranker).

Split: random_split seed 42 (ratio 0.2), fit = 80%. All pair statistics are computed on fit only.
Matrices C_w[i,j] = #users who bought both i and j in fit with |t_i - t_j| <= w  (w = 1d, 7d, 30d, inf).
Normalisation = ItemKNN cosine: C_w / (sqrt(pop_i * pop_j) + shrink), shrink 100, pop = fit item count
(so w=inf reproduces src.cf.ItemKNN(k=None, shrink=100) exactly).
Scores:
  sum     : s_u(j) = sum_{i in fit_u} W_w[i,j]
  burst   : history item i weighted by 1 + log(1 + #other fit_u items within 7 days of t_i)
            (holdout timestamps are unknown at test time, so "temporally close" can only be measured inside the history)
  kernel  : extra matrix variant, pair weight exp(-|dt| / tau) instead of a hard window (tau 7d, 30d)
Also: share of same-day pairs, triple-level hit rate of same-day vs other pairs, extra coverage over ItemKNN top-200.
Run: python experiments/e022_timewindow.py
"""
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data import load_train, N_ITEMS, N_USERS
from src.split import random_split, to_gt
from src.metrics import recall_at_k
from src import cf

OUT = ROOT / "experiments" / "e022"
OUT.mkdir(exist_ok=True)
DAY = 86_400_000
SHRINK = 100.0
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


train = load_train()
fit, val = random_split(train, 0.2, seed=42)
gt = to_gt(val)
users = np.array(sorted(gt))
X = cf.to_csr(fit)
pop = np.asarray(X.sum(0)).ravel().astype(np.float64)
norm = np.sqrt(pop)
Y = cf.to_csr(val)  # holdout indicator

# ---- all ordered within-user pairs (i != j) with |dt| in days -------------------------------------------------------
f = fit.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
uid, it, ts = f.user_id.to_numpy(), f.item_id.to_numpy(), f.timestamp.to_numpy()
starts = np.r_[0, np.flatnonzero(np.diff(uid)) + 1, len(uid)]
PI, PJ, DT, SAMECAL = [], [], [], []
for s, e in zip(starts[:-1], starts[1:]):
    ii, tt = it[s:e], ts[s:e]
    a, b = np.triu_indices(e - s, 1)
    PI.append(ii[a]); PJ.append(ii[b]); DT.append(np.abs(tt[b] - tt[a])); SAMECAL.append(tt[a] // DAY == tt[b] // DAY)
PI, PJ = np.concatenate(PI).astype(np.int32), np.concatenate(PJ).astype(np.int32)
DT = np.concatenate(DT).astype(np.int64)
SAMECAL = np.concatenate(SAMECAL)
log(f"unordered within-user pairs (fit): {len(PI):,}")


def build(weight):
    """Symmetric cosine-normalised matrix from per-pair weights (unordered pairs, mirrored)."""
    m = weight > 0
    r = np.r_[PI[m], PJ[m]]; c = np.r_[PJ[m], PI[m]]; w = np.r_[weight[m], weight[m]].astype(np.float32)
    C = sp.csr_matrix((w, (r, c)), shape=(N_ITEMS, N_ITEMS), dtype=np.float32)
    C.sum_duplicates()
    C = C.tocoo()
    C.data = (C.data / (norm[C.row] * norm[C.col] + SHRINK + 1e-8)).astype(np.float32)
    return C.tocsr()


# map pair -> row positions in f for burst weights (vectorised by rebuilding with positions)
POS_A, POS_B = [], []
for s, e in zip(starts[:-1], starts[1:]):
    a, b = np.triu_indices(e - s, 1)
    POS_A.append(a + s); POS_B.append(b + s)
POS_A, POS_B = np.concatenate(POS_A), np.concatenate(POS_B)
m7 = DT <= 7 * DAY
near7 = np.bincount(POS_A[m7], minlength=len(it)) + np.bincount(POS_B[m7], minlength=len(it))
burst_w = (1.0 + np.log1p(near7)).astype(np.float32)
Xburst = sp.csr_matrix((burst_w, (uid, it)), shape=(N_USERS, N_ITEMS), dtype=np.float32)
log(f"burst: share of fit items with >=1 own item within 7d = {np.mean(near7 > 0):.3f}")


def evaluate(W, Xin, name):
    """Return top-200 array for gt users; seen (fit) items excluded."""
    top = np.empty((len(users), 200), dtype=np.int32)
    for s in range(0, len(users), 2048):
        ub = users[s:s + 2048]
        S = (Xin[ub] @ W)
        S = S.toarray() if sp.issparse(S) else np.asarray(S)
        r, c = X[ub].nonzero()
        S[r, c] = -np.inf
        part = np.argpartition(-S, 200, axis=1)[:, :200]
        ps = np.take_along_axis(S, part, 1)
        top[s:s + 2048] = np.take_along_axis(part, np.argsort(-ps, axis=1, kind="stable"), 1)
    p = {int(u): row for u, row in zip(users, top)}
    r20, r200 = recall_at_k(p, gt, 20), recall_at_k(p, gt, 200)
    log(f"{name:28s} nnz={W.nnz if sp.issparse(W) else W.size:>11,}  R@20={r20:.5f}  R@200={r200:.4f}")
    return top, r20, r200


def hitmask(top):
    """bool (n_users x 200): candidate is a holdout item."""
    return np.array([np.isin(row, gt[int(u)]) for u, row in zip(users, top)])


rows = []
# ---- reference ItemKNN (dense, src.cf) -------------------------------------------------------------------------------
knn = cf.ItemKNN(k=None, shrink=SHRINK).fit(X)
top_knn, a, b = evaluate(knn.W, X, "ItemKNN (src.cf, ref)")
rows.append(dict(model="ItemKNN src.cf", r20=a, r200=b))
del knn
hit_knn = hitmask(top_knn)
denom200 = sum(min(len(gt[int(u)]), 200) for u in users)

windows = {"1d": 1, "7d": 7, "30d": 30, "inf": None}
tops = {}
for wname, wd in windows.items():
    w = np.ones(len(DT), np.float32) if wd is None else (DT <= wd * DAY).astype(np.float32)
    W = build(w)
    for mode, Xin in [("sum", X), ("burst", Xburst)]:
        name = f"win {wname} {mode}"
        top, a, b = evaluate(W, Xin, name)
        h = hitmask(top)
        new = (h & ~np.array([np.isin(row, tk) for row, tk in zip(top, top_knn)])).sum()
        rows.append(dict(model=name, nnz=W.nnz, r20=a, r200=b, new_hits_vs_knn200=int(new),
                         new_cov_pts=new / denom200))
        tops[name] = top
        log(f"    new holdout hits outside ItemKNN top-200: {new:,} ({new / denom200:.4f} of R@200 denom)")
    del W
for tau in [7, 30]:
    W = build(np.exp(-DT / (tau * DAY)).astype(np.float32))
    top, a, b = evaluate(W, X, f"kernel tau={tau}d sum")
    h = hitmask(top)
    new = (h & ~np.array([np.isin(row, tk) for row, tk in zip(top, top_knn)])).sum()
    rows.append(dict(model=f"kernel tau={tau}d sum", nnz=W.nnz, r20=a, r200=b, new_hits_vs_knn200=int(new),
                     new_cov_pts=new / denom200))
    del W

# combined: union of ItemKNN top-200 and 1d top-200 coverage (how much a second candidate list adds)
for name in ["win 1d sum", "win 7d sum", "win 30d sum"]:
    t = tops[name]
    inter = np.mean([len(np.intersect1d(a, b)) for a, b in zip(t, top_knn)])
    log(f"overlap {name} vs ItemKNN top-200: mean |∩| = {inter:.1f}/200")
    for r in rows:
        if r["model"] == name:
            r["overlap_knn200"] = inter
pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False, float_format="%.5f")

# ---- pair statistics ---------------------------------------------------------------------------------------------------
stats = {
    "pairs_unordered": int(len(DT)),
    "share_dt0_exact": float(np.mean(DT == 0)),
    "share_same_calendar_day": float(np.mean(SAMECAL)),
    "share_le_1d": float(np.mean(DT <= DAY)),
    "share_le_7d": float(np.mean(DT <= 7 * DAY)),
    "share_le_30d": float(np.mean(DT <= 30 * DAY)),
    "share_gt_365d": float(np.mean(DT > 365 * DAY)),
}
log("pair dt shares:", json.dumps(stats))

# triple-level hit rate: for user u, history item i, candidate j (j not in fit_u), with (i,j) in a pair class B:
#   precision = #(u,i,j) with j in holdout_u / #(u,i,j).  Classes defined on fit pairs aggregated over users
#   (the user's own pairs are included in the aggregation; their j is in fit_u so they are excluded as candidates).
ag = pd.DataFrame({"i": np.minimum(PI, PJ), "j": np.maximum(PI, PJ), "same": SAMECAL, "d30": DT <= 30 * DAY})
ag = ag.groupby(["i", "j"]).agg(cnt=("same", "size"), same=("same", "sum"), d30=("d30", "sum")).reset_index()
classes = {
    "all pairs": np.ones(len(ag), bool),
    "has same-day": ag.same.to_numpy() > 0,
    "never same-day": ag.same.to_numpy() == 0,
    "never within 30d": ag.d30.to_numpy() == 0,
    "cnt=1 & same-day": (ag.cnt.to_numpy() == 1) & (ag.same.to_numpy() > 0),
    "cnt=1 & not same-day": (ag.cnt.to_numpy() == 1) & (ag.same.to_numpy() == 0),
    "cnt=2 & both same-day": (ag.cnt.to_numpy() == 2) & (ag.same.to_numpy() == 2),
    "cnt=2 & none same-day": (ag.cnt.to_numpy() == 2) & (ag.same.to_numpy() == 0),
}
hr = []
Xs = X.astype(np.float32)
for cname, m in classes.items():
    i, j = ag.i.to_numpy()[m], ag.j.to_numpy()[m]
    B = sp.csr_matrix((np.ones(2 * len(i), np.float32), (np.r_[i, j], np.r_[j, i])), shape=(N_ITEMS, N_ITEMS))
    tot = hit = 0.0
    for s in range(0, len(users), 4096):
        ub = users[s:s + 4096]
        M = (Xs[ub] @ B).tocsr()              # (u,j) -> #history items i paired with j
        seen = M.multiply(Xs[ub])
        hit += M.multiply(Y[ub]).sum()
        tot += M.sum() - seen.sum()
    hr.append(dict(pair_class=cname, n_pairs=int(m.sum()), triples=int(tot), hits=int(hit), hit_rate=hit / tot))
    log(f"hit rate {cname:24s} pairs={m.sum():>10,} triples={tot:>14,.0f} hit={hit / tot:.6f}")
hr = pd.DataFrame(hr)
hr["lift_vs_all"] = hr.hit_rate / hr.hit_rate.iloc[0]
hr.to_csv(OUT / "pair_hit_rate.csv", index=False, float_format="%.6g")
json.dump(stats, open(OUT / "pair_stats.json", "w"), indent=1)
log("done")
