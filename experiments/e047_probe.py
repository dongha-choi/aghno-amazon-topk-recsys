"""E047 probe: co-occurrence aggregations (max / Jaccard / conditional / lift over the user history).
E044 probe (same LR probe as E043 b) of src/feats_e044 PureSVD / k-means columns.\nE043 (b) unused-field audit on r101 (fit = 90%, labels = held-out 10%), candidate rows = top-200 of the V2 OOF
LGB pnqw score. For each candidate field (computed from fit only -> no holdout leak), incremental value over the
current score: logistic regression [score, rank buckets] vs + field (z, nan flag), fit on half of the users,
evaluated on the other half (delta log-loss x1e4, delta AUC inside rank 21-200), plus R@20 if re-sorted by the
+field model. Outputs experiments/e043/audit_b.csv
"""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss

from src.data import load_train, load_item_meta, PROC, N_USERS, N_ITEMS
from src.split import random_split

OUT = ROOT / "experiments" / "e043"; OUT.mkdir(exist_ok=True)
SC = PROC / "scores" / "e030"
t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

train = load_train()
fit, val = random_split(train, 0.1, seed=101)
S = pd.concat([pd.read_parquet(SC / f"lgb_fix_pnqw_s101_r1_{h}.parquet") for h in ("AB", "BA")], ignore_index=True)
S = S.sort_values(["user_id", "score"], ascending=[True, False])
S["rank"] = S.groupby("user_id").cumcount() + 1
S = S[S["rank"] <= 200].reset_index(drop=True)
S = S.merge(val[["user_id", "item_id"]].assign(y=1), how="left", on=["user_id", "item_id"])
S["y"] = S.y.fillna(0).astype(np.int8)
den = val.groupby("user_id").size().clip(upper=20)
log("rows", len(S), "pos", S.y.sum())
uu, ii = S.user_id.to_numpy(), S.item_id.to_numpy()

# ------------------------------------------------------------------ fields: E047 co-occurrence aggregations
import scipy.sparse as sp, torch
X = sp.csr_matrix((np.ones(len(fit), np.float32), (fit.user_id.to_numpy(), fit.item_id.to_numpy())), shape=(N_USERS, N_ITEMS)); X.data[:] = 1
C = (X.T @ X).toarray().astype(np.float32); np.fill_diagonal(C, 0)          # item x item co-occurrence
cnt = np.asarray(X.sum(0)).ravel().astype(np.float32)
dev = "cuda"
Ct = torch.as_tensor(C, device=dev); cn = torch.as_tensor(cnt, device=dev)
F = {k: np.zeros(len(S), np.float32) for k in ["co_sum", "co_max", "co_nhist", "co_jac_max", "co_cond_max", "co_cond_sum", "co_lift_max"]}
hist = fit.groupby("user_id").item_id.apply(np.array)
st = np.r_[0, np.flatnonzero(uu[1:] != uu[:-1]) + 1, len(uu)]
for a_, b_ in zip(st[:-1], st[1:]):
    h = torch.as_tensor(hist[uu[a_]], device=dev); c = torch.as_tensor(ii[a_:b_], device=dev)
    M = Ct[h][:, c]                                   # hist x cand
    jac = M / (cn[h][:, None] + cn[c][None, :] - M).clamp(min=1)
    cond = M / cn[h][:, None].clamp(min=1)            # P(cand | hist item)
    lift = M * 36043.0 / (cn[h][:, None] * cn[c][None, :]).clamp(min=1)
    F["co_sum"][a_:b_] = M.sum(0).cpu().numpy(); F["co_max"][a_:b_] = M.max(0).values.cpu().numpy()
    F["co_nhist"][a_:b_] = (M > 0).sum(0).float().cpu().numpy() / len(h)
    F["co_jac_max"][a_:b_] = jac.max(0).values.cpu().numpy()
    F["co_cond_max"][a_:b_] = cond.max(0).values.cpu().numpy(); F["co_cond_sum"][a_:b_] = cond.sum(0).cpu().numpy()
    F["co_lift_max"][a_:b_] = (lift * (M >= 2)).max(0).values.cpu().numpy()
log("features", list(F))
# ------------------------------------------------------------------ incremental value
rng = np.random.default_rng(0)
half = rng.random(N_USERS) < 0.5
A = half[uu]; B = ~A
rb = np.digitize(S["rank"].to_numpy(), [3, 6, 11, 21, 31, 51, 101, 151])
base_X = np.column_stack([S.score.to_numpy(), np.eye(9)[rb]])
y = S.y.to_numpy()
def fitev(Xm):
    m = LogisticRegression(C=1.0, max_iter=300).fit(Xm[A], y[A])
    p = m.predict_proba(Xm[B])[:, 1]
    return p
p0 = fitev(base_X)
mask_tail = (S["rank"].to_numpy()[B] > 20)
ll0 = log_loss(y[B], p0); auc0 = roc_auc_score(y[B][mask_tail], p0[mask_tail])
def r20(p):
    d = pd.DataFrame({"u": uu[B], "p": p, "y": y[B]}).sort_values(["u", "p"], ascending=[True, False])
    d["k"] = d.groupby("u").cumcount()
    h = d[d.k < 20].groupby("u").y.sum()
    return h.sum() / den.reindex(np.unique(uu[B])).sum()
r0 = r20(p0)
log(f"base ll {ll0:.6f} tail AUC {auc0:.4f} R20 {r0:.5f}")
rows = []
for name, v in F.items():
    v = np.asarray(v, np.float64)
    nan = ~np.isfinite(v); vv = np.where(nan, np.nanmedian(v[~nan]) if (~nan).any() else 0, v)
    q = pd.Series(vv).rank(pct=True).to_numpy()  # rank-transform
    cols = [q, q * q] + ([nan.astype(float)] if nan.any() else [])
    p = fitev(np.column_stack([base_X] + cols))
    rows.append(dict(field=name, d_ll_x1e4=(ll0 - log_loss(y[B], p)) * 1e4,
                     d_tail_auc=roc_auc_score(y[B][mask_tail], p[mask_tail]) - auc0, d_r20=r20(p) - r0,
                     uni_auc=roc_auc_score(y, vv), nan_share=float(nan.mean())))
    log(rows[-1])
R = pd.DataFrame(rows).sort_values("d_ll_x1e4", ascending=False)
R.to_csv(OUT / "probe_e047.csv", index=False); print(R.to_string())
