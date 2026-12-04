"""E044 probe (same LR probe as E043 b) of src/feats_e044 PureSVD / k-means columns.\nE043 (b) unused-field audit on r101 (fit = 90%, labels = held-out 10%), candidate rows = top-200 of the V2 OOF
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

# ------------------------------------------------------------------ fields: E044 PureSVD / k-means
from src import feats_e044 as FX
F = FX.compute(uu, ii, fit)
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
R.to_csv(OUT / "probe_e044.csv", index=False); print(R.to_string())
