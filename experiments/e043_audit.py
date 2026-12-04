"""E043 (b) unused-field audit on r101 (fit = 90%, labels = held-out 10%), candidate rows = top-200 of the V2 OOF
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

# ------------------------------------------------------------------ fields
meta = load_item_meta(["item_id", "store", "categories", "details", "features", "description", "images", "main_category"]).sort_values("item_id").reset_index(drop=True)
cats = meta.categories.apply(json.loads)
det = meta.details.apply(lambda s: json.loads(s) or {})
fu, fi = fit.user_id.to_numpy(), fit.item_id.to_numpy()
F = {}

def ui_frac(g, name):
    """share of the user's fit history with the same group value as the candidate (g: item -> code, -1 = missing)."""
    g = np.asarray(g)
    k = pd.Series(1, index=pd.MultiIndex.from_arrays([fu, g[fi]])).groupby(level=[0, 1]).sum()
    n = pd.Series(fu).value_counts().reindex(range(N_USERS)).fillna(1).to_numpy()
    key = pd.MultiIndex.from_arrays([uu, g[ii]])
    c = k.reindex(key).fillna(0).to_numpy().astype(np.float64).copy()
    c[g[ii] < 0] = np.nan
    F[name + "_frac"] = c / n[uu]
    F[name + "_cnt"] = c

def code(s):
    c, _ = pd.factorize(s.replace("", np.nan)); return c
ui_frac(code(cats.apply(lambda c: "|".join(c[:4]) if len(c) >= 4 else "")), "cat4")
ui_frac(code(cats.apply(lambda c: "|".join(c) if len(c) >= 5 else "")), "leaf")
ui_frac(code(det.apply(lambda d: d.get("Department", ""))), "dept")
ui_frac(code(det.apply(lambda d: d.get("Manufacturer", ""))), "manu")
ui_frac(code(det.apply(lambda d: d.get("Brand", d.get("Brand Name", "")))), "brand")
ui_frac(code(meta.store.fillna("")), "store_ref")
ui_frac(code(meta.main_category.fillna("")), "maincat")
F["i_n_cats"] = cats.apply(len).to_numpy()[ii]
F["i_n_images"] = meta.images.apply(lambda s: len(json.loads(s))).to_numpy()[ii]
F["i_n_features"] = meta.features.apply(lambda s: len(json.loads(s))).to_numpy()[ii]
F["i_desc_len"] = meta.description.apply(lambda s: len(" ".join(json.loads(s)))).to_numpy()[ii]
F["i_n_details"] = det.apply(len).to_numpy()[ii]
F["i_discontinued"] = det.apply(lambda d: 1.0 if str(d.get("Is Discontinued By Manufacturer", "")).lower() == "yes" else 0.0).to_numpy()[ii]
def bsr(d):
    v = d.get("Best Sellers Rank")
    if isinstance(v, dict) and v:
        return float(min(v.values()))
    return np.nan
F["i_bsr"] = np.log1p(det.apply(bsr).to_numpy())[ii]

# reviews (fit pairs only)
rv = pd.read_parquet(PROC / "train_reviews.parquet", columns=["user_id", "item_id", "helpful_vote", "verified_purchase", "title", "text"])
rv = rv.merge(fit[["user_id", "item_id", "rating", "timestamp"]], on=["user_id", "item_id"])
rv["vp"] = rv.verified_purchase.astype(float); rv["hv"] = np.log1p(rv.helpful_vote)
rv["tlen"] = np.log1p(rv.text.str.len())
ist = rv.groupby("item_id").agg(i_vp=("vp", "mean"), i_hv=("hv", "mean"), i_tlen=("tlen", "mean"), i_rate=("rating", "mean"), i_rate_sd=("rating", "std"))
ust = rv.groupby("user_id").agg(u_vp=("vp", "mean"), u_hv=("hv", "mean"), u_tlen=("tlen", "mean"), u_rate_sd=("rating", "std"))
for c in ist:
    F[c] = ist[c].reindex(range(N_ITEMS)).to_numpy()[ii]
for c in ust:
    F[c] = ust[c].reindex(range(N_USERS)).to_numpy()[uu]
F["vp_diff"] = F["i_vp"] - F["u_vp"]
# user's mean rating on same-store items (store affinity quality)
store = code(meta.store.fillna(""))
rs = pd.Series(rv.rating.to_numpy(), index=pd.MultiIndex.from_arrays([rv.user_id.to_numpy(), store[rv.item_id.to_numpy()]])).groupby(level=[0, 1]).mean()
F["ui_store_rating"] = rs.reindex(pd.MultiIndex.from_arrays([uu, store[ii]])).to_numpy()
# fine time kernels: item fit reviews within +-k days of ANY of the user's fit timestamps / item total
DAY = 86400000
ts, = [fit.timestamp.to_numpy()]
o = np.lexsort((ts, fi)); ts_s = ts[o]; starts = np.searchsorted(fi[o], np.arange(N_ITEMS + 1))
icnt = np.diff(starts)
day = ((ts - ts.min()) // DAY).astype(np.int64); ND = int(day.max()) + 2
cum = np.zeros((N_ITEMS, ND + 1), np.int32)
np.add.at(cum, (fi, day + 1), 1); cum = np.cumsum(cum, 1, out=cum)
ud = pd.Series(day).groupby(fu).apply(lambda x: np.unique(x.to_numpy()))
st = np.r_[0, np.flatnonzero(uu[1:] != uu[:-1]) + 1, len(uu)]
for kd in (3, 30):
    out = np.zeros(len(S), np.float32)
    for a, b in zip(st[:-1], st[1:]):
        t = ud[uu[a]]
        lo = np.clip(t - kd, 0, ND - 1); hi = np.clip(t + kd, 0, ND - 1)
        keep = np.r_[True, lo[1:] > hi[:-1]]
        L = lo[keep]; H = np.maximum.reduceat(hi, np.flatnonzero(keep))
        c = cum[ii[a:b]]
        out[a:b] = (c[:, H + 1] - c[:, L]).sum(1)
    F[f"t_kern{kd}_cnt"] = out
    F[f"t_kern{kd}_share"] = out / np.maximum(icnt[ii], 1)
    log("time kernel", kd)
del cum
# item recency relative to user: item's last fit review - user's last
imax = pd.Series(ts).groupby(fi).max().reindex(range(N_ITEMS)).to_numpy()
imin = pd.Series(ts).groupby(fi).min().reindex(range(N_ITEMS)).to_numpy()
umax = pd.Series(ts).groupby(fu).max().reindex(range(N_USERS)).to_numpy()
umin = pd.Series(ts).groupby(fu).min().reindex(range(N_USERS)).to_numpy()
F["t_item_last_minus_ulast_d"] = (imax[ii] - umax[uu]) / DAY
F["t_item_first_minus_ufirst_d"] = (imin[ii] - umin[uu]) / DAY
ov = np.minimum(imax[ii], umax[uu]) - np.maximum(imin[ii], umin[uu])
F["t_overlap_frac_user"] = np.clip(ov, 0, None) / np.maximum(umax[uu] - umin[uu], DAY)
F["t_overlap_frac_item"] = np.clip(ov, 0, None) / np.maximum(imax[ii] - imin[ii], DAY)
log("features", len(F))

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
R.to_csv(OUT / "audit_b.csv", index=False); print(R.to_string())
