"""E043 diagnosis (r101 0.1 split, V2 OOF scores of LGB pnqw = E038 recipe, AB+BA = all users).
(a) loss decomposition: held-out pairs -> top-20 hit / in candidates rank 21+ / not in candidates; oracle R@20
    (best 20 inside the candidate set). For pairs NOT in the candidates: share caught by each signal and its cost
    (flagged non-candidate unseen items per user, density = caught pairs per 1k flagged), on a user sample.
    signals: file neighbours +-d, item active in user's span (fit count inside [tmin, tmax]), co-purchase count
    with the user's history, same store / cat3 / Department, bge centred mean-cos top-N.
(b) unused-field audit: for each field not in the 55 features, lift on held-out pairs among the candidates
    (positive rate by field bucket) and AUC of the field alone on candidate rows (sample).
Outputs experiments/e043/*.json, *.csv
"""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data import load_train, load_item_meta, PROC, N_USERS, N_ITEMS
from src.split import random_split
from src.artifact import file_user_order

OUT = ROOT / "experiments" / "e043"; OUT.mkdir(exist_ok=True)
SC = PROC / "scores" / "e030"
t0 = time.time()
def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)

train = load_train()
fit, val = random_split(train, 0.1, seed=101)
log("fit", len(fit), "val", len(val))
S = pd.concat([pd.read_parquet(SC / f"lgb_fix_pnqw_s101_r1_{h}.parquet") for h in ("AB", "BA")], ignore_index=True)
S = S.sort_values(["user_id", "score"], ascending=[True, False])
S["rank"] = S.groupby("user_id").cumcount() + 1
log("cand rows", len(S), "users", S.user_id.nunique(), "cand/user", len(S) / S.user_id.nunique())

V = val[["user_id", "item_id"]].merge(S[["user_id", "item_id", "rank"]], how="left", on=["user_id", "item_id"])
den = V.groupby("user_id").size().clip(upper=20).sum()
hit = (V["rank"] <= 20); inc = V["rank"].notna()
res = {"n_val": int(len(V)), "denominator": int(den), "R@20": float(hit.sum() / den),
       "share_top20": float(hit.mean()), "share_cand_rank21+": float((inc & ~hit).mean()), "share_not_in_cand": float((~inc).mean()),
       "coverage": float(inc.mean())}
orc = V[inc].groupby("user_id").size().clip(upper=20).sum()
res["oracle_R@20"] = float(orc / den)
for lo, hi in [(21, 30), (31, 50), (51, 100), (101, 200), (201, 500), (501, 10**9)]:
    res[f"share_rank_{lo}-{hi}"] = float(((V["rank"] >= lo) & (V["rank"] <= hi)).mean())
# oracle with top-K budget: if ranks <= K were perfect
for K in (30, 50, 100):
    q = V[V["rank"] <= K].groupby("user_id").size().clip(upper=20).sum()
    res[f"oracle_top{K}_R@20"] = float(q / den)
log(json.dumps(res, indent=1))

# ---------------------------------------------------------------- signals for missed pairs (user sample)
rng = np.random.default_rng(0)
users = np.sort(rng.choice(np.unique(val.user_id), 4000, replace=False))
X = sp.csr_matrix((np.ones(len(fit), np.float32), (fit.user_id.to_numpy(), fit.item_id.to_numpy())), shape=(N_USERS, N_ITEMS))
X.data[:] = 1
Xu = X[users].toarray() > 0
cand = np.zeros((len(users), N_ITEMS), bool)
pos = {u: k for k, u in enumerate(users)}
Su = S[S.user_id.isin(users)]
cand[Su.user_id.map(pos).to_numpy(), Su.item_id.to_numpy()] = True
gt = np.zeros_like(cand)
Vu = val[val.user_id.isin(users)]
gt[Vu.user_id.map(pos).to_numpy(), Vu.item_id.to_numpy()] = True
pool = ~Xu & ~cand                     # unseen, not candidate
missed = gt & pool
n_missed = int(missed.sum()); log("sample missed pairs", n_missed, "pool/user", pool.sum(1).mean())
sig = {}
def rep(name, F):
    F = F & pool
    c = int((F & missed).sum()); f = int(F.sum())
    sig[name] = dict(catch_share=c / n_missed, flagged_per_user=f / len(users), per1k=1000 * c / max(f, 1))
    log(name, sig[name])
base = 1000 * n_missed / pool.sum(); log("base density per1k", base)

# file neighbours
order = file_user_order()                    # user ids in file order
rank_of = np.empty(N_USERS, np.int64); rank_of[order] = np.arange(len(order))
for d in (1, 2, 5, 10, 20, 50):
    F = np.zeros_like(cand)
    for k, u in enumerate(users):
        p = rank_of[u]; nb = order[max(0, p - d):p + d + 1]; nb = nb[nb != u]
        F[k] = np.asarray(X[nb].sum(0)).ravel() > 0
    rep(f"file_nb_pm{d}", F)
    if d == 10: F10 = F
# time span activity
ts = fit.timestamp.to_numpy(); uid = fit.user_id.to_numpy(); iid = fit.item_id.to_numpy()
umin = pd.Series(ts).groupby(uid).min().reindex(range(N_USERS)).to_numpy()
umax = pd.Series(ts).groupby(uid).max().reindex(range(N_USERS)).to_numpy()
o = np.lexsort((ts, iid)); ts_s, iid_s = ts[o], iid[o]
starts = np.searchsorted(iid_s, np.arange(N_ITEMS + 1))
cnt_span = np.zeros((len(users), N_ITEMS), np.int32)
lo_, hi_ = umin[users], umax[users]
for i in range(N_ITEMS):
    a, b = starts[i], starts[i + 1]
    if b > a:
        t = ts_s[a:b]
        cnt_span[:, i] = np.searchsorted(t, hi_, "right") - np.searchsorted(t, lo_, "left")
icnt = np.diff(starts)
for k in (1, 3, 10):
    rep(f"span_cnt>={k}", cnt_span >= k)
frac = cnt_span / np.maximum(icnt, 1)
rep("span_frac>=0.8&cnt>=3", (frac >= 0.8) & (cnt_span >= 3))
# co-purchase
C = (sp.csr_matrix(Xu.astype(np.float32)) @ X.T.tocsr()) @ X      # users x items co-occurrence count
C = C.toarray() if sp.issparse(C) else np.asarray(C)
for k in (1, 3, 10):
    rep(f"copurchase>={k}", C >= k)
# top-N by co-purchase within pool
def topn(score, n):
    s = np.where(pool, score, -np.inf)
    idx = np.argpartition(-s, n, axis=1)[:, :n]
    F = np.zeros_like(cand); F[np.arange(len(users))[:, None], idx] = True
    return F & np.isfinite(s)
for n in (50, 200):
    rep(f"copurchase_top{n}", topn(C.astype(np.float64), n))
# store / cat3 / department
meta = load_item_meta(["item_id", "store", "categories", "details"]).sort_values("item_id")
store = pd.factorize(meta.store.fillna(""))[0]
cats = meta.categories.apply(json.loads)
cat3 = pd.factorize(cats.apply(lambda c: "|".join(c[:3])))[0]
cat4 = pd.factorize(cats.apply(lambda c: "|".join(c[:4])))[0]
leaf = pd.factorize(cats.apply(lambda c: "|".join(c)))[0]
det = meta.details.apply(json.loads)
dept = pd.factorize(det.apply(lambda d: (d or {}).get("Department", "")))[0]
manu = pd.factorize(det.apply(lambda d: (d or {}).get("Manufacturer", "")))[0]
for nm, g in [("store", store), ("cat3", cat3), ("cat4", cat4), ("leafcat", leaf), ("dept", dept), ("manufacturer", manu)]:
    G = np.zeros((len(users), g.max() + 1), bool)
    r, c = np.nonzero(Xu); G[r, g[c]] = True
    rep(f"same_{nm}", G[:, g])
# bge centred mean cos
E = np.load(PROC / "emb" / "bge.npy").astype(np.float32)
E = E - E.mean(0); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
M = (Xu.astype(np.float32) @ E); M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
cos = M @ E.T
for n in (50, 200, 500):
    rep(f"bge_meanc_top{n}", topn(cos, n))
pop = icnt.astype(np.float64)
for n in (50, 200):
    rep(f"pop_top{n}", topn(np.broadcast_to(pop, cand.shape).copy(), n))
rep("span_pop_top200", topn(cnt_span.astype(np.float64), 200))
# union of everything reasonable
res["signals"] = sig; res["base_per1k"] = base; res["sample_missed"] = n_missed
json.dump(res, open(OUT / "diag_a.json", "w"), indent=1)
log("done a")
