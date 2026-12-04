"""E019: positives missed by the candidate generator (seed-42 local store, E015 candidate set = E016/E017 rows).

For every held-out pair (seed-42 random split 0.2) flag covered = in the masked candidate rows of
data/processed/cache/e015_local_trall_evall, and describe covered vs missed by
  item popularity in fit, user-history share of the item's store / cat2 / cat3, bge rank (centred mean-cos and
  item-kNN K=20 sum, among the user's unseen items), iALS rank (seed-42 factors), distance in file order to the
  nearest user whose fit history holds the item.
Then estimates, per candidate source, recall gain over the current candidate set and new candidates per user:
  bge mean-cos top-N, iALS top-N (beyond what the store already has), file neighbours within +-d (union of their fit
  items), most frequent store of the user -> top-N popular items of that store.
Outputs: experiments/e019/pairs.parquet (per pair), tables *.csv, log. GPU (CUDA) for the rank computations.
"""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import importlib.util

from src.data import load_train, load_item_meta, PROC, N_USERS, N_ITEMS
from src.split import random_split
from src import cf, rerank as RR, rerank_v5 as R5, rerank_v6 as R6
from src.artifact import file_user_order

OUT = ROOT / "experiments" / "e019"; OUT.mkdir(exist_ok=True)
CACHE = PROC / "cache"
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
dev = "cuda"
T0 = time.time()


def log(m):
    print(f"{time.time() - T0:7.0f}s {m}", flush=True)


train = load_train()
fit, val = random_split(train, 0.2, seed=42)
X = cf.to_csr(fit)                                   # users x items (fit)
ms = R6.MergedStore(CACHE / "e015_local_trall_evall", CACHE / "e009_local")
mk = R5.row_mask(ms.src, "e015", False)
ckey = np.sort(ms.user_id[mk].astype(np.int64) * N_ITEMS + ms.item_id[mk])
vu, vi = val.user_id.to_numpy(), val.item_id.to_numpy()
vkey = vu.astype(np.int64) * N_ITEMS + vi
P = pd.DataFrame({"user_id": vu, "item_id": vi})
P["covered"] = np.isin(vkey, ckey)
n_val = len(P)
log(f"{n_val:,} held-out pairs, covered {P.covered.mean():.4f}, candidates/user {len(ckey) / N_USERS:.0f}")

# ---- item popularity / content match
pop = np.bincount(fit.item_id, minlength=N_ITEMS)
P["pop"] = pop[vi]
it = RR.item_table(fit)[0]
for c in ["cat2", "cat3", "store"]:
    code = it[c].to_numpy()
    h = pd.DataFrame({"u": fit.user_id.to_numpy(), "k": code[fit.item_id.to_numpy()]})
    cnt = h.groupby(["u", "k"]).size()
    n_u = np.bincount(fit.user_id, minlength=N_USERS)
    key = pd.MultiIndex.from_arrays([vu, code[vi]])
    P[f"{c}_frac"] = cnt.reindex(key).fillna(0).to_numpy() / n_u[vu]
log("popularity / content done")

# ---- file-order distance to the nearest holder of the item (fit histories)
order = file_user_order()
rank = np.empty(N_USERS, np.int64); rank[order] = np.arange(N_USERS)
Xc = X.tocsc()
dist = np.full(n_val, 10 ** 6, np.int64)
P_sorted = P.reset_index().sort_values("item_id")
ii, rr = P_sorted.item_id.to_numpy(), rank[P_sorted.user_id.to_numpy()]
bounds = np.searchsorted(ii, np.arange(N_ITEMS + 1))
dd = np.full(len(ii), 10 ** 6, np.int64)
for i in np.flatnonzero(np.diff(bounds)):
    h = np.sort(rank[Xc.indices[Xc.indptr[i]:Xc.indptr[i + 1]]])
    if len(h) == 0:
        continue
    q = rr[bounds[i]:bounds[i + 1]]
    p = np.searchsorted(h, q)
    left = np.where(p > 0, q - h[np.maximum(p - 1, 0)], 10 ** 6)
    right = np.where(p < len(h), h[np.minimum(p, len(h) - 1)] - q, 10 ** 6)
    dd[bounds[i]:bounds[i + 1]] = np.minimum(left, right)
dist[P_sorted["index"].to_numpy()] = dd
P["nb_dist"] = dist
log("file-order distance done")

# ---- GPU ranks: bge mean-cos, bge kNN20, iALS (among unseen items)
U, V = e5.ials_factors("seed42", fit)
Ut, Vt = torch.tensor(U, device=dev), torch.tensor(V, device=dev)
emb = R5.Emb(fit)
Ec = emb.centred("bge")
W = emb.knn("bge", 20)
users = np.arange(N_USERS)
Pv = P.sort_values(["user_id"]).reset_index()
pu, pi = Pv.user_id.to_numpy(), Pv.item_id.to_numpy()
pb = np.searchsorted(pu, np.arange(N_USERS + 1))
ranks = {k: np.zeros(len(Pv), np.int64) for k in ("r_bge_mean", "r_bge_knn", "r_ials")}
zero_knn = np.zeros(len(Pv), bool)
NMAX = 500
top = {k: np.zeros((N_USERS, NMAX), np.int32) for k in ("bge_mean", "ials")}
B = 1024
for s in range(0, N_USERS, B):
    ub = users[s:s + B]
    Xb = X[ub].tocoo()
    r_ = torch.tensor(Xb.row, device=dev, dtype=torch.int64); c_ = torch.tensor(Xb.col, device=dev, dtype=torch.int64)
    Xs = torch.sparse_coo_tensor(torch.stack([r_, c_]), torch.ones(len(r_), device=dev), (len(ub), N_ITEMS))
    Pm = torch.nn.functional.normalize(torch.zeros(len(ub), Ec.shape[1], device=dev).index_add_(0, r_, Ec[c_]), dim=1)
    S = {"bge_mean": Pm @ Ec.T, "bge_knn": torch.sparse.mm(Xs, W), "ials": Ut[ub] @ Vt.T}
    a, b = pb[ub[0]], pb[ub[-1] + 1]
    lu = torch.tensor(pu[a:b] - ub[0], device=dev); li = torch.tensor(pi[a:b].astype(np.int64), device=dev)
    for k, M in S.items():
        M[r_, c_] = -torch.inf
        v = M[lu, li]
        ranks[f"r_{k}"][a:b] = ((M[lu] > v[:, None]).sum(1) + 1).cpu().numpy()
        if k == "bge_knn":
            zero_knn[a:b] = (v <= 0).cpu().numpy()
        if k in top:
            top[k][ub] = torch.topk(M, NMAX, dim=1).indices.cpu().numpy()
    del S, Pm, Xs
for k, v in ranks.items():
    P.loc[Pv["index"].to_numpy(), k] = v
P.loc[Pv["index"].to_numpy(), "bge_knn_zero"] = zero_knn
emb.free()
log("GPU ranks done")
P.to_parquet(OUT / "pairs.parquet", index=False)

# ---- distribution tables (covered vs missed)
def tab(col, bins, labels):
    c = pd.cut(P[col], bins=bins, labels=labels, right=True)
    t = pd.crosstab(c, P.covered.map({True: "covered", False: "missed"}))
    t["share_of_missed"] = t["missed"] / t["missed"].sum()
    t["coverage_in_bin"] = t["covered"] / (t["covered"] + t["missed"])
    return t.reset_index().rename(columns={col: "bin"})


tables = {
    "pop": tab("pop", [-1, 0, 2, 5, 10, 20, 50, 100, 300, 10 ** 9], ["0", "1-2", "3-5", "6-10", "11-20", "21-50", "51-100", "101-300", "300+"]),
    "store_frac": tab("store_frac", [-1, 0, 0.1, 0.25, 0.5, 1.01], ["0", "(0,.1]", "(.1,.25]", "(.25,.5]", "(.5,1]"]),
    "cat2_frac": tab("cat2_frac", [-1, 0, 0.1, 0.25, 0.5, 1.01], ["0", "(0,.1]", "(.1,.25]", "(.25,.5]", "(.5,1]"]),
    "cat3_frac": tab("cat3_frac", [-1, 0, 0.1, 0.25, 0.5, 1.01], ["0", "(0,.1]", "(.1,.25]", "(.25,.5]", "(.5,1]"]),
    "nb_dist": tab("nb_dist", [0, 1, 2, 5, 10, 20, 50, 100, 1000, 10 ** 7], ["1", "2", "3-5", "6-10", "11-20", "21-50", "51-100", "101-1000", ">1000/none"]),
}
rb = [0, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10 ** 6]
rl = ["1-20", "21-50", "51-100", "101-200", "201-500", "501-1k", "1k-2k", "2k-5k", ">5k"]
for k in ("r_bge_mean", "r_bge_knn", "r_ials"):
    tables[k] = tab(k, rb, rl)
for k, t in tables.items():
    t.to_csv(OUT / f"tab_{k}.csv", index=False)
    log(f"--- {k}\n{t.to_string(index=False)}")
log(f"missed with bge_knn20 score 0: {P.loc[~P.covered, 'bge_knn_zero'].mean():.3f}")

# ---- coverage gain estimates
cset = ckey
miss = ~P.covered.to_numpy()
rows = []


def gain_from_lists(name, L):
    """L: (N_USERS, N) item lists -> recall gain over current candidates, new candidates/user."""
    k = np.repeat(np.arange(N_USERS, dtype=np.int64), L.shape[1]) * N_ITEMS + L.ravel()
    new = ~np.isin(k, cset)
    g = np.isin(vkey[miss], k[new]).sum() / n_val
    rows.append(dict(source=name, recall_gain=g, new_per_user=new.sum() / N_USERS,
                     hits_per_1k_new=1000 * np.isin(vkey[miss], k[new]).sum() / max(new.sum(), 1)))
    log(json.dumps(rows[-1]))


for N in (50, 100, 200, 500):
    gain_from_lists(f"bge_mean_top{N}", top["bge_mean"][:, :N])
    gain_from_lists(f"ials_top{N}", top["ials"][:, :N])
# file neighbours within +-d: union of fit items
Xo = X[order].tocsr()
for d in (1, 2, 3, 5, 10):
    A = sp.csr_matrix(Xo.shape, dtype=np.float32)
    for s_ in range(1, d + 1):
        Z = sp.csr_matrix((s_, N_ITEMS), dtype=np.float32)
        A = A + sp.vstack([Z, Xo[:-s_]]).tocsr() + sp.vstack([Xo[s_:], Z]).tocsr()
    A = A.tocoo()
    uu = order[A.row]
    k = np.unique(uu.astype(np.int64) * N_ITEMS + A.col)
    k = k[~np.isin(k, (fit.user_id.to_numpy().astype(np.int64) * N_ITEMS + fit.item_id.to_numpy()))]
    new = ~np.isin(k, cset)
    hit = np.isin(vkey[miss], k[new]).sum()
    rows.append(dict(source=f"file_nb_pm{d}", recall_gain=hit / n_val, new_per_user=new.sum() / N_USERS,
                     hits_per_1k_new=1000 * hit / max(new.sum(), 1)))
    log(json.dumps(rows[-1]))
# user's most frequent store -> top-N popular items of that store (unseen, popularity order)
meta_store = load_item_meta(columns=["item_id", "store"]).set_index("item_id").reindex(np.arange(N_ITEMS)).store
st_cat = pd.Categorical(meta_store.fillna("NA"))
st, na = st_cat.codes, list(st_cat.categories).index("NA")
h = pd.DataFrame({"u": fit.user_id.to_numpy(), "s": st[fit.item_id.to_numpy()]})
h = h[h.s != na]
top_store = h.groupby("u").s.agg(lambda x: x.value_counts().index[0])
o = np.lexsort((-pop, st))
grp = pd.Series(np.arange(N_ITEMS)[o]).groupby(st[o]).apply(np.array)
seen_l = fit.groupby("user_id").item_id.apply(set)
for N in (10, 20, 50):
    ks = []
    for u, s_ in top_store.items():
        sv = seen_l.get(u, set())
        ks.extend(u * N_ITEMS + int(i) for i in [i for i in grp[s_] if i not in sv][:N])
    k = np.array(ks, np.int64)
    new = ~np.isin(k, cset)
    hit = np.isin(vkey[miss], k[new]).sum()
    rows.append(dict(source=f"top_store_pop{N}", recall_gain=hit / n_val, new_per_user=new.sum() / N_USERS,
                     hits_per_1k_new=1000 * hit / max(new.sum(), 1)))
    log(json.dumps(rows[-1]))
pd.DataFrame(rows).to_csv(OUT / "coverage_gain.csv", index=False)
json.dump(dict(n_val=n_val, covered=float(P.covered.mean()), cands_per_user=len(ckey) / N_USERS,
               missed_cold_pop0=float((P["pop"][~P.covered] == 0).mean())), open(OUT / "summary.json", "w"), indent=1)
log("done")
