"""E007 re-ranking: candidate generation + features for a LightGBM LambdaRank ranker.

The same code builds candidates/features from
  - local: hist = fit (80% of train, random split seed 42), labels = held-out items, scale = 1.25
  - full : hist = whole train, no labels, scale = 1.0
`scale` corrects count-like features for the shorter history at the local stage (local history = 64% of all
interactions, full train = 80% -> neighbours/users hold 1.25x more visible items at test time):
counts and 1/d sums are multiplied by `scale`, artifact distances divided by it. CF features are within-user ranks and
z-scores, popularity is a share of all interactions, so they need no correction.
"""
import gc
import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import cf
from .artifact import file_user_order, _shift, _bin
from .data import N_USERS, N_ITEMS, load_item_meta

BIG = 1 << 20
SOURCES = ["ials", "rp3", "ease", "knn", "art", "pop"]
DAY_MS = 86_400_000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- CF models
def cf_models(ials_UV):
    U, V = ials_UV

    class Fixed:
        def score(self, Xb, users):
            return U[users] @ V.T

    return {
        "ials": lambda X: Fixed(),
        "rp3": lambda X: cf.RP3beta(alpha=0.25, beta=0.2).fit(X),
        "ease": lambda X: cf.EASE(500).fit(X),
        "knn": lambda X: cf.ItemKNN(k=None, shrink=100).fit(X),
    }


# ---------------------------------------------------------------- artifact candidates
def artifact_topk(hist, order, W=50, k=100, chunk=2000):
    """Top-k items by 1/d-weighted count of file-order neighbours (both sides, d<=W) holding the item."""
    F = _bin(cf.to_csr(hist)[order])
    n = F.shape[0]
    out = np.full((N_USERS, k), -1, dtype=np.int32)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        rows, cols, vals = [], [], []
        for d in range(1, W + 1):
            for nb_lo, nb_hi in ((s - d, e - d), (s + d, e + d)):  # left / right neighbours of rows s..e
                lo, hi = max(0, nb_lo), min(n, nb_hi)
                if hi <= lo:
                    continue
                blk = F[lo:hi].tocoo()
                rows.append(blk.row + (lo - nb_lo)); cols.append(blk.col)
                vals.append(np.full(blk.nnz, 1.0 / d, dtype=np.float32))
        S = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(e - s, N_ITEMS))  # duplicates are summed
        S = (S - S.multiply(F[s:e])).tocsr()
        S.eliminate_zeros()
        for r in range(e - s):
            a, b = S.indptr[r], S.indptr[r + 1]
            it, v = S.indices[a:b], S.data[a:b]
            if len(it) > k:
                sel = np.argpartition(-v, k)[:k]
                it, v = it[sel], v[sel]
            o = np.argsort(-v, kind="stable")
            out[order[s + r], :len(it)] = it[o]
    return out


# ---------------------------------------------------------------- candidates
def build_candidates(hist, ials_UV, order, k_ials=200, k_cf=100, k_art=100, k_pop=50, W_art=50):
    """Union of source top-k lists. Returns DataFrame(user_id, item_id, src) with src a bitmask over SOURCES."""
    X = cf.to_csr(hist)
    users = np.arange(N_USERS)
    keys, masks = [], []

    def add(arr, bit):
        u = np.repeat(users, arr.shape[1])
        it = arr.ravel()
        ok = it >= 0
        keys.append(u[ok].astype(np.int64) * N_ITEMS + it[ok])
        masks.append(np.full(ok.sum(), 1 << bit, dtype=np.int16))

    for name, mk in cf_models(ials_UV).items():
        t = time.time()
        m = mk(X)
        add(cf.topk_array(m, X, users, k_ials if name == "ials" else k_cf), SOURCES.index(name))
        del m; gc.collect()
        log(f"  cand {name} done ({time.time() - t:.0f}s)")
    add(artifact_topk(hist, order, W_art, k_art), SOURCES.index("art"))
    log("  cand art done")
    popc = np.bincount(hist.item_id, minlength=N_ITEMS)
    top = np.argsort(-popc, kind="stable")[:k_pop + 400]
    seen = X.tolil().rows
    pop_arr = np.empty((N_USERS, k_pop), dtype=np.int32)
    for u in users:
        su = set(seen[u])
        pop_arr[u] = [i for i in top if i not in su][:k_pop]
    add(pop_arr, SOURCES.index("pop"))
    keys = np.concatenate(keys); masks = np.concatenate(masks)
    o = np.argsort(keys, kind="stable")
    keys, masks = keys[o], masks[o]
    uk, start = np.unique(keys, return_index=True)
    src = np.bitwise_or.reduceat(masks, start)
    return pd.DataFrame({"user_id": (uk // N_ITEMS).astype(np.int32), "item_id": (uk % N_ITEMS).astype(np.int32),
                         "src": src.astype(np.int16)})


# ---------------------------------------------------------------- features
def add_cf_features(C, hist, ials_UV, batch=2048):
    """Per model: rank among all unseen items (0 = best) and within-user z-score."""
    X = cf.to_csr(hist)
    u_all = C.user_id.to_numpy(); i_all = C.item_id.to_numpy()
    bounds = np.searchsorted(u_all, np.arange(0, N_USERS + batch, batch))
    for name, mk in cf_models(ials_UV).items():
        t = time.time()
        m = mk(X)
        rank = np.empty(len(C), dtype=np.float32); z = np.empty(len(C), dtype=np.float32)
        for bi, s in enumerate(range(0, N_USERS, batch)):
            ub = np.arange(s, min(N_USERS, s + batch))
            Xb = X[ub]
            S = m.score(Xb, ub).astype(np.float32, copy=False)
            r, c = Xb.nonzero()
            S[r, c] = np.nan
            mu = np.nanmean(S, 1, keepdims=True); sd = np.nanstd(S, 1, keepdims=True) + 1e-9
            S[r, c] = -np.inf
            ordr = np.argsort(-S, axis=1, kind="stable")
            R = np.empty_like(ordr)
            np.put_along_axis(R, ordr, np.arange(N_ITEMS)[None, :], axis=1)
            a, b = bounds[bi], bounds[bi + 1]
            uu = u_all[a:b] - s; ii = i_all[a:b]
            rank[a:b] = R[uu, ii]
            z[a:b] = ((S[uu, ii] - mu[uu, 0]) / sd[uu, 0])
        C[f"{name}_rank"] = rank
        C[f"{name}_z"] = z
        del m; gc.collect()
        log(f"  feat {name} done ({time.time() - t:.0f}s)")


def add_artifact_features(C, hist, order, scale, W=50, chunk=2_000_000):
    """For pair (u,i): nearest holder distance left/right in file order, #holders within +-5/20/50, 1/d sum (d<=W),
    both-sides flags. Counts/sums x scale, distances / scale (visibility correction, see module doc)."""
    rank = np.empty(N_USERS, dtype=np.int64); rank[order] = np.arange(N_USERS)
    hk = np.sort(hist.item_id.to_numpy().astype(np.int64) * BIG + rank[hist.user_id.to_numpy()])
    h_item = hk // BIG; h_rank = hk % BIG
    out = {k: np.empty(len(C), dtype=np.float32) for k in
           ["art_dL", "art_dR", "art_dmin", "art_c5", "art_c20", "art_c50", "art_inv", "art_both5", "art_both20"]}
    qi_all = C.item_id.to_numpy().astype(np.int64); qr_all = rank[C.user_id.to_numpy()]
    for s in range(0, len(C), chunk):
        qi, qr = qi_all[s:s + chunk], qr_all[s:s + chunk]
        base = qi * BIG
        idx = np.searchsorted(hk, base + qr)
        right_ok = (idx < len(hk)) & (h_item[np.minimum(idx, len(hk) - 1)] == qi)
        left_ok = (idx > 0) & (h_item[np.maximum(idx - 1, 0)] == qi)
        dR = np.where(right_ok, h_rank[np.minimum(idx, len(hk) - 1)] - qr, 999).astype(np.float32)
        dL = np.where(left_ok, qr - h_rank[np.maximum(idx - 1, 0)], 999).astype(np.float32)
        cnt = {}
        for w in (5, 20, 50):
            cnt[w] = np.searchsorted(hk, base + qr + w, "right") - np.searchsorted(hk, base + qr - w, "left")
        lo = np.searchsorted(hk, base + qr - W, "left")
        n = np.searchsorted(hk, base + qr + W, "right") - lo
        rep = np.repeat(np.arange(len(qi)), n)
        off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        d = np.abs(h_rank[lo[rep] + off] - qr[rep]).astype(np.float64)
        inv = np.bincount(rep, weights=1.0 / np.maximum(d, 1), minlength=len(qi))
        sl = slice(s, s + len(qi))
        out["art_dL"][sl] = np.where(dL < 999, dL / scale, 999)
        out["art_dR"][sl] = np.where(dR < 999, dR / scale, 999)
        out["art_dmin"][sl] = np.minimum(out["art_dL"][sl], out["art_dR"][sl])
        out["art_c5"][sl] = cnt[5] * scale; out["art_c20"][sl] = cnt[20] * scale; out["art_c50"][sl] = cnt[50] * scale
        out["art_inv"][sl] = inv * scale
        out["art_both5"][sl] = (dL <= 5 * scale) & (dR <= 5 * scale)
        out["art_both20"][sl] = (dL <= 20 * scale) & (dR <= 20 * scale)
    for k, v in out.items():
        C[k] = v
    log("  feat artifact done")


def item_table(hist):
    meta = load_item_meta(columns=["item_id", "categories", "store", "price", "rating_number", "average_rating",
                                   "title"]).set_index("item_id").reindex(np.arange(N_ITEMS))
    cats = meta.categories.apply(lambda s: json.loads(s) if s else [])
    it = pd.DataFrame(index=np.arange(N_ITEMS))
    it["cat2"] = pd.Categorical(cats.apply(lambda c: c[1] if len(c) > 1 else "NA")).codes
    it["cat3"] = pd.Categorical(cats.apply(lambda c: " > ".join(c[1:3]) if len(c) > 2 else "NA")).codes
    it["store"] = pd.Categorical(meta.store.fillna("NA")).codes
    it["price"] = pd.to_numeric(meta.price, errors="coerce")
    it["rating_number"] = meta.rating_number.astype(float)
    it["average_rating"] = meta.average_rating.astype(float)
    cnt = np.bincount(hist.item_id, minlength=N_ITEMS)
    it["pop_share"] = cnt / cnt.sum()
    t_end = hist.timestamp.max()
    rec = hist[hist.timestamp >= t_end - 365 * DAY_MS]
    rc = np.bincount(rec.item_id, minlength=N_ITEMS)
    it["pop_1y_share"] = rc / max(rc.sum(), 1)
    it["store_pop_share"] = it.groupby("store")["pop_share"].transform("sum")
    return it, meta.title.fillna("").to_numpy()


def _pair_count(hist_u, hist_attr, qu, qattr, n_attr):
    """#history items of user u with attribute value a, looked up for query pairs."""
    k = np.sort(hist_u.astype(np.int64) * n_attr + hist_attr)
    uk, cnt = np.unique(k, return_counts=True)
    q = qu.astype(np.int64) * n_attr + qattr
    pos = np.searchsorted(uk, q)
    pos = np.minimum(pos, len(uk) - 1)
    return np.where(uk[pos] == q, cnt[pos], 0)


def add_item_content_user_features(C, hist, scale):
    from sklearn.feature_extraction.text import TfidfVectorizer
    it, titles = item_table(hist)
    ii = C.item_id.to_numpy(); uu = C.user_id.to_numpy()
    for c in ["cat2", "cat3", "store", "price", "rating_number", "average_rating", "pop_share", "pop_1y_share",
              "store_pop_share"]:
        C[f"i_{c}"] = it[c].to_numpy()[ii].astype(np.float32)
    n_u = np.bincount(hist.user_id, minlength=N_USERS).astype(np.float32)
    hu = hist.user_id.to_numpy(); hi = hist.item_id.to_numpy()
    for c in ["cat2", "cat3", "store"]:
        a = it[c].to_numpy().astype(np.int64); na = int(a.max()) + 2
        cnt = _pair_count(hu, a[hi], uu, a[ii], na)
        C[f"ui_{c}_frac"] = (cnt / n_u[uu]).astype(np.float32)
    C["ui_store_cnt"] = (C["ui_store_frac"] * n_u[uu] * scale).astype(np.float32)
    pr = it["price"].to_numpy()
    lp = np.log(np.where(pr > 0, pr, np.nan))
    hp = pd.Series(lp[hi]).groupby(hu).mean().reindex(np.arange(N_USERS)).to_numpy()
    C["ui_logprice_diff"] = (lp[ii] - hp[uu]).astype(np.float32)
    C["u_n_hist"] = (n_u[uu] * scale).astype(np.float32)
    C["u_mean_rating"] = hist.groupby("user_id")["rating"].mean().reindex(np.arange(N_USERS)).to_numpy()[uu].astype(
        np.float32)
    # title TF-IDF (fit on item titles only; no external model)
    T = TfidfVectorizer(min_df=2, sublinear_tf=True, ngram_range=(1, 2), max_features=100_000,
                        dtype=np.float32).fit_transform(titles).tocsr()
    hist_items = pd.Series(hi).groupby(hu).apply(np.array)
    tmax = np.zeros(len(C), dtype=np.float32); tmean = np.zeros(len(C), dtype=np.float32)
    bounds = np.searchsorted(uu, np.arange(N_USERS + 1))
    for u in range(N_USERS):
        a, b = bounds[u], bounds[u + 1]
        if a == b or u not in hist_items.index:
            continue
        S = (T[ii[a:b]] @ T[hist_items[u]].T).toarray()
        tmax[a:b] = S.max(1); tmean[a:b] = S.mean(1)
    C["ui_title_max"] = tmax; C["ui_title_mean"] = tmean
    log("  feat item/content/user done")


CF_FEATS = [f"{m}_{k}" for m in ["ials", "rp3", "ease", "knn"] for k in ["rank", "z"]]
ART_FEATS = ["art_dL", "art_dR", "art_dmin", "art_c5", "art_c20", "art_c50", "art_inv", "art_both5", "art_both20"]
# i_store (5,476-level categorical) is computed but NOT used: in E007 v1 it took 45% of the gain and overfit
# (valid R@20 0.0640 with it vs 0.0687 without). Store information enters via i_store_pop_share and ui_store_*.
ITEM_FEATS = ["i_pop_share", "i_pop_1y_share", "i_rating_number", "i_average_rating", "i_price", "i_cat2", "i_cat3",
              "i_store_pop_share"]
CONTENT_FEATS = ["ui_cat2_frac", "ui_cat3_frac", "ui_store_frac", "ui_store_cnt", "ui_logprice_diff",
                 "ui_title_max", "ui_title_mean"]
USER_FEATS = ["u_n_hist", "u_mean_rating"]
CAT_FEATS = ["i_cat2", "i_cat3"]
ALL_FEATS = CF_FEATS + ART_FEATS + ITEM_FEATS + CONTENT_FEATS + USER_FEATS


def build(hist, ials_UV, scale, order=None):
    order = file_user_order() if order is None else order
    log("candidates")
    C = build_candidates(hist, ials_UV, order)
    log(f"  {len(C):,} pairs, {len(C) / N_USERS:.1f}/user")
    add_cf_features(C, hist, ials_UV)
    add_artifact_features(C, hist, order, scale)
    add_item_content_user_features(C, hist, scale)
    return C
