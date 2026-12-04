"""E009 re-ranking v2: wider candidates, extra features, on-disk column store (fits in 16 GB RAM).

Extends src/rerank.py (E007, kept unchanged for reproducibility).
New candidate sources: iALS top-500 (was 200), artifact 1/d top-100 with W=100 and W=200, content (title TF-IDF
profile of the user's history, cosine top-50).
New features:
  art_c100, art_c200, art_d2, art_d5 (2nd/5th nearest holder distance), art_conc200 (share of the item's holders
  within +-200 of the user), ials_isim_max/mean (cosine of iALS item vectors: candidate vs history items),
  nb_cos / nb_pct (cosine of the mean iALS vector of the +-20 file neighbours with the item vector, and its
  percentile among the user's candidates), dup_partner (a near-duplicate-text partner account holds the item, E008).
"""
import gc
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import cf, rerank as RR
from .artifact import file_user_order
from .data import N_USERS, N_ITEMS, load_item_meta, load_reviews

SOURCES = RR.SOURCES + ["art100", "art200", "content"]   # bit i <-> SOURCES[i]; "ials" = top-500 here
BIT = {s: 1 << i for i, s in enumerate(SOURCES)}
log = RR.log


class ColStore:
    """Column store on disk (one .npy per column). Mimics the parts of a DataFrame used by src/rerank.py."""

    def __init__(self, path, base: pd.DataFrame | None = None):
        self.path = Path(path)
        if base is not None:
            if self.path.exists():
                shutil.rmtree(self.path)
            self.path.mkdir(parents=True)
            for c in base.columns:
                self[c] = base[c].to_numpy()
        self.n = len(np.load(self.path / "user_id.npy", mmap_mode="r"))

    def __len__(self):
        return self.n

    def __getitem__(self, name):
        return pd.Series(np.load(self.path / f"{name}.npy", mmap_mode="r"), copy=False)

    def __setitem__(self, name, arr):
        np.save(self.path / f"{name}.npy", np.ascontiguousarray(np.asarray(arr)))

    def __getattr__(self, name):
        if name.startswith("_") or name in ("path", "n"):
            raise AttributeError(name)
        p = Path(self.__dict__["path"]) / f"{name}.npy"
        if p.exists():
            return pd.Series(np.load(p, mmap_mode="r"), copy=False)
        raise AttributeError(name)

    def has(self, name):
        return (self.path / f"{name}.npy").exists()

    def frame(self, cols, rows=None):
        out = {}
        for c in cols:
            a = np.load(self.path / f"{c}.npy", mmap_mode="r")
            out[c] = np.asarray(a[rows] if rows is not None else a)
        return pd.DataFrame(out)


# ---------------------------------------------------------------- content candidates
def title_tfidf():
    from sklearn.feature_extraction.text import TfidfVectorizer
    titles = load_item_meta(columns=["item_id", "title"]).set_index("item_id").reindex(np.arange(N_ITEMS)).title
    return TfidfVectorizer(min_df=2, sublinear_tf=True, ngram_range=(1, 2), max_features=100_000,
                           dtype=np.float32).fit_transform(titles.fillna("")).tocsr()


def content_topk(hist, T, k=50, batch=2048):
    """Cosine between the user's summed history TF-IDF profile and every item title; top-k unseen."""
    X = cf.to_csr(hist)
    P = (X @ T).tocsr()
    nrm = np.sqrt(np.asarray(P.multiply(P).sum(1)).ravel()) + 1e-9
    P = sp.diags(1 / nrm) @ P
    TT = T.T.tocsc()
    out = np.empty((N_USERS, k), dtype=np.int32)
    for s in range(0, N_USERS, batch):
        ub = np.arange(s, min(N_USERS, s + batch))
        S = (P[ub] @ TT).toarray()
        r, c = X[ub].nonzero()
        S[r, c] = -np.inf
        part = np.argpartition(-S, k, axis=1)[:, :k]
        o = np.argsort(-np.take_along_axis(S, part, 1), axis=1, kind="stable")
        out[ub] = np.take_along_axis(part, o, 1)
    return out


def build_candidates(hist, ials_UV, order, T):
    X = cf.to_csr(hist)
    users = np.arange(N_USERS)
    keys, masks = [], []

    def add(arr, src):
        u = np.repeat(users, arr.shape[1]); it = arr.ravel(); ok = it >= 0
        keys.append(u[ok].astype(np.int64) * N_ITEMS + it[ok])
        masks.append(np.full(ok.sum(), BIT[src], dtype=np.int32))

    for name, mk in RR.cf_models(ials_UV).items():
        m = mk(X)
        add(cf.topk_array(m, X, users, 500 if name == "ials" else 100), name)
        del m; gc.collect()
        log(f"  cand {name}")
    for src, W in [("art", 50), ("art100", 100), ("art200", 200)]:
        add(RR.artifact_topk(hist, order, W, 100), src)
        log(f"  cand {src}")
    popc = np.bincount(hist.item_id, minlength=N_ITEMS)
    top = np.argsort(-popc, kind="stable")[:450]
    seen = X.tolil().rows
    pa = np.empty((N_USERS, 50), dtype=np.int32)
    for u in users:
        su = set(seen[u]); pa[u] = [i for i in top if i not in su][:50]
    add(pa, "pop")
    add(content_topk(hist, T, 50), "content")
    log("  cand pop/content")
    keys = np.concatenate(keys); masks = np.concatenate(masks)
    o = np.argsort(keys, kind="stable"); keys, masks = keys[o], masks[o]
    uk, start = np.unique(keys, return_index=True)
    src = np.bitwise_or.reduceat(masks, start)
    return pd.DataFrame({"user_id": (uk // N_ITEMS).astype(np.int32), "item_id": (uk % N_ITEMS).astype(np.int32),
                         "src": src.astype(np.int32)})


# ---------------------------------------------------------------- extra features
def add_artifact_extra(C, hist, order, scale, W=200, chunk=500_000):
    rank = np.empty(N_USERS, dtype=np.int64); rank[order] = np.arange(N_USERS)
    hk = np.sort(hist.item_id.to_numpy().astype(np.int64) * RR.BIG + rank[hist.user_id.to_numpy()])
    h_rank = hk % RR.BIG
    popc = np.bincount(hist.item_id, minlength=N_ITEMS).astype(np.float32)
    qi_all = C.item_id.to_numpy().astype(np.int64); qr_all = rank[C.user_id.to_numpy()]
    P = len(qi_all)
    out = {k: np.empty(P, dtype=np.float32) for k in ["art_c100", "art_c200", "art_d2", "art_d5", "art_conc200"]}
    for s in range(0, P, chunk):
        qi, qr = qi_all[s:s + chunk], qr_all[s:s + chunk]
        base = qi * RR.BIG
        c100 = np.searchsorted(hk, base + qr + 100, "right") - np.searchsorted(hk, base + qr - 100, "left")
        lo = np.searchsorted(hk, base + qr - W, "left")
        n = np.searchsorted(hk, base + qr + W, "right") - lo
        rep = np.repeat(np.arange(len(qi)), n)
        off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        d = np.abs(h_rank[lo[rep] + off] - qr[rep])
        o = np.lexsort((d, rep)); rep, d = rep[o], d[o]
        pos = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
        d2 = np.full(len(qi), 999.0); d5 = np.full(len(qi), 999.0)
        m = pos == 1; d2[rep[m]] = d[m]
        m = pos == 4; d5[rep[m]] = d[m]
        sl = slice(s, s + len(qi))
        out["art_c100"][sl] = c100 * scale
        out["art_c200"][sl] = n * scale
        out["art_d2"][sl] = np.where(d2 < 999, d2 / scale, 999)
        out["art_d5"][sl] = np.where(d5 < 999, d5 / scale, 999)
        out["art_conc200"][sl] = n / np.maximum(popc[qi], 1)  # visibility-invariant ratio
    for k, v in out.items():
        C[k] = v
    log("  feat artifact extra")


def add_vector_features(C, hist, order, ials_UV, nb=20):
    """iALS item-vector similarity to history items; file-neighbour mean user vector similarity."""
    U, V = ials_UV
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    rank = np.empty(N_USERS, dtype=np.int64); rank[order] = np.arange(N_USERS)
    Uo = U[order].astype(np.float64)
    cs = np.vstack([np.zeros((1, U.shape[1])), np.cumsum(Uo, 0)])
    lo = np.maximum(np.arange(N_USERS) - nb, 0); hi = np.minimum(np.arange(N_USERS) + nb + 1, N_USERS)
    nbU_o = (cs[hi] - cs[lo] - Uo) / (hi - lo - 1)[:, None]
    nbU = np.empty_like(nbU_o); nbU[order] = nbU_o
    nbU = (nbU / (np.linalg.norm(nbU, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
    uu = C.user_id.to_numpy(); ii = C.item_id.to_numpy()
    P = len(uu)
    smax = np.zeros(P, np.float32); smean = np.zeros(P, np.float32)
    ncos = np.zeros(P, np.float32); npct = np.zeros(P, np.float32)
    hist_items = hist.groupby("user_id")["item_id"].apply(np.array)
    bounds = np.searchsorted(uu, np.arange(N_USERS + 1))
    for u in range(N_USERS):
        a, b = bounds[u], bounds[u + 1]
        if a == b:
            continue
        Vc = Vn[ii[a:b]]
        S = Vc @ Vn[hist_items[u]].T
        smax[a:b] = S.max(1); smean[a:b] = S.mean(1)
        c = Vc @ nbU[u]
        ncos[a:b] = c
        npct[a:b] = (np.argsort(np.argsort(-c)) / max(b - a - 1, 1))
    C["ials_isim_max"] = smax; C["ials_isim_mean"] = smean; C["nb_cos"] = ncos; C["nb_pct"] = npct
    log("  feat vectors")


def dup_text_pairs(min_len=60, max_group=10):
    """User pairs whose (normalized) review texts share the first 60 characters (E008 (e))."""
    rv = load_reviews(columns=["user_id", "text"])
    key = rv.text.map(lambda s: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", str(s).lower())).strip()).str[:min_len]
    d = pd.DataFrame({"u": rv.user_id, "k": key})[key.str.len() >= min_len]
    g = d.groupby("k")["u"].unique()
    pairs = set()
    for us in g[g.apply(len).between(2, max_group)]:
        for a in us:
            for b in us:
                if a != b:
                    pairs.add((int(a), int(b)))
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def add_dup_partner(C, hist, pairs):
    hu = hist.user_id.to_numpy(); hi = hist.item_id.to_numpy()
    hist_by_u = pd.Series(hi).groupby(hu).apply(np.array)
    keys = [u * N_ITEMS + hist_by_u[p] for u, p in pairs if p in hist_by_u.index]
    keys = np.unique(np.concatenate(keys)) if keys else np.array([], dtype=np.int64)
    q = C.user_id.to_numpy().astype(np.int64) * N_ITEMS + C.item_id.to_numpy()
    C["dup_partner"] = np.isin(q, keys).astype(np.float32)
    log(f"  feat dup_partner ({len(pairs)} directed pairs, {int(C['dup_partner'].sum())} flagged pairs)")


EXTRA_ART = ["art_c100", "art_c200", "art_d2", "art_d5", "art_conc200"]
EXTRA_VEC = ["ials_isim_max", "ials_isim_mean"]
EXTRA_NB = ["nb_cos", "nb_pct"]
EXTRA_DUP = ["dup_partner"]


def build(path, hist, ials_UV, scale, order=None):
    order = file_user_order() if order is None else order
    T = title_tfidf()
    log("candidates v2")
    C = ColStore(path, build_candidates(hist, ials_UV, order, T))
    log(f"  {len(C):,} pairs, {len(C) / N_USERS:.1f}/user")
    RR.add_cf_features(C, hist, ials_UV)
    RR.add_artifact_features(C, hist, order, scale)
    RR.add_item_content_user_features(C, hist, scale)
    add_artifact_extra(C, hist, order, scale)
    add_vector_features(C, hist, order, ials_UV)
    add_dup_partner(C, hist, dup_text_pairs())
    return C
