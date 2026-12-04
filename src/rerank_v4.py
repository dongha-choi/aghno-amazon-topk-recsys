"""E014 integrated pipeline: every signal that helped so far, on top of E011 config (b) (src/ranker.py defaults).

Store layout (disk-light: E009 features are NOT copied):
  data/processed/cache/e014_<scope>/   scope = local_<tag> (seed-42 fit, sampled users) or full (whole train, all users)
    user_id, item_id, src, base_idx (row in the E009 store or -1), new_idx (row in new-pair arrays or -1)
    [local] label
    new__<E009 feature>.npy  E009 features for NEW candidate pairs only (UserKNN / review candidates)
    <E014 feature>.npy       new features for every merged row (time, uknn, review, smoothed CF, embeddings, nb_pct)
  MergedStore.frame(cols, rows) reads E009 columns from the E009 store (mmap) and everything else from the E014 dir.

New candidates : UserKNN (k=200) top-100 (E010/E011) + review TF-IDF top-50 (E012)
New features   : time 4, uknn_rank/z            (= E011 (b))
                 rv_cos / rv_max / rv_mean      review TF-IDF (uni+bigram, E012 settings): cosine of the user profile
                                                (mean of history item vectors) and max / mean over history items
                 sease_rank/z, sials_rank/z     artifact-smoothed EASE (beta 0.1, W 20) and iALS (beta 0.05, W 20)
                 emb_<name>_cos/max/mean        item embeddings in data/processed/emb (E013, desktop); skipped if absent
Leakage        : local scope uses fit pairs only (reviews of held-out pairs never enter item documents)
Artifact-free  : artifact_free_feats() / art-only candidate rows (for the report's no-artifact ablation)
"""
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import cf, rerank as RR, rerank_v2 as R2, rerank_v3 as R3, ranker as RK
from .artifact import file_user_order
from .data import N_USERS, N_ITEMS, PROC, load_reviews

log = RR.log
BIT_UKNN = 1 << len(R2.SOURCES)
BIT_REVIEW = BIT_UKNN << 1
ART_BITS = R2.BIT["art"] | R2.BIT["art100"] | R2.BIT["art200"]
E009_COLS = RK.E009_FEATS
REVIEW_FEATS = ["rv_cos", "rv_max", "rv_mean"]
SMOOTH_FEATS = ["sease_rank", "sease_z", "sials_rank", "sials_z"]
SMOOTH = {"ease": (0.1, 20), "ials": (0.05, 20)}
ARTIFACT_FEATS = RR.ART_FEATS + R2.EXTRA_ART + R2.EXTRA_NB + SMOOTH_FEATS
EMB_DIR = PROC / "emb"
REVIEW_K = 50


# ---------------------------------------------------------------- embeddings (optional, E013)
def emb_sources(scope):
    """{name: L2-normalised item matrix}. Scope-specific files (emb/local, emb/full) win over emb/*.npy.
    Files whose first dimension is not N_ITEMS are skipped."""
    sub = EMB_DIR / ("local" if "local" in scope else "full")
    files = sorted(sub.glob("*.npy")) if sub.exists() and any(sub.glob("*.npy")) else sorted(EMB_DIR.glob("*.npy"))
    out = {}
    for f in files:
        E = np.load(f).astype(np.float32)
        if E.ndim != 2 or E.shape[0] != N_ITEMS:
            log(f"  emb {f.name}: shape {E.shape} != ({N_ITEMS}, d) -> skipped")
            continue
        out[f.stem] = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    return out


def emb_feats_names(scope):
    return [f"emb_{n}_{k}" for n in emb_sources(scope) for k in ("cos", "max", "mean")]


# ---------------------------------------------------------------- review TF-IDF (E012)
def review_sim(hist):
    """Dense item-item cosine of review documents built from the reviews of `hist` pairs only."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    t = time.time()
    rv = load_reviews(columns=["user_id", "item_id", "title", "text"])
    hk = np.unique(hist.user_id.to_numpy().astype(np.int64) * N_ITEMS + hist.item_id.to_numpy())
    keep = np.isin(rv.user_id.to_numpy().astype(np.int64) * N_ITEMS + rv.item_id.to_numpy(), hk)
    rv = rv[keep]
    doc = (rv.title.fillna("") + " . " + rv.text.fillna("")).groupby(rv.item_id).agg(" ".join)
    docs = doc.reindex(np.arange(N_ITEMS)).fillna("").to_numpy()
    T = TfidfVectorizer(sublinear_tf=True, min_df=3, max_df=0.5, stop_words="english", max_features=200_000,
                        ngram_range=(1, 2), dtype=np.float32).fit_transform(docs).tocsr()
    Sim = np.empty((N_ITEMS, N_ITEMS), dtype=np.float32)
    TT = T.T.tocsc()
    for s in range(0, N_ITEMS, 1000):
        Sim[s:s + 1000] = (T[s:s + 1000] @ TT).toarray()
    log(f"  review TF-IDF {T.shape} from {keep.sum():,} reviews ({time.time() - t:.0f}s)")
    return Sim


def review_topk(X, Sim, users, k=REVIEW_K, batch=2048):
    out = np.empty((len(users), k), dtype=np.int32)
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        S = np.asarray(X[ub] @ Sim, dtype=np.float32)
        r, c = X[ub].nonzero(); S[r, c] = -np.inf
        out[s:s + len(ub)] = R3_topk(S, k)
    return out


def R3_topk(S, k):
    part = np.argpartition(-S, k, axis=1)[:, :k]
    o = np.argsort(-np.take_along_axis(S, part, 1), axis=1, kind="stable")
    return np.take_along_axis(part, o, 1)


def profile_feats(uu, ii, hist_items, M, gram):
    """cos(profile, item), max and mean over history items. gram(h, c) -> similarity matrix (len h x len c);
    profile = mean of history item vectors -> cos = sum_h sim(h,i) / sqrt(sum_hh' sim(h,h'))."""
    n = len(uu)
    cos = np.zeros(n, np.float32); mx = np.zeros(n, np.float32); mn = np.zeros(n, np.float32)
    bounds = np.searchsorted(uu, np.arange(N_USERS + 1))
    for u in np.unique(uu):
        a, b = bounds[u], bounds[u + 1]
        h = hist_items[u]
        S = gram(h, ii[a:b])
        hh = gram(h, h).sum()
        cos[a:b] = S.sum(0) / np.sqrt(max(hh, 1e-12)); mx[a:b] = S.max(0); mn[a:b] = S.mean(0)
    return cos, mx, mn


# ---------------------------------------------------------------- CF score matrices / smoothing
def file_order_scores(model, X, order, ials_UV):
    S = np.empty((N_USERS, N_ITEMS), dtype=np.float32)
    if model == "ials":
        U, V = ials_UV
        for s in range(0, N_USERS, 2048):
            S[s:s + 2048] = U[order[s:s + 2048]] @ V.T
    else:
        m = cf.EASE(500).fit(X)
        Xo = X[order]
        for s in range(0, N_USERS, 2048):
            S[s:s + 2048] = m.score(Xo[s:s + 2048], order[s:s + 2048])
        del m; gc.collect()
    return S


def score_gen(S_o, rank, X, users, beta=0.0, W=0, batch=1024):
    """Yields (users batch, scores with seen=-inf); beta>0: + beta * sum_{1<=|d|<=W} S[rank +- d] / d."""
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        rb = rank[ub]
        S = S_o[rb].copy()
        for d in range(1, W + 1):
            for nb in (rb - d, rb + d):
                ok = (nb >= 0) & (nb < N_USERS)
                S[ok] += (beta / d) * S_o[nb[ok]]
        r, c = X[ub].nonzero(); S[r, c] = -np.inf
        yield ub, S


# ---------------------------------------------------------------- build
def build_scope(out, hist, users, base_path, ials_UV, scale, val=None):
    """Merged candidates + features for `users` (sorted). val: held-out pairs (local scope) for labels."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X = cf.to_csr(hist)
    order = file_user_order()
    rank = np.empty(N_USERS, dtype=np.int64); rank[order] = np.arange(N_USERS)
    B = R2.ColStore(base_path)
    bu = B.user_id.to_numpy(); b = np.searchsorted(bu, np.arange(N_USERS + 1))
    bidx = np.concatenate([np.arange(b[u], b[u + 1]) for u in users])
    bkey = bu[bidx].astype(np.int64) * N_ITEMS + B.item_id.to_numpy()[bidx]
    log(f"[{out.name}] base rows {len(bidx):,} ({len(bidx) / len(users):.0f}/user)")

    # ---- new candidates
    Sim = review_sim(hist)
    cand = {}
    t = time.time()
    cand[BIT_UKNN] = R3.uknn_topk(X, users, RK.UKNN_K, RK.UKNN_N)
    cand[BIT_REVIEW] = review_topk(X, Sim, users)
    keys, bits = [], []
    for bit, arr in cand.items():
        keys.append(np.repeat(users.astype(np.int64), arr.shape[1]) * N_ITEMS + arr.ravel())
        bits.append(np.full(arr.size, bit, np.int32))
    keys = np.concatenate(keys); bits = np.concatenate(bits)
    o = np.argsort(keys, kind="stable"); keys, bits = keys[o], bits[o]
    uk, st = np.unique(keys, return_index=True); ubits = np.bitwise_or.reduceat(bits, st)
    in_base = np.isin(uk, bkey)
    log(f"  new candidates: uknn+review {len(uk):,}, not in base {(~in_base).sum():,} "
        f"({(~in_base).sum() / len(users):.1f}/user) ({time.time() - t:.0f}s)")
    # merged index
    src_b = B.src.to_numpy()[bidx].astype(np.int32)
    pos = np.searchsorted(bkey, uk[in_base]); src_b[pos] |= ubits[in_base]
    nkey = uk[~in_base]; nsrc = ubits[~in_base]
    mkey = np.concatenate([bkey, nkey])
    o = np.argsort(mkey, kind="stable")
    M = {"user_id": (mkey[o] // N_ITEMS).astype(np.int32), "item_id": (mkey[o] % N_ITEMS).astype(np.int32),
         "src": np.concatenate([src_b, nsrc])[o],
         "base_idx": np.concatenate([bidx, np.full(len(nkey), -1)])[o].astype(np.int64),
         "new_idx": np.concatenate([np.full(len(bidx), -1), np.arange(len(nkey))])[o].astype(np.int64)}
    for k, v in M.items():
        np.save(out / f"{k}.npy", v)
    uu, ii = M["user_id"], M["item_id"]
    P = pd.DataFrame({"user_id": (nkey // N_ITEMS).astype(np.int32), "item_id": (nkey % N_ITEMS).astype(np.int32)})
    pu, pi = P.user_id.to_numpy(), P.item_id.to_numpy(); p_users = np.unique(pu)
    if val is not None:
        vk = np.unique(val.user_id.to_numpy().astype(np.int64) * N_ITEMS + val.item_id.to_numpy())
        lab = np.isin(mkey[o], vk).astype(np.int8)
        np.save(out / "label.npy", lab)
        log(f"  labels: {lab.sum():,} positives in merged rows")

    # ---- CF features: E009 rank/z for new pairs; smoothed EASE / iALS rank/z for all merged rows
    for name, mk in RR.cf_models(ials_UV).items():
        t = time.time()
        if name in SMOOTH:
            S_o = file_order_scores(name, X, order, ials_UV)
            P[f"{name}_rank"], P[f"{name}_z"] = R3.score_features(score_gen(S_o, rank, X, p_users), pu, pi, p_users)
            beta, W = SMOOTH[name]
            r_, z_ = R3.score_features(score_gen(S_o, rank, X, users, beta, W), uu, ii, users)
            np.save(out / f"s{name}_rank.npy", r_); np.save(out / f"s{name}_z.npy", z_)
            del S_o, r_, z_
        else:
            m = mk(X)
            P[f"{name}_rank"], P[f"{name}_z"] = R3.score_features(R3.cf_model_scores(m, X, p_users), pu, pi, p_users)
            del m
        gc.collect()
        log(f"  {name}: rank/z (new pairs){' + smoothed (all rows)' if name in SMOOTH else ''} ({time.time() - t:.0f}s)")
    # ---- other E009 features for new pairs
    RR.add_artifact_features(P, hist, order, scale)
    RR.add_item_content_user_features(P, hist, scale)
    R2.add_vector_features(P, hist, order, ials_UV)
    R2.add_dup_partner(P, hist, R2.dup_text_pairs())
    for c in E009_COLS:
        np.save(out / f"new__{c}.npy", P[c].to_numpy().astype(np.float32))
    del P; gc.collect()

    # ---- merged-row features
    t = time.time()
    for c, v in R3.time_features(uu, ii, hist).items():
        np.save(out / f"{c}.npy", v)
    r_, z_ = R3.score_features(R3.uknn_scores(X, users, RK.UKNN_K), uu, ii, users)
    np.save(out / "uknn_rank.npy", r_); np.save(out / "uknn_z.npy", z_)
    hist_items = hist.groupby("user_id")["item_id"].apply(np.array)
    for c, v in zip(REVIEW_FEATS, profile_feats(uu, ii, hist_items, Sim, lambda h, c: Sim[np.ix_(h, c)])):
        np.save(out / f"{c}.npy", v)
    del Sim; gc.collect()
    add_missing_emb(out, hist, uu, ii, hist_items)
    ms = MergedStore(out, base_path)
    nbc = ms.frame(["nb_cos"]).nb_cos.to_numpy()
    np.save(out / "nb_pct.npy", R3.within_user_pct(uu, nbc))  # within-user percentile on the merged set
    (out / "COMPLETE").write_text(f"{len(uu)} rows, {len(users)} users\n")
    log(f"  merged-row features ({time.time() - t:.0f}s); [{out.name}] done: {len(uu):,} rows ({time.time() - t0:.0f}s)")
    return MergedStore(out, base_path)


def add_missing_emb(out, hist, uu=None, ii=None, hist_items=None):
    """Embedding features for every emb source not yet in the store (E013 files may arrive after a cached build)."""
    out = Path(out)
    todo = {n: E for n, E in emb_sources(out.name).items() if not (out / f"emb_{n}_mean.npy").exists()}
    if not todo:
        return
    uu = np.load(out / "user_id.npy") if uu is None else uu
    ii = np.load(out / "item_id.npy") if ii is None else ii
    hist_items = hist.groupby("user_id")["item_id"].apply(np.array) if hist_items is None else hist_items
    for name, E in todo.items():
        t = time.time()
        vals = profile_feats(uu, ii, hist_items, E, lambda h, c, E=E: E[h] @ E[c].T)
        for k, v in zip(("cos", "max", "mean"), vals):
            np.save(out / f"emb_{name}_{k}.npy", v)
        log(f"  emb {name} {E.shape}: cos/max/mean for {len(uu):,} rows ({time.time() - t:.0f}s)")


class MergedStore:
    def __init__(self, path, base_path):
        self.path = Path(path); self.base = R2.ColStore(base_path)
        self.user_id = np.load(self.path / "user_id.npy"); self.item_id = np.load(self.path / "item_id.npy")
        self.src = np.load(self.path / "src.npy")
        self.base_idx = np.load(self.path / "base_idx.npy", mmap_mode="r")
        self.new_idx = np.load(self.path / "new_idx.npy", mmap_mode="r")
        self.label = np.load(self.path / "label.npy") if (self.path / "label.npy").exists() else None
        self.bounds = np.searchsorted(self.user_id, np.arange(N_USERS + 1))

    def rows_of(self, users):
        return np.concatenate([np.arange(self.bounds[u], self.bounds[u + 1]) for u in users])

    def frame(self, cols, rows=None):
        rows = np.arange(len(self.user_id)) if rows is None else rows
        bi = np.asarray(self.base_idx[rows]); ni = np.asarray(self.new_idx[rows]); mb = bi >= 0
        out = {}
        for c in cols:
            f = self.path / f"{c}.npy"
            if f.exists():
                out[c] = np.asarray(np.load(f, mmap_mode="r")[rows])
            else:
                v = np.empty(len(rows), np.float32)
                v[mb] = np.load(self.base.path / f"{c}.npy", mmap_mode="r")[bi[mb]]
                if (~mb).any():
                    v[~mb] = np.load(self.path / f"new__{c}.npy", mmap_mode="r")[ni[~mb]]
                out[c] = v
        return pd.DataFrame(out)


def feature_sets(scope, no_artifact=False):
    base = list(RK.DEFAULT_FEATS)
    full = base + REVIEW_FEATS + SMOOTH_FEATS + emb_feats_names(scope)
    if no_artifact:
        base = [f for f in base if f not in ARTIFACT_FEATS]
        full = [f for f in full if f not in ARTIFACT_FEATS]
    return base, full


def row_mask(src, config, no_artifact=False):
    """config 'baseline' = E011 (b): E009 candidates + UserKNN; 'e014' = + review candidates."""
    m = np.ones(len(src), bool)
    if config == "baseline":
        m &= (src & ~BIT_REVIEW) != 0          # drop review-only new rows
    if no_artifact:
        m &= (src & ~ART_BITS) != 0             # drop rows proposed only by artifact sources
    return m
