"""E023: candidate expansion of an existing E015 merged store without rebuilding it, plus time-window co-purchase
features. rerank_v4..v10 are unchanged.

New candidate sources (E019 section 2/3):
  BIT_MEANC  bge centred-mean cosine top-100 among the user's unseen items (E019 'bge_mean_top100'; the profile is
             the normalised sum of centred bge item embeddings of the history, as rerank_v5.Emb.row_feats)
  BIT_NB10   union of the fit items of the users within +-10 positions in the reviews file order (E019 'file_nb_pm10'),
             minus the user's own fit items. An artifact source: no_artifact masks must drop it (ART_BITS_V11).
extend_store(): writes a NEW merged store directory (the old one is only read):
  rows       = old rows + new (user, item) pairs not in the old store, re-sorted by (user, item)
  src        = old bits, OR-ed with the new source bits where a new source proposes an existing row
  E009 cols  = base / new__ as before; the new pairs' 39 E009 features are computed with the build_scope code path for
               new pairs (rerank_v5.build_scope: CF rank/z incl. the unsmoothed EASE/iALS of file-order scores,
               artifact, content/user, vector, dup_partner) and appended to new__<col>
  merged cols= old values copied; new rows get the same functions build_scope applies to merged rows (time features,
               UserKNN rank/z, smoothed EASE/iALS, review profile, embedding features). All of these are per pair
               (rank among all unseen items etc.), so old rows keep their values.
  nb_pct     = the only feature that depends on the candidate set (within-user percentile of nb_cos): recomputed over
               the extended rows, as build_scope does.
  label      = held-out (val) pairs.
Time-window features (E022, 7-day window, fit only):
  W7[i, j] = #users with both i and j in fit and |t_i - t_j| <= 7 days, / (sqrt(pop_i pop_j) + 100) (ItemKNN cosine
  normalisation; pop = fit item count). For a row (u, j): tw7_sum = sum_{i in fit_u} W7[i, j], tw7_max = max_i W7[i, j].
  Count-like but within-history sums like knn: no visibility scale (E022 defines them on fit only; local OOF only).
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import cf, rerank as RR, rerank_v2 as R2, rerank_v3 as R3, rerank_v4 as R4, rerank_v5 as R5, ranker as RK
from .artifact import file_user_order
from .data import N_USERS, N_ITEMS

log = RR.log
BIT_MEANC = R5.BIT_REVIEW << 3
BIT_NB10 = R5.BIT_REVIEW << 4
ART_BITS_V11 = R5.ART_BITS | BIT_NB10
TIME_FEATS = ["tw7_sum", "tw7_max"]
DAY = 86_400_000
MERGED_COLS = (["t_span_frac", "t_med_diff_d", "t_win_share", "t_dfa_diff_d", "uknn_rank", "uknn_z"]
               + R4.REVIEW_FEATS + R4.SMOOTH_FEATS + R5.EMB_FEATS)


def keys(u, i):
    return np.asarray(u).astype(np.int64) * N_ITEMS + np.asarray(i).astype(np.int64)


# ---------------------------------------------------------------- new candidate lists
def meanc_topk(hist, n=100):
    """(N_USERS, n) bge centred-mean cosine top-n among unseen items (GPU)."""
    import torch
    emb = R5.Emb(hist)
    Ec = emb.centred("bge")
    X = cf.to_csr(hist)
    out = np.zeros((N_USERS, n), np.int32)
    for s in range(0, N_USERS, 2048):
        ub = np.arange(s, min(s + 2048, N_USERS))
        Xb = X[ub].tocoo()
        r = torch.tensor(Xb.row, device="cuda", dtype=torch.int64); c = torch.tensor(Xb.col, device="cuda", dtype=torch.int64)
        P = torch.nn.functional.normalize(torch.zeros(len(ub), Ec.shape[1], device="cuda").index_add_(0, r, Ec[c]), dim=1)
        M = P @ Ec.T
        M[r, c] = -torch.inf
        out[ub] = torch.topk(M, n, dim=1).indices.cpu().numpy()
        del M, P
    emb.free()
    return out


def file_nb_keys(hist, d=10):
    """Sorted unique keys (user, item): fit items of users within +-d in file order, minus the user's own fit items."""
    order = file_user_order()
    X = cf.to_csr(hist)
    Xo = X[order].tocsr()
    A = sp.csr_matrix(Xo.shape, dtype=np.float32)
    for s_ in range(1, d + 1):
        Z = sp.csr_matrix((s_, N_ITEMS), dtype=np.float32)
        A = A + sp.vstack([Z, Xo[:-s_]]).tocsr() + sp.vstack([Xo[s_:], Z]).tocsr()
    A = A.tocoo()
    k = np.unique(keys(order[A.row], A.col))
    return k[~np.isin(k, keys(hist.user_id, hist.item_id))]


def list_keys(users, L):
    return np.unique(np.repeat(users.astype(np.int64), L.shape[1]) * N_ITEMS + L.ravel())


# ---------------------------------------------------------------- features of new pairs
def e009_new(P, hist, ials_UV, scale, order):
    """39 E009 features for new pairs P (sorted by user, item), the build_scope code path for new pairs."""
    X = cf.to_csr(hist)
    rank = np.empty(N_USERS, dtype=np.int64); rank[order] = np.arange(N_USERS)
    pu, pi = P.user_id.to_numpy(), P.item_id.to_numpy(); p_users = np.unique(pu)
    smooth = {}
    for name, mk in RR.cf_models(ials_UV).items():
        t = time.time()
        if name in R4.SMOOTH:
            S_o = R4.file_order_scores(name, X, order, ials_UV)
            P[f"{name}_rank"], P[f"{name}_z"] = R3.score_features(R4.score_gen(S_o, rank, X, p_users), pu, pi, p_users)
            beta, W = R4.SMOOTH[name]
            smooth[f"s{name}_rank"], smooth[f"s{name}_z"] = R3.score_features(
                R4.score_gen(S_o, rank, X, p_users, beta, W), pu, pi, p_users)
            del S_o
        else:
            m = mk(X)
            P[f"{name}_rank"], P[f"{name}_z"] = R3.score_features(R3.cf_model_scores(m, X, p_users), pu, pi, p_users)
            del m
        gc.collect()
        log(f"  new pairs {name} rank/z ({time.time() - t:.0f}s)")
    RR.add_artifact_features(P, hist, order, scale)
    RR.add_item_content_user_features(P, hist, scale)
    R2.add_vector_features(P, hist, order, ials_UV)
    R2.add_dup_partner(P, hist, R2.dup_text_pairs())
    return smooth


def merged_new(P, hist):
    """Merged-row features (build_scope '# ---- merged-row features') for the new pairs, except the smoothed CF."""
    pu, pi = P.user_id.to_numpy(), P.item_id.to_numpy(); p_users = np.unique(pu)
    X = cf.to_csr(hist)
    out = dict(R3.time_features(pu, pi, hist))
    out["uknn_rank"], out["uknn_z"] = R3.score_features(R3.uknn_scores(X, p_users, RK.UKNN_K), pu, pi, p_users)
    Sim = R4.review_sim(hist)
    hist_items = hist.groupby("user_id")["item_id"].apply(np.array)
    for c, v in zip(R4.REVIEW_FEATS, R4.profile_feats(pu, pi, hist_items, Sim, lambda h, c: Sim[np.ix_(h, c)])):
        out[c] = v
    del Sim; gc.collect()
    emb = R5.Emb(hist)
    out.update(emb.row_feats(pu, pi, p_users))
    emb.free()
    return out


# ---------------------------------------------------------------- extension
def extend_store(old_path, base_path, out, hist, ials_UV, scale, val, new_lists):
    """new_lists: {bit: sorted unique keys}. Writes the extended store to `out`; returns a dict of statistics."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    old = R5.MergedStore(old_path, base_path)
    okey = keys(old.user_id, old.item_id)                       # sorted (store rows are sorted by user, item)
    assert (np.diff(okey) > 0).all()
    order = file_user_order()
    stats = dict(old_rows=int(len(okey)))
    # candidates: union of the new lists, bits OR-ed
    allk = np.concatenate(list(new_lists.values()))
    allb = np.concatenate([np.full(len(k), b, np.int32) for b, k in new_lists.items()])
    o = np.argsort(allk, kind="stable"); allk, allb = allk[o], allb[o]
    uk, st = np.unique(allk, return_index=True); ub = np.bitwise_or.reduceat(allb, st)
    in_old = np.isin(uk, okey)
    src = old.src.copy()
    src[np.searchsorted(okey, uk[in_old])] |= ub[in_old]
    qkey, qbits = uk[~in_old], ub[~in_old]
    for b, k in new_lists.items():
        stats[f"bit{b}_pairs"] = int(len(k)); stats[f"bit{b}_new"] = int((~np.isin(k, okey)).sum())
    stats["new_rows"] = int(len(qkey))
    log(f"[{out.name}] old rows {len(okey):,}, new pairs {len(qkey):,} ({len(qkey) / N_USERS:.1f}/user)")

    P = pd.DataFrame({"user_id": (qkey // N_ITEMS).astype(np.int32), "item_id": (qkey % N_ITEMS).astype(np.int32)})
    smooth = e009_new(P, hist, ials_UV, scale, order)
    mnew = merged_new(P, hist)
    mnew.update(smooth)
    log(f"  new-pair features ({(time.time() - t0) / 60:.1f} min)")

    # merged layout: old rows then new rows, re-sorted by key
    mkey = np.concatenate([okey, qkey])
    o = np.argsort(mkey, kind="stable")
    n_old_new = int(np.asarray(old.new_idx).max()) + 1
    M = {"user_id": (mkey[o] // N_ITEMS).astype(np.int32), "item_id": (mkey[o] % N_ITEMS).astype(np.int32),
         "src": np.concatenate([src, qbits])[o],
         "base_idx": np.concatenate([np.asarray(old.base_idx), np.full(len(qkey), -1)])[o].astype(np.int64),
         "new_idx": np.concatenate([np.asarray(old.new_idx), n_old_new + np.arange(len(qkey))])[o].astype(np.int64)}
    for k, v in M.items():
        np.save(out / f"{k}.npy", v)
    vk = np.unique(keys(val.user_id, val.item_id))
    np.save(out / "label.npy", np.isin(mkey[o], vk).astype(np.int8))
    for c in R4.E009_COLS:                                      # new__ = old new__ + the new pairs
        oldv = np.load(old.path / f"new__{c}.npy")
        assert len(oldv) == n_old_new, (c, len(oldv), n_old_new)
        np.save(out / f"new__{c}.npy", np.concatenate([oldv, P[c].to_numpy().astype(np.float32)]))
    for c in MERGED_COLS:
        oldv = np.load(old.path / f"{c}.npy")
        np.save(out / f"{c}.npy", np.concatenate([oldv, np.asarray(mnew[c], dtype=oldv.dtype)])[o])
    ms = R5.MergedStore(out, base_path)
    nbc = ms.frame(["nb_cos"]).nb_cos.to_numpy()
    np.save(out / "nb_pct.npy", R3.within_user_pct(M["user_id"], nbc))
    (out / "COMPLETE").write_text(f"{len(mkey)} rows (old {len(okey)} + new {len(qkey)})\n")
    stats.update(rows=int(len(mkey)), minutes=round((time.time() - t0) / 60, 1))
    (out / "extend_stats.json").write_text(json.dumps(stats, indent=1))
    log(f"[{out.name}] done: {len(mkey):,} rows ({stats['minutes']} min)")
    return stats


# ---------------------------------------------------------------- time-window features
def tw_matrix(hist, window_days=7, shrink=100.0):
    """E022 W_w (symmetric, cosine-normalised) from within-user pairs of hist with |dt| <= window."""
    f = hist.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    uid, it, ts = f.user_id.to_numpy(), f.item_id.to_numpy(), f.timestamp.to_numpy().astype(np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(uid)) + 1, len(uid)]
    PI, PJ = [], []
    for s, e in zip(starts[:-1], starts[1:]):
        a, b = np.triu_indices(e - s, 1)
        m = np.abs(ts[s:e][b] - ts[s:e][a]) <= window_days * DAY
        PI.append(it[s:e][a[m]]); PJ.append(it[s:e][b[m]])
    PI, PJ = np.concatenate(PI), np.concatenate(PJ)
    C = sp.csr_matrix((np.ones(2 * len(PI), np.float32), (np.r_[PI, PJ], np.r_[PJ, PI])), shape=(N_ITEMS, N_ITEMS))
    C.sum_duplicates()
    pop = np.bincount(hist.item_id.to_numpy(), minlength=N_ITEMS).astype(np.float64)
    norm = np.sqrt(pop)
    C = C.tocoo()
    C.data = (C.data / (norm[C.row] * norm[C.col] + shrink + 1e-8)).astype(np.float32)
    return C.tocsr(), len(PI)


def tw_features(uu, ii, hist, W):
    """tw7_sum / tw7_max for rows (uu sorted). GPU dense W (19.5k^2 float32 = 1.5 GB)."""
    import torch
    Wd = torch.tensor(W.toarray(), device="cuda")
    X = cf.to_csr(hist)
    s_out = np.zeros(len(uu), np.float32); m_out = np.zeros(len(uu), np.float32)
    bounds = np.searchsorted(uu, np.arange(N_USERS + 1))
    for u in range(N_USERS):
        a, b = bounds[u], bounds[u + 1]
        if a == b:
            continue
        h = torch.tensor(X.indices[X.indptr[u]:X.indptr[u + 1]].astype(np.int64), device="cuda")
        c = torch.tensor(ii[a:b].astype(np.int64), device="cuda")
        sub = Wd[h][:, c]
        s_out[a:b] = sub.sum(0).cpu().numpy(); m_out[a:b] = sub.max(0).values.cpu().numpy()
    del Wd; torch.cuda.empty_cache()
    return {"tw7_sum": s_out, "tw7_max": m_out}


def row_mask(src, no_artifact=False):
    """E015 rows of the extended store (= every row; new rows carry a new bit). no_artifact also drops BIT_NB10-only."""
    m = src != 0
    if no_artifact:
        m &= (src & ~ART_BITS_V11) != 0
    return m
