"""E010 feature groups on top of E009 (src/rerank_v2.py, unchanged). All functions work on any subset of pairs
(rows sorted by user_id), so the same code runs on a user sample (MacBook) or on all users (desktop).

time   : t_span_frac   share of the item's interactions whose timestamp lies in the user's [min, max] activity span
         t_med_diff_d  user median timestamp - item median timestamp (days, signed)
         t_win_share   item's share of all interactions inside the user's span +-6 months
         t_dfa_diff_d  user's last timestamp - item "Date First Available" (days; NaN if missing)
nbsim  : over file-order neighbours (+-50) holding the item: nbsim_inv = sum cos(u,v)/d (x scale),
         nbsim_max = max cos(u,v); cos = cosine of iALS user vectors
uknn   : UserKNN (binary history cosine, top-k neighbours): score(u,i) = sum_v cos(u,v) x[v,i];
         features uknn_rank (rank among all unseen items, 0 = best) and uknn_z (within-user z-score), plus top-100
         candidates
"""
import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import cf, rerank as RR
from .data import N_USERS, N_ITEMS, load_item_meta

DAY = 86_400_000
HALF_YEAR = 182.5 * DAY
TIME_FEATS = ["t_span_frac", "t_med_diff_d", "t_win_share", "t_dfa_diff_d"]
NBSIM_FEATS = ["nbsim_inv", "nbsim_max"]
UKNN_FEATS = ["uknn_rank", "uknn_z"]
log = RR.log


def _count_in(sorted_keys, lo, hi):
    return np.searchsorted(sorted_keys, hi, "right") - np.searchsorted(sorted_keys, lo, "left")


def item_dfa():
    det = load_item_meta(columns=["item_id", "details"]).set_index("item_id").reindex(np.arange(N_ITEMS)).details
    s = det.map(lambda x: json.loads(x).get("Date First Available") if isinstance(x, str) and x else None)
    t = pd.to_datetime(s, format="%B %d, %Y", errors="coerce")
    ms = (t - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    return ms.to_numpy(dtype=float)  # NaN where missing


def time_features(uu, ii, hist):
    ts = hist.timestamp.to_numpy().astype(np.int64)
    hu = hist.user_id.to_numpy(); hi = hist.item_id.to_numpy()
    g = pd.DataFrame({"u": hu, "t": ts}).groupby("u").t
    umin = g.min().reindex(np.arange(N_USERS)).to_numpy(); umax = g.max().reindex(np.arange(N_USERS)).to_numpy()
    umed = g.median().reindex(np.arange(N_USERS)).to_numpy()
    imed = pd.Series(ts).groupby(hi).median().reindex(np.arange(N_ITEMS)).to_numpy()
    icnt = np.bincount(hi, minlength=N_ITEMS)
    BIG = np.int64(1) << 42  # > max timestamp in ms
    ik = np.sort(hi.astype(np.int64) * BIG + ts)
    all_t = np.sort(ts)
    lo, hi_ = umin[uu].astype(np.int64), umax[uu].astype(np.int64)
    base = ii.astype(np.int64) * BIG
    in_span = _count_in(ik, base + lo, base + hi_)
    wlo, whi = (lo - HALF_YEAR).astype(np.int64), (hi_ + HALF_YEAR).astype(np.int64)
    in_win = _count_in(ik, base + wlo, base + whi)
    tot_win = _count_in(all_t, wlo, whi)
    dfa = item_dfa()
    return {
        "t_span_frac": (in_span / np.maximum(icnt[ii], 1)).astype(np.float32),
        "t_med_diff_d": ((umed[uu] - imed[ii]) / DAY).astype(np.float32),
        "t_win_share": (in_win / np.maximum(tot_win, 1)).astype(np.float32),
        "t_dfa_diff_d": ((umax[uu] - dfa[ii]) / DAY).astype(np.float32),
    }


def nbsim_features(uu, ii, hist, order, U, scale, W=50, chunk=1_000_000):
    rank = np.empty(N_USERS, dtype=np.int64); rank[order] = np.arange(N_USERS)
    Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
    Uo = Un[order]
    tab = np.zeros((N_USERS, 2 * W + 1), dtype=np.float32)  # tab[r, off+W] = cos(user at rank r, rank r+off)
    for off in range(-W, W + 1):
        if off == 0:
            continue
        a, b = max(0, -off), min(N_USERS, N_USERS - off)
        tab[a:b, off + W] = np.einsum("ij,ij->i", Uo[a:b], Uo[a + off:b + off])
    hk = np.sort(hist.item_id.to_numpy().astype(np.int64) * RR.BIG + rank[hist.user_id.to_numpy()])
    h_rank = hk % RR.BIG
    qi_all = ii.astype(np.int64); qr_all = rank[uu]
    inv = np.zeros(len(uu), np.float32); mx = np.full(len(uu), -1.0, np.float32)
    for s in range(0, len(uu), chunk):
        qi, qr = qi_all[s:s + chunk], qr_all[s:s + chunk]
        base = qi * RR.BIG
        lo = np.searchsorted(hk, base + qr - W, "left")
        n = np.searchsorted(hk, base + qr + W, "right") - lo
        rep = np.repeat(np.arange(len(qi)), n)
        off = h_rank[lo[rep] + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))] - qr[rep]
        ok = off != 0
        rep, off = rep[ok], off[ok]
        c = tab[qr[rep], off + W]
        inv[s:s + len(qi)] = np.bincount(rep, weights=c / np.abs(off), minlength=len(qi)) * scale
        m = np.full(len(qi), -1.0, np.float32)
        np.maximum.at(m, rep, c)
        mx[s:s + len(qi)] = m
    return {"nbsim_inv": inv, "nbsim_max": mx}  # nbsim_max = -1 when no holder within +-W


def uknn_scores(X, users, k, batch=1024):
    """Yields (user batch, dense score matrix with seen items = -inf)."""
    Xb_all = X.astype(np.float32)
    nrm = np.sqrt(np.asarray(Xb_all.multiply(Xb_all).sum(1)).ravel()) + 1e-9
    XT = Xb_all.T.tocsr()
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        S = (Xb_all[ub] @ XT).toarray() / nrm[ub][:, None] / nrm[None, :]
        S[np.arange(len(ub)), ub] = 0
        nb = np.argpartition(-S, k, axis=1)[:, :k]
        w = np.take_along_axis(S, nb, 1)
        Wm = sp.csr_matrix((w.ravel(), nb.ravel(), np.arange(0, len(ub) * k + 1, k)), shape=(len(ub), X.shape[0]))
        sc = (Wm @ Xb_all).toarray()
        r, c = X[ub].nonzero()
        sc[r, c] = -np.inf
        yield ub, sc


def uknn_topk(X, users, k, n=100):
    out = np.empty((len(users), n), dtype=np.int32)
    pos = 0
    for ub, sc in uknn_scores(X, users, k):
        part = np.argpartition(-sc, n, axis=1)[:, :n]
        o = np.argsort(-np.take_along_axis(sc, part, 1), axis=1, kind="stable")
        out[pos:pos + len(ub)] = np.take_along_axis(part, o, 1); pos += len(ub)
    return out


def score_features(model_scores, uu, ii, users):
    """rank among unseen items + within-user z for pairs (uu, ii); model_scores yields (ub, S with seen=-inf)."""
    rank = np.full(len(uu), np.nan, np.float32); z = np.full(len(uu), np.nan, np.float32)
    bounds = np.searchsorted(uu, np.arange(N_USERS + 1))
    for ub, S in model_scores:
        Sn = np.where(np.isinf(S), np.nan, S)
        mu = np.nanmean(Sn, 1); sd = np.nanstd(Sn, 1) + 1e-9
        ordr = np.argsort(-S, axis=1, kind="stable")
        R = np.empty_like(ordr); np.put_along_axis(R, ordr, np.arange(N_ITEMS)[None, :], axis=1)
        for j, u in enumerate(ub):
            a, b = bounds[u], bounds[u + 1]
            if a == b:
                continue
            rank[a:b] = R[j, ii[a:b]]
            z[a:b] = (S[j, ii[a:b]] - mu[j]) / sd[j]
    return rank, z


def cf_model_scores(model, X, users, batch=2048):
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        Xb = X[ub]
        S = model.score(Xb, ub).astype(np.float32, copy=True)
        r, c = Xb.nonzero()
        S[r, c] = -np.inf
        yield ub, S


def e009_features_for_new_pairs(P, hist, ials_UV, order, scale):
    """Same 39 E009 features for pairs not in the E009 store (P: DataFrame user_id, item_id sorted by user).
    Semantics follow rerank.py / rerank_v2.py; nb_pct is recomputed later on the merged candidate set."""
    from . import rerank_v2 as R2
    X = cf.to_csr(hist)
    uu = P.user_id.to_numpy(); ii = P.item_id.to_numpy()
    users = np.unique(uu)
    for name, mk in RR.cf_models(ials_UV).items():
        t = time.time()
        m = mk(X)
        P[f"{name}_rank"], P[f"{name}_z"] = score_features(cf_model_scores(m, X, users), uu, ii, users)
        del m
        log(f"  new pairs: {name} rank/z ({time.time() - t:.0f}s)")
    RR.add_artifact_features(P, hist, order, scale)
    RR.add_item_content_user_features(P, hist, scale)
    R2.add_vector_features(P, hist, order, ials_UV)
    R2.add_dup_partner(P, hist, R2.dup_text_pairs())
    return P


def within_user_pct(uu, c):
    """Percentile of c among the user's rows (0 = highest), as nb_pct in rerank_v2."""
    r = pd.Series(-c).groupby(uu).rank(method="first").to_numpy() - 1
    n = np.bincount(uu, minlength=N_USERS)[uu]
    return (r / np.maximum(n - 1, 1)).astype(np.float32)
