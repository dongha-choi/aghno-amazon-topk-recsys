"""E016: E015 (src/rerank_v5.py) + local/full distribution-shift correction, a second split as extra ranker data,
and ranker hyperparameters. rerank_v5.py / ranker.py are unchanged.

1. Within-user transforms (derived on the fly from stored columns; nothing new is written to the stores)
   <col>__uz   (x - mean_u) / std_u   over the user's candidate rows of the active config (row mask)
   <col>__up   within-user percentile (0 = highest, ties -> average rank)
   for NORM_COLS = kNN-sum features (emb_*_knn20, rv_*) and artifact counts (art_c5/c20/c50, art_inv).
   Stats are taken over the rows the model actually sees (the masked candidate set), so the no-artifact ablation
   never sees artifact-only rows through the normalisation either.
   Shift diagnostics (E016 report): rv_* is the most shifted group (local review documents come from fit-pair reviews
   only, full from every review; SMD +0.2..+0.4), artifact counts are over-corrected by scale=1.25 (x0.8 of full),
   emb_*_knn20 move little (+0.04 SMD).
2. Extra training split: rows from a second random split (seed 7) are appended with query id = user + N_USERS
   (Data.q), so the same user in two splits forms two LambdaRank groups.
3. fit / curve accept LightGBM parameter overrides (num_leaves, min_data_in_leaf).
Shift simulation: quantile_maps() learns per-feature monotone maps local -> full (mid-rank CDF matching on the
candidate rows of a user sample); applying them to evaluation rows estimates how much R@20 a model loses when its
inputs take the full-scope marginals (it ignores joint/label effects, so it is a diagnostic, not an LB estimate).
"""
import gc

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import rerank_v5 as R5, ranker as RK
from .data import N_USERS

log = R5.log
MergedStore = R5.MergedStore
NORM_COLS = ["emb_bge_knn20", "emb_clip_knn20", "rv_cos", "rv_max", "rv_mean", "art_c5", "art_c20", "art_c50", "art_inv"]
NORM_ART = ["art_c5", "art_c20", "art_c50", "art_inv"]
UZ, UP = "__uz", "__up"


def derived(cols):
    return [c + s for c in cols for s in (UZ, UP)]


def feature_sets(variant="e015", no_artifact=False):
    """e015 = E015 55 features; z_add = + within-user z/pct of NORM_COLS; z_rep = NORM_COLS replaced by them."""
    _, full = R5.feature_sets(no_artifact)
    cols = [c for c in NORM_COLS if c in full]
    if variant == "e015":
        return full
    if variant == "z_add":
        return full + derived(cols)
    if variant == "z_rep":
        return [f for f in full if f not in cols] + derived(cols)
    raise ValueError(variant)


def within_user(uu, x):
    """z and percentile of x within each user's rows; uu sorted (rows of a user contiguous)."""
    x = np.asarray(x, np.float64)
    st = np.flatnonzero(np.r_[True, uu[1:] != uu[:-1]])
    n = np.diff(np.r_[st, len(uu)])
    g = np.repeat(np.arange(len(st)), n)
    xv = np.where(np.isfinite(x), x, 0.0)
    mu = np.bincount(g, xv) / n
    sd = np.sqrt(np.maximum(np.bincount(g, xv * xv) / n - mu * mu, 0))
    z = ((xv - mu[g]) / (sd[g] + 1e-6)).astype(np.float32)
    r = pd.Series(-xv).groupby(g).rank(method="average").to_numpy()
    p = ((r - 1) / np.maximum(n[g] - 1, 1)).astype(np.float32)
    return z, p


def frame(ms, feats, rows):
    """ms.frame + derived within-user columns. `rows` must hold ALL active rows of each user it touches."""
    base = [f for f in feats if UZ not in f and UP not in f]
    need = sorted({f[:-len(UZ)] for f in feats if f.endswith(UZ) or f.endswith(UP)} - set(base))
    F = ms.frame(base + need, rows)
    uu = ms.user_id[rows]
    for c in {f[:-len(UZ)] for f in feats if f.endswith(UZ) or f.endswith(UP)}:
        z, p = within_user(uu, F[c].to_numpy())
        if c + UZ in feats: F[c + UZ] = z
        if c + UP in feats: F[c + UP] = p
    return F[feats]


class Data:
    """Training/eval rows of one or more stores, concatenated. q = query id (user + k * N_USERS for store k)."""

    def __init__(self, parts, feats, presample_neg=300, seed=7, chunk=4000, presample_from=1):
        """parts: list of (store, mask, users). Stores before `presample_from` (store 0 = evaluation split) keep every row (inner-val needs full
        candidate lists). Extra stores are training-only: users without a positive are dropped and each user keeps all
        positives + `presample_neg` uniformly drawn negatives (train_rows later draws NEG=100 of them uniformly, so
        the negative distribution is unchanged). Within-user features are computed on the user's full masked rows
        BEFORE subsampling. Columns are filled in place to bound peak memory."""
        rng = np.random.default_rng(seed)
        rows = []
        for k, (ms, mask, users) in enumerate(parts):
            r = ms.rows_of(users); r = r[mask[r]]
            if k >= presample_from:
                r = r[RK.train_rows(ms.user_id[r], ms.label[r], users, rng, neg=presample_neg)]
            rows.append(r)
        n = sum(len(r) for r in rows)
        cols = {f: np.empty(n, np.float32) for f in feats}
        y, u, q, it = [], [], [], []
        s = 0
        for k, ((ms, mask, users), r) in enumerate(zip(parts, rows)):
            for c in range(0, len(users), chunk):
                ub = users[c:c + chunk]
                full = ms.rows_of(ub); full = full[mask[full]]
                F = frame(ms, feats, full)
                keep = np.isin(full, r[(ms.user_id[r] >= ub[0]) & (ms.user_id[r] <= ub[-1])])
                m = int(keep.sum())
                for f in feats:
                    cols[f][s:s + m] = F[f].to_numpy(np.float32)[keep]
                rr = full[keep]
                y.append(ms.label[rr]); u.append(ms.user_id[rr]); it.append(ms.item_id[rr])
                q.append(ms.user_id[rr].astype(np.int64) + k * N_USERS)
                s += m
                del F; gc.collect()
        assert s == n, (s, n)
        self.F = pd.DataFrame(cols, copy=False)
        self.y, self.u, self.q, self.items = map(np.concatenate, (y, u, q, it))
        self.main = self.q < N_USERS          # rows of the first (evaluation-split) store


def fit(D, idx, rounds, seed, params=None):
    feats = list(D.F.columns)
    cats = [f for f in RK.CAT_FEATS if f in feats]
    ds = lgb.Dataset(D.F.iloc[idx], D.y[idx], group=np.unique(D.q[idx], return_counts=True)[1],
                     categorical_feature=cats, free_raw_data=True)
    return lgb.train(RK.params_for(RK.OBJECTIVE, seed, **(params or {})), ds, rounds)


def curve(D, tr_users, gt, rng, seed, params=None):
    """As ranker.curve: inner-val users iv drawn from tr_users; inner-train = every row (all stores) of the other
    users; R@20 measured on the main-store rows of iv. With one store this reproduces ranker.curve exactly."""
    iv = np.sort(rng.choice(tr_users, int(len(tr_users) * RK.INNER_VAL_FRAC), replace=False))
    it = np.setdiff1d(tr_users, iv)
    qs = np.unique(D.q[np.isin(D.u, it)])
    bst = fit(D, RK.train_rows(D.q, D.y, qs, rng), RK.MAX_ROUNDS, seed, params)
    vi = np.flatnonzero(np.isin(D.u, iv) & D.main)
    Fv = D.F.iloc[vi]
    out, acc = [], np.zeros(len(vi))
    for r in range(RK.STEP, RK.MAX_ROUNDS + 1, RK.STEP):
        acc += bst.predict(Fv, start_iteration=r - RK.STEP, num_iteration=RK.STEP, raw_score=True)
        h, d = RK.hits(RK.top20(D.u[vi], D.items[vi], acc), gt, iv)
        out.append(h.sum() / d.sum())
    return np.array(out)


def train(D, tr_users, gt, seeds, rounds=None, params=None):
    curves = None
    if rounds is None:
        curves = [curve(D, tr_users, gt, np.random.default_rng(1000 + s), 42 + s, params) for s in seeds]
        rounds = RK.select_rounds(curves)[0]
    qs = np.unique(D.q[np.isin(D.u, tr_users)])
    models = [fit(D, RK.train_rows(D.q, D.y, qs, np.random.default_rng(42 + s)), rounds, 42 + s, params) for s in seeds]
    return models, rounds, curves


def predict(ms, mask, feats, users, models, qmaps=None, chunk=3000):
    """Mean score of models -> top-20 per user (users processed in chunks; qmaps: shift simulation)."""
    preds = {}
    for s in range(0, len(users), chunk):
        r = ms.rows_of(users[s:s + chunk]); r = r[mask[r]]
        F = frame(ms, feats, r)
        if qmaps is not None:
            F = apply_maps(F, qmaps)
        p = np.mean([m.predict(F) for m in models], 0)
        preds.update(RK.top20(ms.user_id[r], ms.item_id[r], p))
        del F; gc.collect()
    return preds


# ---------------------------------------------------------------- shift diagnostics
def quantile_maps(local, full, feats, users, mask_l, mask_f):
    """Per-feature sorted samples of the local and full candidate rows of `users` (same users in both scopes)."""
    rl = local.rows_of(users); rl = rl[mask_l[rl]]
    rf = full.rows_of(users); rf = rf[mask_f[rf]]
    A, B = frame(local, feats, rl), frame(full, feats, rf)
    maps, stats = {}, []
    for f in feats:
        a, b = A[f].to_numpy(np.float64), B[f].to_numpy(np.float64)
        a, b = np.sort(a[np.isfinite(a)]), np.sort(b[np.isfinite(b)])
        maps[f] = (a, b)
        sd = a.std() + 1e-12
        stats.append(dict(feature=f, mean_local=a.mean(), mean_full=b.mean(), smd=(b.mean() - a.mean()) / sd,
                          q50_local=a[len(a) // 2], q50_full=b[len(b) // 2],
                          q90_local=a[int(len(a) * .9)], q90_full=b[int(len(b) * .9)]))
    return maps, pd.DataFrame(stats)


def apply_maps(F, maps, skip=tuple(RK.CAT_FEATS)):
    F = F.copy()
    for f, (a, b) in maps.items():
        if f in skip or f not in F:
            continue
        x = F[f].to_numpy(np.float64); ok = np.isfinite(x)
        p = (np.searchsorted(a, x[ok], "left") + np.searchsorted(a, x[ok], "right")) / (2 * len(a))  # mid-rank CDF
        y = x.copy(); y[ok] = b[np.clip((p * len(b)).astype(np.int64), 0, len(b) - 1)]
        F[f] = y.astype(np.float32)
    return F
