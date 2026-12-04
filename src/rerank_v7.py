"""E017: ranker training rows built from 0.1 hold-out splits (fit = 90% of train), closer to the serving features
(full store = 100% of train). rerank_v5.py / rerank_v6.py / ranker.py are unchanged.

Split stores (build_split):
  random_split(train, ratio, seed) -> fit / val; E009 store (rerank_v2.build) + E015 merged store (rerank_v5.build_scope)
  with the same candidate/feature code. iALS factors are fitted on fit (cache ials_..._r<ratio>seed<seed>.npz).
  scale = 1 / (1 - ratio): visibility correction of count/distance features, as rerank.py defines it
  (local history = (1 - ratio) * 80% of all interactions vs 80% at test time -> 1.25 for ratio 0.2, 1.111 for 0.1).
  The CLIP candidate decision of the seed-42 store is reused (as E016 split 7).
Data7: rerank_v6.Data with per-part user sets that keep every candidate row. The main part (store 0) needs full
  candidate lists only for the inner-val users of the round-selection curves (R@20 on them); every other user/part
  keeps all positives + `presample_neg` uniform negatives. train_rows later draws NEG=100 negatives uniformly from
  what is kept, so the training negative distribution is the same as with all rows.
inner_val_users(): the inner-val users rerank_v6.curve draws (same rng calls), so they can be kept in full up front.
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import rerank_v2 as R2, rerank_v5 as R5, rerank_v6 as R6, ranker as RK
from .data import N_USERS, PROC
from .split import random_split

log = R6.log
CACHE = PROC / "cache"


def split_tag(seed, ratio):
    return f"r{int(round(ratio * 100)):02d}s{seed}"


def split_paths(seed, ratio):
    t = split_tag(seed, ratio)
    return CACHE / f"e017_{t}", CACHE / f"e009_local_{t}"


def scale_of(ratio):
    return 1.0 / (1.0 - ratio)


def build_split(train, seed, ratio, ials_factors, clip_decision_from):
    """E009 + E015 stores of random_split(train, ratio, seed). Returns (MergedStore, val)."""
    fit, val = random_split(train, ratio, seed=seed)
    path, base = split_paths(seed, ratio)
    sc = scale_of(ratio)
    UV = ials_factors(f"r{int(round(ratio * 100)):02d}seed{seed}", fit)
    if not (base / "dup_partner.npy").exists():
        t = time.time()
        R2.build(base, fit, UV, sc)
        log(f"{base.name} built ({(time.time() - t) / 60:.1f} min, scale {sc:.4f})")
    if not (path / "COMPLETE").exists():
        t = time.time()
        inc = json.loads((Path(clip_decision_from) / "cand_decision.json").read_text())["include_clip"]
        R5.build_scope(path, fit, np.arange(N_USERS), base, UV, sc, val, include_clip=inc)
        log(f"{path.name} built ({(time.time() - t) / 60:.1f} min)")
    return R6.MergedStore(path, base), val


def inner_val_users(tr_users, seeds):
    """Union of the inner-val users rerank_v6.curve draws for these seeds (first call on rng 1000 + s)."""
    out = [np.random.default_rng(1000 + s).choice(tr_users, int(len(tr_users) * RK.INNER_VAL_FRAC), replace=False)
           for s in seeds]
    return np.unique(np.concatenate(out)) if out else np.array([], np.int64)


HARD_COLS = ["ials_rank", "rp3_rank", "ease_rank", "knn_rank", "uknn_rank", "sease_rank", "sials_rank"]


def hard_rows(ms, rs, users, k):
    """E046: per user (users with >=1 positive among rs), the k negatives of rs with the lowest min CF rank."""
    out = []
    for c in range(0, len(rs), 5_000_000):
        out.append(np.nanmin(ms.frame(HARD_COLS, rs[c:c + 5_000_000]).to_numpy(np.float64), 1))
    h = np.concatenate(out); h[~np.isfinite(h)] = 1e9
    uu = np.asarray(ms.user_id[rs]); y = np.asarray(ms.label[rs]) > 0
    ok = np.isin(uu, users) & pd.Series(y).groupby(uu).transform("max").to_numpy()
    h = np.where(y, np.inf, h)
    o = np.lexsort((h, uu)); uo = uu[o]
    cc = np.arange(len(o)) - np.searchsorted(uo, uo)
    sel = o[(cc < k) & ~y[o] & ok[o]]
    return np.sort(rs[sel])


class Data7(R6.Data):
    """parts: list of (store, mask, users, keep_full_users). Rows of keep_full_users are kept in full; other users
    keep positives + presample_neg negatives (users without a positive dropped, as rerank_v6.Data). q = user + k*N_USERS;
    main = rows of part 0 (the store whose labels the round-selection curve scores)."""

    def __init__(self, parts, feats, presample_neg=300, seed=7, chunk=4000, hard_neg=0):
        rng = np.random.default_rng(seed)
        rows = []
        for ms, mask, users, full_u in parts:
            r = ms.rows_of(users); r = r[mask[r]]
            uu = ms.user_id[r]
            infull = np.isin(uu, full_u) if len(full_u) else np.zeros(len(r), bool)
            rs = r[~infull]
            if hard_neg:   # E046: + the hard_neg negatives with the best (lowest) min CF rank of each user
                hard = hard_rows(ms, rs, users, hard_neg)
                rest = np.setdiff1d(rs, hard)
                rs = np.union1d(hard, rest[RK.train_rows(ms.user_id[rest], ms.label[rest], users, rng, neg=presample_neg - hard_neg)])
            else:
                rs = rs[RK.train_rows(ms.user_id[rs], ms.label[rs], users, rng, neg=presample_neg)]
            rows.append(np.sort(np.concatenate([r[infull], rs])))
        n = sum(len(r) for r in rows)
        log(f"  Data7: {n:,} rows ({', '.join(f'{len(r):,}' for r in rows)}) x {len(feats)} feats "
            f"= {n * len(feats) * 4 / 2**30:.1f} GiB")
        cols = {f: np.empty(n, np.float32) for f in feats}
        y, u, q, it = [], [], [], []
        s = 0
        for k, ((ms, mask, users, _), r) in enumerate(zip(parts, rows)):
            for c in range(0, len(users), chunk):
                ub = users[c:c + chunk]
                full = ms.rows_of(ub); full = full[mask[full]]
                F = R6.frame(ms, feats, full)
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
        self.main = self.q < N_USERS
