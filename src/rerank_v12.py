"""E025: artifact structure features (file-order holder geometry). rerank_v4..v11 are unchanged.

Positions: p(u) = rank of user u in the reviews-file user order (artifact.file_user_order, all 36,043 users).
Holders of item j = users with j in `hist` (fit for local / split stores, whole train for the full store). A candidate
row (u, j) never has u among j's holders (candidates are unseen in hist).

ART2_FEATS (all computed by art2_features(uu, ii, hist, order, scale)):
 (a) boundary   a2_dfirst, a2_dlast   signed p - first_pos_j, p - last_pos_j (positions, no scale)
                a2_dfirst_n, a2_dlast_n  the same x n_j / N_USERS (n_j = holder count x scale; ~ expected gap units)
                a2_q        share of j's holders positioned before p (0..1)
                a2_out      p outside [first_pos_j, last_pos_j]
 (b) density    a2_lift5/20/50/200   #holders within +-h / (n_j * 2h / N_USERS)  (box kernel; scale-invariant ratio)
 (c) segments   file cut where the centred moving average of adjacent-user item overlap is a run minimum below the
                20th percentile (fine W=3, coarse W=10). a2_seg{f,c}_share = holders in u's segment / (size - 1) x scale,
                a2_seg{f,c}_size, a2_seg{f,c}_lift = share / (n_j / N_USERS)
 (d) k-NN       a2_knn1/3/5 = distance to the k-th nearest holder (both sides) x 2 n_j / (k N_USERS) (scale-invariant;
                NaN if fewer than k holders)
Scale: counts x scale as rerank.add_artifact_features; ratios (lift, q, k-NN products) need none.
ExtStore: MergedStore that reads extra feature columns from a separate directory (stores are never modified).
diagnose(): step-1 hypothesis test (is the user order a min/max sort key over the user's items?).
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import cf, rerank as RR, rerank_v5 as R5
from .data import N_USERS, N_ITEMS

log = RR.log
BIG = np.int64(1) << 20          # > N_USERS
KNN_K = (1, 3, 5)
LIFT_H = (5, 20, 50, 200)
SEG_W = {"f": 3, "c": 10}
SEG_Q = 0.2
ART2_FEATS = (["a2_dfirst", "a2_dlast", "a2_dfirst_n", "a2_dlast_n", "a2_q", "a2_out"]
              + [f"a2_lift{h}" for h in LIFT_H]
              + [f"a2_seg{g}_{k}" for g in SEG_W for k in ("share", "size", "lift")]
              + [f"a2_knn{k}" for k in KNN_K])


def positions(order):
    rank = np.empty(N_USERS, dtype=np.int64); rank[order] = np.arange(N_USERS)
    return rank


class Holders:
    """Sorted (item, position) keys of hist; per-item first/last/count."""

    def __init__(self, hist, rank):
        self.hk = np.sort(hist.item_id.to_numpy().astype(np.int64) * BIG + rank[hist.user_id.to_numpy()])
        self.item = self.hk // BIG; self.pos = self.hk % BIG
        self.start = np.searchsorted(self.item, np.arange(N_ITEMS + 1))
        self.n = np.diff(self.start)
        has = self.n > 0
        self.first = np.full(N_ITEMS, -1, np.int64); self.last = np.full(N_ITEMS, -1, np.int64)
        self.first[has] = self.pos[self.start[:-1][has]]; self.last[has] = self.pos[self.start[1:][has] - 1]

    def count_between(self, items, lo, hi):
        """#holders of items with lo <= pos <= hi."""
        b = items.astype(np.int64) * BIG
        return np.searchsorted(self.hk, b + hi, "right") - np.searchsorted(self.hk, b + lo, "left")


# ---------------------------------------------------------------- segments
def segments(hist, order, W, q=SEG_Q):
    """Segment id per file position: cut at the minimum of each run of centred-MA(adjacent overlap) below quantile q."""
    X = cf.to_csr(hist)
    Xo = X[order].tocsr(); Xo.data[:] = 1
    a = np.asarray(Xo[:-1].multiply(Xo[1:]).sum(1)).ravel().astype(np.float64)   # edge t = between t and t+1
    k = np.ones(2 * W + 1) / (2 * W + 1)
    m = np.convolve(np.pad(a, W, mode="edge"), k, mode="valid")
    low = m <= np.quantile(m, q)
    cuts = []
    t = 0
    while t < len(m):
        if low[t]:
            e = t
            while e + 1 < len(m) and low[e + 1]:
                e += 1
            cuts.append(t + int(np.argmin(m[t:e + 1])))
            t = e + 1
        else:
            t += 1
    seg = np.zeros(N_USERS, np.int64)
    if cuts:
        seg[np.array(cuts) + 1] = 1
    seg = np.cumsum(seg)
    return seg, a


# ---------------------------------------------------------------- features
def art2_features(uu, ii, hist, order, scale, chunk=2_000_000):
    rank = positions(order)
    H = Holders(hist, rank)
    segs = {g: segments(hist, order, W)[0] for g, W in SEG_W.items()}
    seg_lo = {g: np.searchsorted(s, np.arange(s.max() + 1)) for g, s in segs.items()}
    seg_size = {g: np.bincount(s) for g, s in segs.items()}
    out = {f: np.empty(len(uu), np.float32) for f in ART2_FEATS}
    for s0 in range(0, len(uu), chunk):
        sl = slice(s0, s0 + chunk)
        it = ii[sl].astype(np.int64); p = rank[uu[sl]]
        n = H.n[it].astype(np.float64); ok = n > 0
        nan = np.where(ok, 1.0, np.nan)
        fp, lp = H.first[it], H.last[it]
        out["a2_dfirst"][sl] = np.where(ok, p - fp, np.nan)
        out["a2_dlast"][sl] = np.where(ok, p - lp, np.nan)
        out["a2_dfirst_n"][sl] = out["a2_dfirst"][sl] * n * scale / N_USERS
        out["a2_dlast_n"][sl] = out["a2_dlast"][sl] * n * scale / N_USERS
        before = np.searchsorted(H.hk, it * BIG + p) - H.start[it]
        out["a2_q"][sl] = np.where(ok, before / np.maximum(n, 1), np.nan)
        out["a2_out"][sl] = np.where(ok, ((p < fp) | (p > lp)).astype(np.float64), np.nan)
        for h in LIFT_H:
            c = H.count_between(it, p - h, p + h)
            out[f"a2_lift{h}"][sl] = c / np.maximum(n * 2 * h / N_USERS, 1e-9) * nan
        for g in SEG_W:
            sg = segs[g][p]
            lo = seg_lo[g][sg]; size = seg_size[g][sg]
            c = H.count_between(it, lo, lo + size - 1)
            share = c / np.maximum(size - 1, 1)
            out[f"a2_seg{g}_share"][sl] = share * scale
            out[f"a2_seg{g}_size"][sl] = size
            out[f"a2_seg{g}_lift"][sl] = share / np.maximum(n / N_USERS, 1e-9) * nan
        # k-th nearest holder: 5 left + 5 right candidates
        idx = H.start[it] + before                              # first holder at/after p
        K = max(KNN_K)
        D = np.full((len(it), 2 * K), np.inf)
        for k in range(K):
            r = idx + k; okr = r < H.start[it + 1]
            D[okr, k] = H.pos[r[okr]] - p[okr]
            l = idx - 1 - k; okl = l >= H.start[it]
            D[okl, K + k] = p[okl] - H.pos[l[okl]]
        D.sort(1)
        for k in KNN_K:
            d = D[:, k - 1]
            out[f"a2_knn{k}"][sl] = np.where(np.isfinite(d), d * 2 * n / (k * N_USERS), np.nan)
        del D; gc.collect()
    return out


def save_features(out_dir, ms, hist, order, scale):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t = time.time()
    F = art2_features(ms.user_id, ms.item_id, hist, order, scale)
    for c, v in F.items():
        np.save(out_dir / f"{c}.npy", v)
    (out_dir / "COMPLETE").write_text(f"{len(ms.user_id)} rows, scale {scale}\n")
    log(f"[{out_dir.name}] {len(F)} art2 features for {len(ms.user_id):,} rows ({time.time() - t:.0f}s)")


class ExtStore(R5.MergedStore):
    """MergedStore + extra columns from `extra` directories (same row order as the store)."""

    def __init__(self, path, base_path, extra=()):
        super().__init__(path, base_path)
        self.extra = [Path(e) for e in extra]

    def frame(self, cols, rows=None):
        rows = np.arange(len(self.user_id)) if rows is None else rows
        mine, rest = {}, []
        for c in cols:
            for e in self.extra:
                f = e / f"{c}.npy"
                if f.exists():
                    mine[c] = np.asarray(np.load(f, mmap_mode="r")[rows]); break
            else:
                rest.append(c)
        F = super().frame(rest, rows) if rest else pd.DataFrame(index=np.arange(len(rows)))
        for c, v in mine.items():
            F[c] = v
        return F[cols]


# ---------------------------------------------------------------- step-1 diagnosis
def diagnose(fit, val, order, n_perm=3, seed=0):
    """(a) history pairs where the user is the first/last holder of the item (and distance to the nearest
    other-holder boundary) vs random user orders; (b) where held-out items fall relative to the fit holder range."""
    rng = np.random.default_rng(seed)
    res = {}

    def stats(rank, tag):
        H = Holders(fit, rank)
        fu, fi = fit.user_id.to_numpy(), fit.item_id.to_numpy().astype(np.int64)
        p = rank[fu]; n = H.n[fi]
        m = n >= 2
        is_first = (p == H.first[fi]) & m; is_last = (p == H.last[fi]) & m
        r = {"hist_pairs_n>=2": int(m.sum()),
             "share_user_is_first_holder": float(is_first[m].mean()), "share_user_is_last_holder": float(is_last[m].mean()),
             "expected_random_1/n": float((1.0 / n[m]).mean())}
        uf = pd.Series(is_first).groupby(fu).any(); ul = pd.Series(is_last).groupby(fu).any()
        r["users_first_of_any"] = float(uf.mean()); r["users_last_of_any"] = float(ul.mean())
        r["users_first_and_last_of_some"] = float((uf & ul).mean())
        # (b) held-out pairs vs the fit holder range
        vi = val.item_id.to_numpy().astype(np.int64); vp = rank[val.user_id.to_numpy()]
        ok = H.n[vi] >= 2
        f, l = H.first[vi][ok], H.last[vi][ok]; q = vp[ok]
        r["val_pairs_n>=2"] = int(ok.sum())
        r["val_inside"] = float(((q >= f) & (q <= l)).mean())
        for d in (1, 5, 20, 100):
            r[f"val_left_out_<= {d}"] = float(((q < f) & (f - q <= d)).mean())
            r[f"val_right_out_<= {d}"] = float(((q > l) & (q - l <= d)).mean())
        r["val_left_out_any"] = float((q < f).mean()); r["val_right_out_any"] = float((q > l).mean())
        return r

    rank = positions(order)
    res["file"] = stats(rank, "file")
    perms = [stats(rng.permutation(N_USERS), "perm") for _ in range(n_perm)]
    res["random"] = {k: float(np.mean([p[k] for p in perms])) for k in perms[0]}
    res["ratio_file_over_random"] = {k: (res["file"][k] / res["random"][k] if res["random"][k] else float("nan"))
                                     for k in res["file"]}
    # adjacent overlap / segment sizes (for (c))
    for g, W in SEG_W.items():
        seg, a = segments(fit, order, W)
        sz = np.bincount(seg)
        res[f"segments_{g}"] = dict(W=W, n_segments=int(len(sz)), size_median=float(np.median(sz)),
                                    size_mean=float(sz.mean()), size_p90=float(np.quantile(sz, 0.9)))
    res["adjacent_share_ge1"] = float((a >= 1).mean())
    return res
