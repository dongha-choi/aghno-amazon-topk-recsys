"""E026: hold-out leak fixes for the local / split stores. rerank.py .. rerank_v12.py are unchanged.

Leaks found (E026 audit; local / split stores only -- in the full store hist = whole train, so the values coincide):
  i_rating_number   item_meta.rating_number == whole-train count of the item (all 19,547 items). In a split store
                    rating_number - fit count = the item's hold-out count (label information).
                    fix: hist count x scale (full store: train count x 1.0 = unchanged)
  i_average_rating  item_meta.average_rating == whole-train mean rating; differs from the fit mean iff the item has
                    hold-out pairs.  fix: hist mean rating (NaN for items without hist pairs)
  dup_partner       partner accounts (near-duplicate review text, E008) were detected on EVERY review, including the
                    reviews of hold-out pairs; a partner found through a hold-out review copies that very item.
                    fix: detect partners on the reviews of hist pairs only (as the full store does with all train)
FIX_FEATS columns are written to a separate directory per store and read through rerank_v12.ExtStore, which takes
them in place of the store's own columns (stores are never modified).
"""
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import rerank as RR, rerank_v2 as R2
from .data import N_USERS, N_ITEMS, load_reviews

log = RR.log
FIX_FEATS = ["i_rating_number", "i_average_rating", "dup_partner"]


def _norm60(text, min_len):
    return text.map(lambda s: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", str(s).lower())).strip()).str[:min_len]


def dup_pairs_hist(hist, min_len=60, max_group=10, rv=None):
    """R2.dup_text_pairs restricted to the reviews of `hist` pairs."""
    rv = load_reviews(columns=["user_id", "item_id", "text"]) if rv is None else rv
    hk = np.unique(hist.user_id.to_numpy().astype(np.int64) * N_ITEMS + hist.item_id.to_numpy())
    keep = np.isin(rv.user_id.to_numpy().astype(np.int64) * N_ITEMS + rv.item_id.to_numpy(), hk)
    rv = rv[keep]
    key = _norm60(rv.text, min_len)
    d = pd.DataFrame({"u": rv.user_id.to_numpy(), "k": key.to_numpy()})[key.str.len().to_numpy() >= min_len]
    g = d.groupby("k")["u"].unique()
    pairs = set()
    for us in g[g.apply(len).between(2, max_group)]:
        for a in us:
            for b in us:
                if a != b:
                    pairs.add((int(a), int(b)))
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def dup_flag(uu, ii, hist, pairs):
    """1 if a partner account of u holds i in hist (R2.add_dup_partner on arrays)."""
    hu = hist.user_id.to_numpy(); hi = hist.item_id.to_numpy()
    by_u = pd.Series(hi).groupby(hu).apply(np.array)
    keys = [u * N_ITEMS + by_u[p] for u, p in pairs if p in by_u.index]
    keys = np.unique(np.concatenate(keys)) if keys else np.array([], dtype=np.int64)
    q = uu.astype(np.int64) * N_ITEMS + ii
    return np.isin(q, keys).astype(np.float32)


def item_stats(hist, scale):
    cnt = np.bincount(hist.item_id, minlength=N_ITEMS).astype(np.float64)
    rs = np.bincount(hist.item_id, weights=hist.rating.to_numpy().astype(np.float64), minlength=N_ITEMS)
    mean = np.where(cnt > 0, rs / np.maximum(cnt, 1), np.nan)
    return (cnt * scale).astype(np.float32), mean.astype(np.float32)


def fixed_features(uu, ii, hist, scale, pairs):
    rn, ar = item_stats(hist, scale)
    return {"i_rating_number": rn[ii], "i_average_rating": ar[ii], "dup_partner": dup_flag(uu, ii, hist, pairs)}


def save_fixed(out_dir, ms, hist, scale):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t = time.time()
    pairs = dup_pairs_hist(hist)
    uu = np.asarray(ms.user_id); ii = np.asarray(ms.item_id)
    F = fixed_features(uu, ii, hist, scale, pairs)
    for c, v in F.items():
        np.save(out_dir / f"{c}.npy", v)
    (out_dir / "COMPLETE").write_text(f"{len(uu)} rows, scale {scale}, {len(pairs)} directed dup pairs\n")
    log(f"[{out_dir.name}] {len(F)} fixed features for {len(uu):,} rows, {len(pairs)} dup pairs "
        f"({time.time() - t:.0f}s)")
    return len(pairs)


# ---------------------------------------------------------------- audit
def item_leak_scan(F, item, fc, vc, min_rows=50):
    """Item-level leak test. Given the item's fit count fc, its hold-out count vc is split noise, so a feature built
    only from hist / item_meta content cannot track vc within an fc group. Returns per feature the correlation of
    within-fc-group ranks of the feature with those of vc (one row per item: the item's mean feature value)."""
    out = {}
    df = pd.DataFrame({"item": item}).assign(**{c: F[c].to_numpy() for c in F.columns})
    g = df.groupby("item").mean().astype(np.float32)   # float32: drop summation noise of the per-item means
    it = g.index.to_numpy()
    base = pd.DataFrame({"fc": fc[it], "vc": vc[it]}, index=it)
    base["grp"] = base.fc                                  # exact fit count (no binning: a bin would mix fc values)
    ok = base.groupby("grp").vc.transform("size") >= 5
    rv = base.vc.groupby(base.grp).rank(pct=True)
    for c in F.columns:
        x = g[c]
        rx = x.groupby(base.grp).rank(pct=True)
        m = ok & rx.notna() & (x.groupby(base.grp).transform("nunique") > 1)
        out[c] = float(np.corrcoef(rx[m], rv[m])[0, 1]) if m.sum() >= min_rows else float("nan")
    return out
