"""E021: serve the ranker on features computed from a 90% subset of train, so the serving features have the same
distribution as the 0.1-split training rows (history = 90% of train, scale 1/0.9). rerank_v5..v8 are unchanged.

Serving store (build_serve):
  random_split(train, 0.1, seed) -> fit (90%) / removed (10%). The E009 base store (rerank_v2.build) and the E015 merged
  store (rerank_v5.build_scope) are built from fit with exactly the code and scale (1/0.9) of the 0.1-split training
  stores (rerank_v7.build_split): CF models, iALS factors, review documents, popularity, UserKNN, embeddings kNN and
  artifact-neighbour histories all see fit only. The CLIP candidate decision of the seed-42 store is reused.
  The removed 10% are passed as `val`, so they stay candidates (with label = 1) as the held-out positives do in the
  training stores; within-user rank/percentile features therefore have the same composition as the training rows.
  They are real purchases, so they are dropped after scoring (seen filter = train 100%, seen_mask()).
score_serve   mean model score of the masked, unseen candidate rows -> DataFrame(user_id, item_id, score)
average       per (user, item) mean of the raw scores of several serving stores (same models, so the scales match).
              A candidate missing from a store gets that store's lowest score within the user (as tools/blend.py).
shift_stats   E016 SMD: (mean_other - mean_ref) / sd_ref on the candidate rows of the same users (rerank_v6.quantile_maps).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import rerank_v2 as R2, rerank_v5 as R5, rerank_v6 as R6, rerank_v7 as R7, rerank_v8 as R8
from .data import N_USERS, N_ITEMS, PROC
from .split import random_split

log = R6.log
CACHE = PROC / "cache"
RATIO = 0.1


def serve_paths(seed):
    return CACHE / f"e021_serve_s{seed}", CACHE / f"e009_serve_s{seed}"


def build_serve(train, seed, ials_factors, clip_decision_from):
    """E009 + E015 stores of the 90% subset random_split(train, 0.1, seed). Returns (MergedStore, removed)."""
    fit, removed = random_split(train, RATIO, seed=seed)
    path, base = serve_paths(seed)
    sc = R7.scale_of(RATIO)
    UV = ials_factors(f"serve90seed{seed}", fit)
    if not (base / "dup_partner.npy").exists():
        t = time.time()
        R2.build(base, fit, UV, sc)
        log(f"{base.name} built ({(time.time() - t) / 60:.1f} min, scale {sc:.4f})")
    if not (path / "COMPLETE").exists():
        t = time.time()
        inc = json.loads((Path(clip_decision_from) / "cand_decision.json").read_text())["include_clip"]
        R5.build_scope(path, fit, np.arange(N_USERS), base, UV, sc, removed, include_clip=inc)
        log(f"{path.name} built ({(time.time() - t) / 60:.1f} min)")
    return R6.MergedStore(path, base), removed


def keys_of(u, i):
    return np.asarray(u).astype(np.int64) * N_ITEMS + np.asarray(i)


def seen_mask(ms, train):
    """True for store rows whose (user, item) is in train (100%)."""
    return np.isin(keys_of(ms.user_id, ms.item_id), np.unique(keys_of(train.user_id, train.item_id)))


def score_serve(ms, mask, feats, users, models):
    """mask must already exclude seen rows."""
    return R8.score_all(ms, mask, feats, users, models)


def average(frames):
    """Mean raw score per (user, item) over several score frames; missing -> that frame's within-user minimum."""
    base = None
    for k, S in enumerate(frames):
        cur = S.rename(columns={"score": f"s{k}"})
        base = cur if base is None else base.merge(cur, on=["user_id", "item_id"], how="outer")
    cols = [f"s{k}" for k in range(len(frames))]
    n_present = base[cols].notna().sum(1).to_numpy()
    for c in cols:
        if base[c].isna().any():
            base[c] = base[c].fillna(base.groupby("user_id")[c].transform("min"))
    base["score"] = base[cols].mean(1).astype(np.float32)
    base["n_stores"] = n_present.astype(np.int8)
    return base.sort_values(["user_id", "item_id"], kind="stable").reset_index(drop=True)


def shift_stats(ref, other, feats, users, mask_ref, mask_other):
    return R6.quantile_maps(ref, other, feats, users, mask_ref, mask_other)[1]
