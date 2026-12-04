"""E031: LightGBM ranker training with per-query weights (metric alignment). rerank_v8.py is unchanged.

micro Recall@20 = sum_u hits_u / sum_u min(|GT_u|, 20): every hit counts the same. LightGBM lambdarank (with the
default lambdarank_norm and NDCG's 1/IDCG) gives every QUERY roughly the same total gradient, so a positive of a
user with many positives weighs less. Query weight w_q = (number of positives in the query) ** power restores the
per-hit weighting (power 1). LightGBM takes per-row weights and uses their mean per query for ranking objectives,
so every row of a query gets w_q. The inner round-selection curve is unchanged (it scores micro R@20 already).
"""
import gc

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import rerank_v8 as R8, ranker as RK

log = R8.log
POWER = 1.0


def qweights(q, y, power=None):
    power = POWER if power is None else power
    npos = pd.Series(y.astype(np.float64)).groupby(q).transform("sum").to_numpy()
    return np.maximum(npos, 1.0) ** power


def fit(D, idx, rounds, seed, objective="lambdarank", params=None):
    feats = list(D.F.columns)
    cats = [f for f in RK.CAT_FEATS if f in feats]
    w = qweights(D.q[idx], D.y[idx])
    ds = lgb.Dataset(D.F.iloc[idx], D.y[idx], weight=w, group=np.unique(D.q[idx], return_counts=True)[1],
                     categorical_feature=cats, free_raw_data=True)
    bst = lgb.train(RK.params_for(objective, seed, **(params or {})), ds, rounds)
    del ds; gc.collect()
    return bst


def train(D, tr_users, gt, seeds, objective="lambdarank", rounds=None, max_rounds=R8.MAX_ROUNDS, params=None):
    """rerank_v8.train with weighted fit (also inside the round-selection curve)."""
    orig = R8.fit
    R8.fit = fit
    try:
        return R8.train(D, tr_users, gt, seeds, objective, rounds, max_rounds, params)
    finally:
        R8.fit = orig
