"""E018: rerank_v7 training data (several splits) with a configurable objective and MAX_ROUNDS, plus full candidate
scores for blending. rerank_v6.py / rerank_v7.py / ranker.py are unchanged.

fit / curve / train  = rerank_v6 versions with `objective` (lambdarank / rank_xendcg / binary; ranker.params_for sets the
                       matching metric) and `max_rounds` (E018: 1500, STEP 25 as before). The inner-val draw is the
                       first rng call, exactly as rerank_v6.curve, so rerank_v7.inner_val_users() matches it.
score_all            mean model score for every masked candidate row of `users` -> DataFrame(user_id, item_id, score)
top20_of             top-20 per user from such a frame (ties: stable on row order).
save_models / load   LightGBM text model files.
"""
import gc
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import rerank_v6 as R6, ranker as RK

log = R6.log
MAX_ROUNDS = 1500


def fit(D, idx, rounds, seed, objective="lambdarank", params=None):
    feats = list(D.F.columns)
    cats = [f for f in RK.CAT_FEATS if f in feats]
    ds = lgb.Dataset(D.F.iloc[idx], D.y[idx], group=np.unique(D.q[idx], return_counts=True)[1],
                     categorical_feature=cats, free_raw_data=True)
    bst = lgb.train(RK.params_for(objective, seed, **(params or {})), ds, rounds)
    del ds; gc.collect()
    return bst


def curve(D, tr_users, gt, rng, seed, objective="lambdarank", max_rounds=MAX_ROUNDS, params=None):
    iv = np.sort(rng.choice(tr_users, int(len(tr_users) * RK.INNER_VAL_FRAC), replace=False))
    it = np.setdiff1d(tr_users, iv)
    qs = np.unique(D.q[np.isin(D.u, it)])
    bst = fit(D, RK.train_rows(D.q, D.y, qs, rng), max_rounds, seed, objective, params)
    vi = np.flatnonzero(np.isin(D.u, iv) & D.main)
    Fv = D.F.iloc[vi]
    out, acc = [], np.zeros(len(vi))
    for r in range(RK.STEP, max_rounds + 1, RK.STEP):
        acc += bst.predict(Fv, start_iteration=r - RK.STEP, num_iteration=RK.STEP, raw_score=True)
        h, d = RK.hits(RK.top20(D.u[vi], D.items[vi], acc), gt, iv)
        out.append(h.sum() / d.sum())
    del bst, Fv; gc.collect()
    return np.array(out)


def train(D, tr_users, gt, seeds, objective="lambdarank", rounds=None, max_rounds=MAX_ROUNDS, params=None):
    curves = None
    if rounds is None:
        curves = []
        for s in seeds:
            curves.append(curve(D, tr_users, gt, np.random.default_rng(1000 + s), 42 + s, objective, max_rounds, params))
            log(f"    curve seed {s} ({objective}): best {curves[-1].max():.5f} at {(curves[-1].argmax() + 1) * RK.STEP}")
        rounds = RK.select_rounds(curves)[0]
    qs = np.unique(D.q[np.isin(D.u, tr_users)])
    models = [fit(D, RK.train_rows(D.q, D.y, qs, np.random.default_rng(42 + s)), rounds, 42 + s, objective, params)
              for s in seeds]
    return models, rounds, curves


def score_all(ms, mask, feats, users, models, chunk=3000):
    us, it, sc = [], [], []
    for s in range(0, len(users), chunk):
        r = ms.rows_of(users[s:s + chunk]); r = r[mask[r]]
        F = R6.frame(ms, feats, r)
        sc.append(np.mean([m.predict(F) for m in models], 0).astype(np.float32))
        us.append(ms.user_id[r].astype(np.int32)); it.append(ms.item_id[r].astype(np.int32))
        del F; gc.collect()
    return pd.DataFrame({"user_id": np.concatenate(us), "item_id": np.concatenate(it), "score": np.concatenate(sc)})


def top20_of(S, col="score"):
    return RK.top20(S.user_id.to_numpy(), S.item_id.to_numpy(), S[col].to_numpy())


def save_models(models, path, name):
    path = Path(path); path.mkdir(parents=True, exist_ok=True)
    for k, m in enumerate(models):
        m.save_model(str(path / f"{name}_m{k}.txt"))


def load_models(path, name):
    return [lgb.Booster(model_file=str(p)) for p in sorted(Path(path).glob(f"{name}_m*.txt"))]
