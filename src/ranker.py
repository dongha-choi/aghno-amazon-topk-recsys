"""Default ranker training (from E011): no early stopping, lr 0.03, fixed number of rounds chosen inside the
training users only.

Round selection (select_rounds): the training users are split again (inner-train 80% / inner-val 20%); a model is
trained to MAX_ROUNDS on inner-train and R@20 (Kaggle micro) on inner-val is measured every STEP rounds. Curves of
several seeds are averaged, smoothed (moving average over 3 checkpoints) and the argmax is the fixed round count.
The final model is trained on all training users with that round count. Evaluation users are never used.

E009 (lr 0.05 + early stopping on 10% of the training users) is kept in experiments/e009_rerank.py for reproducibility.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from . import rerank as RR, rerank_v2 as R2, rerank_v3 as R3

# ---- defaults decided in E011 [mac] (docs/status_report.md 5f) ----
# objective: lambdarank (best mean R@20; rank_xendcg -0.0001, binary -0.0004 vs lambdarank, within noise)
# features : E009 39 + time 4 + UserKNN rank/z  (= E011 config (b)); candidates: E009 "all" + UserKNN top-100
#            (provisional: +0.0008 vs E009 on the 6,000-user sample, 2 of 3 seeds positive; confirm on all users)
# rounds   : re-select with select_rounds() whenever the number of training users changes
#            (6,000-user sample: 150 rounds for config (b), 175 for the E009 baseline)
OBJECTIVE = "lambdarank"
E009_FEATS = RR.ALL_FEATS + R2.EXTRA_VEC + R2.EXTRA_NB + R2.EXTRA_DUP
DEFAULT_FEATS = E009_FEATS + R3.TIME_FEATS + R3.UKNN_FEATS
UKNN_K, UKNN_N = 200, 100
PARAMS = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1, num_threads=8)
RANK_PARAMS = dict(lambdarank_truncation_level=40)
NEG = 100
MAX_ROUNDS = 800
STEP = 25
INNER_VAL_FRAC = 0.2
CAT_FEATS = ["i_cat2", "i_cat3"]


def params_for(objective=OBJECTIVE, seed=42, **over):
    p = {**PARAMS, "objective": objective, "seed": seed}
    if objective in ("lambdarank", "rank_xendcg"):
        p.update(RANK_PARAMS if objective == "lambdarank" else {})
        p.update(metric="ndcg", eval_at=[20])
    else:
        p.update(metric="binary_logloss")
    return {**p, **over}


def train_rows(u, y, users, rng, neg=NEG):
    """Indices of training rows: users with >=1 positive; all positives + `neg` random negatives per user."""
    idx = np.flatnonzero(np.isin(u, users))
    uu, yy = u[idx], y[idx]
    has_pos = pd.Series(yy).groupby(uu).transform("max").to_numpy() > 0
    idx, uu, yy = idx[has_pos], uu[has_pos], yy[has_pos]
    pri = rng.random(len(idx)); pri[yy == 1] = -1
    o = np.lexsort((pri, uu)); idx, uu, yy = idx[o], uu[o], yy[o]
    cc = np.arange(len(uu)) - np.searchsorted(uu, uu)
    npos = pd.Series(yy.astype(np.int64)).groupby(uu).transform("sum").to_numpy()
    return np.sort(idx[(yy == 1) | (cc < npos + neg)])


def fit(F, y, u, idx, rounds, objective=OBJECTIVE, seed=42):
    feats = list(F.columns)
    cats = [f for f in CAT_FEATS if f in feats]
    ds = lgb.Dataset(F.iloc[idx], y[idx], group=np.unique(u[idx], return_counts=True)[1],
                     categorical_feature=cats, free_raw_data=True)
    return lgb.train(params_for(objective, seed), ds, rounds)


def top20(u, items, scores):
    d = pd.DataFrame({"u": u, "i": items, "p": scores})
    d = d.sort_values(["u", "p"], ascending=[True, False]).groupby("u", sort=False).head(20)
    return d.groupby("u")["i"].apply(list).to_dict()


def hits(preds, gt, users):
    users = [x for x in users if x in gt]
    h = np.array([len(set(preds.get(x, [])) & set(gt[x])) for x in users])
    d = np.array([min(len(gt[x]), 20) for x in users])
    return h, d


def curve(F, y, u, items, tr_users, gt, rng, objective=OBJECTIVE, seed=42):
    """R@20 on inner-val users at rounds STEP, 2*STEP, ..., MAX_ROUNDS (inner split of the training users)."""
    iv = np.sort(rng.choice(tr_users, int(len(tr_users) * INNER_VAL_FRAC), replace=False))
    it = np.setdiff1d(tr_users, iv)
    bst = fit(F, y, u, train_rows(u, y, it, rng), MAX_ROUNDS, objective, seed)
    vi = np.flatnonzero(np.isin(u, iv))
    Fv = F.iloc[vi]
    out, acc = [], np.zeros(len(vi))
    for r in range(STEP, MAX_ROUNDS + 1, STEP):  # raw scores accumulated block by block (one full predict in total)
        acc += bst.predict(Fv, start_iteration=r - STEP, num_iteration=STEP, raw_score=True)
        h, d = hits(top20(u[vi], items[vi], acc), gt, iv)
        out.append(h.sum() / d.sum())
    return np.array(out)


def select_rounds(curves):
    """Mean over seeds, moving average over 3 checkpoints, argmax -> rounds."""
    m = np.mean(curves, 0)
    s = np.convolve(np.pad(m, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    return int((np.argmax(s) + 1) * STEP), m, s
