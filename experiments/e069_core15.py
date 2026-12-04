"""E069: 15-core serving correction. Every item has >= 15 interactions in the full data (train + test), so an item with
train count c <= 14 has >= 15 - c test positives. Posterior (flat prior on N, each pair in test w.p. 0.2):
missing m | c ~ NB(c+1, 0.8) truncated at m >= 15 - c. The local stores have the same truncation but weaker (their
"missing" mass includes the test 20%), and the ranker learned that from item-count features. Correction = item-wise
log-odds shift  gamma * log( r_LB(c) / r_loc(c) )  added to the final blend score after dividing by alpha, the blend
score -> log-odds slope (conditional logit fitted on V2 eval rows). CF/popularity prior; no artifact; no labels used
beyond V2 eval (alpha). Concept: data-generation (filtering) prior = popularity correction (CF side).
  diag   : local test of the local-ratio shift on V2 eval (does the ranker already capture the truncation?)
"""
import sys, json, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import pandas as pd
from scipy.stats import nbinom
from scipy.optimize import minimize_scalar


def ratio(c, p_miss):
    """E[m | c, c + m >= 15] / E[m | c] for missing m ~ NB(c+1, 1-p_miss)."""
    c = np.asarray(c); out = np.ones(len(c))
    m = np.arange(0, 600)
    for k in np.unique(c):
        if k >= 15:
            continue
        w = nbinom.pmf(m, k + 1, 1 - p_miss)
        out[c == k] = (w * m * (m >= 15 - k)).sum() / (w * (m >= 15 - k)).sum() / ((w * m).sum() / w.sum())
    return out


def fit_alpha(u, z, y):
    """conditional logit slope: max sum_pos log softmax_u(alpha z)."""
    df = pd.DataFrame(dict(u=u, z=z, y=y))
    def nll(a):
        s = a * df.z; m = s.groupby(df.u).transform("max"); lse = np.log(np.exp(s - m).groupby(df.u).transform("sum")) + m
        return -((s - lse) * df.y).sum() / df.y.sum()
    return minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x


def diag():
    import e030_eval as E
    from src import ranker as RK
    from src.split import random_split
    from src.data import load_train
    from v2_judge import comp, reps_of
    train = load_train(); res = {}
    for s in (101, 102):
        fit = random_split(train, 0.1, seed=s)[0]; cnt = fit.groupby("item_id").size()
        _, gt = E.gt_of(s)
        for fold, (tr, ev) in E.fold_users().items():
            f = fold.replace("->", "")
            keys = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"])
            z = comp(keys, "lgb_fix_pnqw", s, f, reps_of("lgb_fix_pnqw", s)) + 1.0 * comp(keys, "dinsim", s, f, reps_of("dinsim", s))
            u, i = keys.user_id.to_numpy(), keys.item_id.to_numpy()
            G = pd.DataFrame(dict(user_id=np.repeat(np.array(list(gt.keys())), [len(v) for v in gt.values()]),
                                  item_id=np.concatenate([list(v) for v in gt.values()]), y=1.0))
            y = keys.merge(G, on=["user_id", "item_id"], how="left").y.fillna(0).to_numpy()
            sub = np.isin(u, ev[::4]); a = fit_alpha(u[sub], z[sub], y[sub])
            c = cnt.reindex(i).fillna(0).to_numpy().astype(int)
            lr = np.log(ratio(c, 0.28))   # truncation the r10 eval store itself carries (hold-out 0.08 of 0.28 missing)
            h0, d = RK.hits(RK.top20(u, i, z), gt, ev)
            row = dict(alpha=a, n_low=int((c < 12).sum()))
            for g in (0.5, 1.0, 2.0, 4.0):
                h, _ = RK.hits(RK.top20(u, i, z + g * lr / a), gt, ev)
                row[f"g{g}"] = float((h.sum() - h0.sum()) / d.sum())
            res[f"s{s}_{f}"] = row; print(s, f, json.dumps(row), flush=True)
    json.dump(res, open(ROOT / "experiments" / "e069" / "diag.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["diag"]); a = ap.parse_args()
    (ROOT / "experiments" / "e069").mkdir(exist_ok=True)
    diag()
