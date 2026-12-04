"""E094: item-capacity calibration (Sinkhorn-like) as post-processing of the V2 blend. No training of rankers.
base = z(LGB pnqw r1,r2) + 1.0*z(DIN nb3 r1,r2) on r101/r102 eval rows (cross-fit AB/BA).
1) calibrator p = sigmoid(a*score + b) (monotone within user) fitted on the OTHER fold's eval rows (labels of other users only).
2) item mass M_i = sum_u p(u,i) over this fold's eval users.
3) target T_i = kappa(pop bucket) * c_fit_i * n_eval/N, kappa = in-candidate hold-out per fit count, estimated on the
   other fold (users disjoint). Serving analogue: kappa from local stores, c = train count (no test labels).
4) score' = logit(p) + gamma * log(T_i / M_i)   (two-sided)  or  min(0, ...) (cap only: only shrink over-recommended items)
   python experiments/e094_sinkhorn.py
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import v2_judge as VJ, e030_eval as E
from src import ranker as RK

BINS = [0, 10, 20, 30, 50, 100, 200, 10**6]
GAMMAS = (0.25, 0.5, 1.0)


def rows(s, f, fit_cnt, val_keys):
    keys = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"])
    keys["score"] = VJ.comp(keys, "lgb_fix_pnqw", s, f, [1, 2]) + VJ.comp(keys, "dine070sim_nb3", s, f, [1, 2])
    keys["rank"] = keys.groupby("user_id").score.rank(ascending=False, method="first")
    kd = keys.user_id.to_numpy(np.int64) * 100000 + keys.item_id.to_numpy()
    keys["y"] = np.isin(kd, val_keys).astype(np.int8)
    keys["c"] = fit_cnt.reindex(keys.item_id).fillna(0).to_numpy()
    return keys


def main():
    res, tot = {}, {}
    for s in (101, 102):
        fit, gt = E.gt_of(s)
        from src.split import random_split
        _, val = random_split(E.load_train(), 0.1, seed=s)
        vk = val.user_id.to_numpy(np.int64) * 100000 + val.item_id.to_numpy()
        fit_cnt = fit.groupby("item_id").size()
        R = {f: rows(s, f, fit_cnt, vk) for f in ("AB", "BA")}
        folds = dict(zip(("AB", "BA"), E.fold_users().values()))
        for f, o in (("AB", "BA"), ("BA", "AB")):
            X, O = R[f], R[o]
            Xs = O.sample(3_000_000, random_state=0)
            feats = lambda D: np.c_[D.score]   # score only: monotone within user (rank term broke order, 1st run)
            lr = LogisticRegression(C=1.0, max_iter=200).fit(feats(Xs), Xs.y)
            lp = lr.decision_function(feats(X)); p = 1 / (1 + np.exp(-lp))
            # kappa(pop) from other fold: in-candidate positives per item / fit count, by bucket
            ob = pd.cut(O.c, BINS); pos_o = O[O.y == 1].groupby(pd.cut(O[O.y == 1].c, BINS), observed=False).size()
            n_users_o = O.user_id.nunique(); items_o = fit_cnt.groupby(pd.cut(fit_cnt, BINS), observed=False).sum()
            kappa = (pos_o / (items_o * n_users_o / 36043)).fillna(0)
            X = X.assign(p=p, lp=lp)
            M = X.groupby("item_id").p.sum()
            c = fit_cnt.reindex(M.index).fillna(0)
            T = kappa.reindex(pd.cut(c, BINS)).to_numpy() * c.to_numpy() * X.user_id.nunique() / 36043
            ratio = pd.Series(np.log(np.maximum(T, 1e-6) / M.to_numpy()), index=M.index)
            r_row = ratio.reindex(X.item_id).to_numpy()
            ev = folds[f][1]
            u, i = X.user_id.to_numpy(), X.item_id.to_numpy()
            variants = {"base": X.score.to_numpy(), "calib": lp}
            for g in GAMMAS:
                variants[f"two_g{g}"] = lp + g * r_row
                variants[f"cap_g{g}"] = lp + g * np.minimum(r_row, 0)
            for k, v in variants.items():
                h, d = RK.hits(RK.top20(u, i, v), gt, ev)
                tot.setdefault((s, k), [0, 0]); tot[(s, k)][0] += h.sum(); tot[(s, k)][1] += d.sum()
            res.setdefault(str(s), {})[f"{f}_ratio_q"] = [float(x) for x in np.quantile(ratio, [.05, .25, .5, .75, .95])]
    ks = [k for (s, k) in tot if s == 101]
    for s in (101, 102):
        b = tot[(s, "base")]
        res[str(s)].update({k: float((tot[(s, k)][0] - b[0]) / b[1]) for k in ks})
    res["pooled"] = {k: float(sum(tot[(s, k)][0] - tot[(s, "base")][0] for s in (101, 102))
                              / sum(tot[(s, "base")][1] for s in (101, 102))) for k in ks}
    json.dump(res, open(ROOT / "experiments" / "v2_e094.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
