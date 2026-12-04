"""Seed-averaged V2 judgement: blend = z(mean_r z(LGB run r)) + w_nn * z(mean z(NN runs)), new vs base, per split & fold.

  python experiments/v2_judge.py --base-lgb lgb_fix_pnqw --new-lgb lgb_fix_pnqwsim [--base-nn nn_pn_train] [--new-nn ...]
Runs are e030 score files <run>_s<split>_r<rep>_<AB|BA>.parquet; reps present for both are used (needs >= 2 for a verdict).
Pass = pooled delta >= +0.0006 and both splits positive.
"""
import sys, json, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import pandas as pd
import e030_eval as E
from src import ranker as RK


def zs(S):
    g = S.groupby("user_id").score
    return ((S.score - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


def comp(keys, runs, split, f, reps):
    zz = []
    for r in reps:
        X = keys.merge(pd.read_parquet(E.SC / f"{runs}_s{split}_r{r}_{f}.parquet"), on=["user_id", "item_id"], how="left")
        assert X.score.notna().all(), runs
        zz.append(zs(X))
    K = keys.copy(); K["score"] = np.mean(zz, 0)
    return zs(K)


REPS = (1, 2, 3)


def reps_of(run, split):
    return [r for r in REPS if all((E.SC / f"{run}_s{split}_r{r}_{f}.parquet").exists() for f in ("AB", "BA"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-lgb", default="lgb_fix_pnqw"); ap.add_argument("--new-lgb", default=None)
    ap.add_argument("--base-nn", default="nn_pn_train"); ap.add_argument("--new-nn", default=None)
    ap.add_argument("--w-nn", type=float, default=0.5)
    ap.add_argument("--splits", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--name", required=True)
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3], help="restrict to these reps (diagnostics)")
    a = ap.parse_args()
    global REPS
    REPS = tuple(a.reps)
    out = dict(args=vars(a), splits={})
    tot = {"b": 0, "n": 0, "d": 0}
    for s in a.splits:
        _, gt = E.gt_of(s)
        rl_b = reps_of(a.base_lgb, s); rl_n = reps_of(a.new_lgb or a.base_lgb, s)
        rn_b = reps_of(a.base_nn, s); rn_n = reps_of(a.new_nn or a.base_nn, s)
        res = dict(reps=dict(base_lgb=rl_b, new_lgb=rl_n, base_nn=rn_b, new_nn=rn_n), folds={})
        for fold, (tr, ev) in E.fold_users().items():
            f = fold.replace("->", "")
            keys = pd.read_parquet(E.SC / f"{a.base_lgb}_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"])
            sb = comp(keys, a.base_lgb, s, f, rl_b) + a.w_nn * comp(keys, a.base_nn, s, f, rn_b)
            sn = comp(keys, a.new_lgb or a.base_lgb, s, f, rl_n) + a.w_nn * comp(keys, a.new_nn or a.base_nn, s, f, rn_n)
            lgb_n = comp(keys, a.new_lgb or a.base_lgb, s, f, rl_n); lgb_b = comp(keys, a.base_lgb, s, f, rl_b)
            u, i = keys.user_id.to_numpy(), keys.item_id.to_numpy()
            hb, d = RK.hits(RK.top20(u, i, sb), gt, ev); hn, _ = RK.hits(RK.top20(u, i, sn), gt, ev)
            hlb, _ = RK.hits(RK.top20(u, i, lgb_b), gt, ev); hln, _ = RK.hits(RK.top20(u, i, lgb_n), gt, ev)
            res["folds"][fold] = dict(base=float(hb.sum() / d.sum()), new=float(hn.sum() / d.sum()),
                                      delta=float((hn.sum() - hb.sum()) / d.sum()),
                                      lgb_only_delta=float((hln.sum() - hlb.sum()) / d.sum()))
            tot["b"] += hb.sum(); tot["n"] += hn.sum(); tot["d"] += d.sum()
            res.setdefault("_h", [0, 0, 0]); res["_h"][0] += hb.sum(); res["_h"][1] += hn.sum(); res["_h"][2] += d.sum()
        hb_, hn_, d_ = res.pop("_h")
        res["delta"] = float((hn_ - hb_) / d_)
        out["splits"][str(s)] = res
    out["pooled_delta"] = float((tot["n"] - tot["b"]) / tot["d"])
    out["pass"] = bool(out["pooled_delta"] >= 0.0006 and all(v["delta"] > 0 for v in out["splits"].values()))
    json.dump(out, open(ROOT / "experiments" / f"v2_{a.name}.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
