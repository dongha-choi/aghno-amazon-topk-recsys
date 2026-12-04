"""V2 judgement for general z-blends: sum_k w_k * z(mean_r z(run_k rep r)); base spec vs several new specs.

  python experiments/v2_mix.py --base lgb_fix_pnqw:1,dinsim:0.5 --new lgb_fix_pnqw:1,dinsim:1.0 lgb_fix_pnqw:1,dinsim:0.5,nn_pn_train:0.25 --name x
Pass rule as v2_judge (pooled >= +0.0006, both splits positive). Reps used = those present for each run (>= 2 expected).
"""
import sys, json, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import pandas as pd
import e030_eval as E
from src import ranker as RK
from v2_judge import comp, reps_of


def parse(spec):
    return [(r, float(w)) for r, w in (t.split(":") for t in spec.split(","))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--new", nargs="+", required=True)
    ap.add_argument("--splits", type=int, nargs="+", default=[101, 102]); ap.add_argument("--name", required=True)
    a = ap.parse_args()
    specs = [parse(a.base)] + [parse(n) for n in a.new]
    H = np.zeros((len(specs), len(a.splits))); D = np.zeros(len(a.splits))
    reps = {}
    for j, s in enumerate(a.splits):
        _, gt = E.gt_of(s)
        for fold, (tr, ev) in E.fold_users().items():
            f = fold.replace("->", "")
            keys = pd.read_parquet(E.SC / f"{specs[0][0][0]}_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"])
            cache = {}
            u, i = keys.user_id.to_numpy(), keys.item_id.to_numpy()
            for k, sp in enumerate(specs):
                sc = 0
                for run, w in sp:
                    if run not in cache:
                        rr = reps_of(run, s); reps[f"{run}_s{s}"] = rr; cache[run] = comp(keys, run, s, f, rr)
                    sc = sc + w * cache[run]
                h, d = RK.hits(RK.top20(u, i, sc), gt, ev)
                H[k, j] += h.sum()
                if k == 0:
                    D[j] += d.sum()
    out = dict(args=vars(a), reps=reps, results=[])
    for k in range(1, len(specs)):
        dl = (H[k] - H[0]) / D; pooled = float((H[k] - H[0]).sum() / D.sum())
        out["results"].append(dict(spec=a.new[k - 1], pooled_delta=pooled, split_delta=dl.tolist(),
                                   pass_=bool(pooled >= 0.0006 and (dl > 0).all())))
    out["base_r20"] = (H[0] / D).tolist()
    json.dump(out, open(ROOT / "experiments" / f"v2mix_{a.name}.json", "w"), indent=1)
    for r in out["results"]:
        print(f"{r['spec']:60s} pooled {r['pooled_delta']:+.5f} splits {[round(x, 5) for x in r['split_delta']]}")


if __name__ == "__main__":
    main()
