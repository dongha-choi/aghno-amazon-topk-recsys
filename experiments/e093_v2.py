"""E093: V2 check of averaging two DIN variants (E080 DIN2-nb3 and E089 DIN2-nb3+time+kp) on the same LGB.
base = z(LGB pnqw r1,r2) + 1.0*z(DIN nb3 r1,r2);  new = z(LGB) + 1.0*z(mean(z(nb3), z(time_kp)))
Also reports new2 = z(LGB) + 1.0*z(time_kp) for reference.   python experiments/e093_v2.py
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, pandas as pd
import v2_judge as VJ, e030_eval as E
from src import ranker as RK

def zs(x, u):
    S = pd.DataFrame({"u": u, "s": x}); g = S.groupby("u").s
    return ((S.s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()

out = {}; tot = {}
for s in (101, 102):
    _, gt = E.gt_of(s)
    for fold, (tr, ev) in E.fold_users().items():
        f = fold.replace("->", "")
        keys = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"])
        u, i = keys.user_id.to_numpy(), keys.item_id.to_numpy()
        L = VJ.comp(keys, "lgb_fix_pnqw", s, f, [1, 2])
        A = VJ.comp(keys, "dine070sim_nb3", s, f, [1, 2]); B = VJ.comp(keys, "dine070sim_nb3_time_kp", s, f, [1, 2])
        sc = {"base": L + A, "avg": L + zs((A + B) / 2, u), "tkp": L + B}
        for k, v in sc.items():
            h, d = RK.hits(RK.top20(u, i, v), gt, ev)
            tot.setdefault((s, k), [0, 0]); tot[(s, k)][0] += h.sum(); tot[(s, k)][1] += d.sum()
for s in (101, 102):
    b = tot[(s, "base")]
    out[s] = {k: float((tot[(s, k)][0] - b[0]) / b[1]) for k in ("avg", "tkp")}
    out[s]["base_R20"] = float(b[0] / b[1])
pool = {k: float(sum(tot[(s, k)][0] - tot[(s, "base")][0] for s in (101, 102)) / sum(tot[(s, "base")][1] for s in (101, 102))) for k in ("avg", "tkp")}
res = dict(splits=out, pooled=pool)
json.dump(res, open(ROOT / "experiments" / "v2_e093.json", "w"), indent=1)
print(json.dumps(res, indent=1))
