"""E096 S2: V2 rows (r101/r102 eval, cross-fit) blend = z(LGB pnqw r1,r2) + 1.0*z(DIN nb3 r1,r2) + g*z(tower dot).
g chosen on one fold, applied to the other (pre-registered: both folds >= +0.0003 -> S3).
Tower embeddings cache/e096_{U,V}_r<split>.npy were trained on the split's fit only.   python experiments/e096_s2.py 101 [102]
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, pandas as pd
import v2_judge as VJ, e030_eval as E
from src import ranker as RK
from src.data import PROC
G = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)

def zs(x, u):
    S = pd.DataFrame({"u": u, "s": x}); g = S.groupby("u").s
    return ((S.s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()

res = {}
for s in [int(x) for x in sys.argv[1:]]:
    _, gt = E.gt_of(s)
    U = np.load(PROC / "cache" / f"e096_U_r{s}.npy").astype(np.float32); V = np.load(PROC / "cache" / f"e096_V_r{s}.npy").astype(np.float32)
    hits = {}
    for fold, (tr, ev) in E.fold_users().items():
        f = fold.replace("->", "")
        keys = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"])
        u, i = keys.user_id.to_numpy(), keys.item_id.to_numpy()
        base = VJ.comp(keys, "lgb_fix_pnqw", s, f, [1, 2]) + VJ.comp(keys, "dine070sim_nb3", s, f, [1, 2])
        t = zs(np.einsum("ij,ij->i", U[u], V[i]), u)
        for g in G:
            h, d = RK.hits(RK.top20(u, i, base + g * t), gt, ev); hits[(f, g)] = (int(h.sum()), int(d.sum()))
    r = {}
    for f, o in (("AB", "BA"), ("BA", "AB")):
        gbest = max(G, key=lambda g: hits[(o, g)][0])
        r[f] = dict(g_from_other=gbest, delta=(hits[(f, gbest)][0] - hits[(f, 0.0)][0]) / hits[(f, 0.0)][1],
                    curve={str(g): (hits[(f, g)][0] - hits[(f, 0.0)][0]) / hits[(f, 0.0)][1] for g in G})
    r["pass"] = all(r[f]["delta"] >= 0.0003 for f in ("AB", "BA"))
    res[s] = r
    json.dump(res, open(ROOT / "experiments" / "e096" / f"s2_{'_'.join(sys.argv[1:])}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
