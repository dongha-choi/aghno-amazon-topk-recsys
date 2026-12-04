import sys; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import e030_eval as E, pandas as pd, v2_judge as VJ
from src import ranker as RK
splits = [int(x) for x in sys.argv[1].split(",")]; reps = [int(x) for x in sys.argv[2].split(",")]
T = {"base": {}, "new": {}}
for s in splits:
    _, gt = E.gt_of(s)
    for fo, (tr, ev) in E.fold_users().items():
        f = fo.replace("->", ""); k = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"])
        for nm, l, d in (("base", "lgb_fix_pnqwce2cf2urc3", "dine110ce2e106e108sim_nb3"), ("new", "lgb_fix_pnqwce2cf2urc3drop26", "dine118poswce2e106e108sim_nb3")):
            v = VJ.comp(k, l, s, f, reps) + VJ.comp(k, d, s, f, reps); h, dd = RK.hits(RK.top20(k.user_id.to_numpy(), k.item_id.to_numpy(), v), gt, ev); T[nm][(s, f)] = (h.sum(), dd.sum())
R = lambda c: sum(v[0] for v in T[c].values()) / sum(v[1] for v in T[c].values())
print(R("base"), R("new"), R("new") - R("base"), {k: round(float((T["new"][k][0] - T["base"][k][0]) / T["base"][k][1]), 5) for k in T["base"]})
