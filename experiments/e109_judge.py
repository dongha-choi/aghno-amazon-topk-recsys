"""E109 judge: LGB E106 + DIN variants. usage: splits reps [extra DIN run] ; columns: base DIN, ce2 DIN, mean of both, (new), (base+new)"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import e030_eval as E, pandas as pd, v2_judge as VJ
from src import ranker as RK
splits = [int(x) for x in sys.argv[1].split(",")]; reps = [int(x) for x in sys.argv[2].split(",")]
D = {"b": "dine070sim_nb3", "c": "dine101ce2sim_nb3"}; D.update({f"n{j}": r for j, r in enumerate(sys.argv[3:])})
names = list(D) + ["b+c"] + [f"b+{k}" for k in D if k[0] == "n"]; T = {}
for s in splits:
    _, gt = E.gt_of(s)
    for fo, (tr, ev) in E.fold_users().items():
        f = fo.replace("->", ""); k = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"]); uu, ii = k.user_id.to_numpy(), k.item_id.to_numpy()
        zl = VJ.comp(k, "lgb_fix_pnqwce2cf2urc3", s, f, reps); zd = {x: VJ.comp(k, r, s, f, reps) for x, r in D.items()}
        def rec(nm, v): h, d = RK.hits(RK.top20(uu, ii, v), gt, ev); T.setdefault(nm, {})[(s, f)] = (h.sum(), d.sum())
        rec("lgb only", zl)
        for n in names: rec(n, zl + sum(zd[q] for q in n.split("+")) / len(n.split("+")))
        for x in zd: rec("alone " + x, zd[x])
R = lambda c: sum(v[0] for v in T[c].values()) / sum(v[1] for v in T[c].values())
for c in T: print(f"{c:10s} {R(c):.5f} d {R(c) - R('b'):+.5f}", {f"{k[0]}{k[1]}": round(float((v[0] - T['b'][k][0]) / v[1]), 5) for k, v in T[c].items()}, flush=True)
