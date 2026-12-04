"""E121 judge: base = z(LGB E106) + z(DIN E110); new = base + 0.5 z(MLP). args: splits reps"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import e030_eval as E, pandas as pd, v2_judge as VJ
from src import ranker as RK
splits = [int(x) for x in sys.argv[1].split(",")]; reps = [int(x) for x in sys.argv[2].split(",")]; T = {}
for s in splits:
    _, gt = E.gt_of(s)
    for fo, (tr, ev) in E.fold_users().items():
        f = fo.replace("->", ""); k = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"])
        l, d, m = (VJ.comp(k, r, s, f, reps) for r in ("lgb_fix_pnqwce2cf2urc3", "dine110ce2e106e108sim_nb3", "nn_e121ce2cf2urc3e108_train"))
        for nm, v in (("base", l + d), ("new w0.5", l + d + 0.5 * m), ("lgb+mlp (diag)", l + m), ("mlp alone", m), ("din alone", d), ("lgb alone", l)):
            h, dd = RK.hits(RK.top20(k.user_id.to_numpy(), k.item_id.to_numpy(), v), gt, ev); T.setdefault(nm, {})[(s, f)] = (h.sum(), dd.sum())
def R(c, ss=None): v = [x for k, x in T[c].items() if ss is None or k[0] == ss]; return sum(a for a, _ in v) / sum(b for _, b in v)
for c in T: print(f"{c:15s} {R(c):.5f} {R(c) - R('base'):+.5f}", {s: round(float(R(c, s) - R('base', s)), 5) for s in splits}, {f"{k[0]}{k[1]}": round(float((T[c][k][0] - T["base"][k][0]) / T["base"][k][1]), 5) for k in T[c]})
