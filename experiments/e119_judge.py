"""E102 judge (baseline = ce2): LGB/DIN new-or-base combos on given splits and reps (same reps for both sides)."""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import e030_eval as E, pandas as pd, v2_judge as VJ, json
from src import ranker as RK
splits = [int(x) for x in sys.argv[1].split(",")]; reps = [int(x) for x in sys.argv[2].split(",")]
L = {"b": "lgb_fix_pnqwce2cf2urc3", "n": "lgb_fix_pnqwce2cf2urc3" + (sys.argv[3] if len(sys.argv) > 3 else "e108")}; D = {"b": "dine110ce2e106e108sim_nb3"}
cells = [("b", "b"), ("n", "b"), ("b", ""), ("n", "")]; T = {c: {} for c in cells}
for s in splits:
    _, gt = E.gt_of(s)
    for fo, (tr, ev) in E.fold_users().items():
        f = fo.replace("->", ""); k = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"])
        z = {("L", x): VJ.comp(k, L[x], s, f, reps) for x in "bn"} | {("D", "b"): VJ.comp(k, D["b"], s, f, reps)}
        for c in cells:
            v = sum(z[(m, x)] for m, x in zip("LD", c) if x); h, d = RK.hits(RK.top20(k.user_id.to_numpy(), k.item_id.to_numpy(), v), gt, ev); T[c][(s, f)] = (h.sum(), d.sum())
R = lambda c: sum(v[0] for v in T[c].values()) / sum(v[1] for v in T[c].values())
for c in cells:
    ref = ("b", "b") if all(c) else (("b", "") if c[0] else ("", "b"))
    print(f"LGB {c[0] or '-'} DIN {c[1] or '-'}: {R(c):.5f} delta {R(c) - R(ref):+.5f}", {f"{k[0]}{k[1]}": round(float((v[0] - T[ref][k][0]) / v[1]), 5) for k, v in T[c].items()})
