"""E127 judge: z(LGB E106 V2) + w z(DIN, final-regime halves) on s101/s102. base = S6 best. args: folds(AB,BA) variants"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import e030_eval as E, pandas as pd, v2_judge as VJ
from src import ranker as RK
FO = sys.argv[1].split(","); VS = sys.argv[2].split(","); T = {}
for s in (101, 102):
    _, gt = E.gt_of(s)
    for fo, (tr, ev) in E.fold_users().items():
        f = fo.replace("->", "")
        if f not in FO: continue
        k = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"]); l = VJ.comp(k, "lgb_fix_pnqwce2cf2urc3", s, f, [1, 2])
        for v in VS:
            d = VJ.comp(k, f"e127{v}", s, f, [1])
            for w in (1, 2, 3, 99):
                h, dd = RK.hits(RK.top20(k.user_id.to_numpy(), k.item_id.to_numpy(), l + w * d), gt, ev); T.setdefault((v, w), {})[(s, f)] = (h.sum(), dd.sum())
def R(c, ss=None): v = [x for k, x in T[c].items() if ss is None or k[0] == ss]; return sum(a for a, _ in v) / sum(b for _, b in v)
for c in T: b = (VS[0], 2); print(f"{c[0]:8s} w{c[1]:<3d} {R(c):.5f} vs base w2 {R(c) - R(b):+.5f}", {s: round(float(R(c, s) - R(b, s)), 5) for s in (101, 102)}, f"same-w {R(c) - R((VS[0], c[1])):+.5f}")
