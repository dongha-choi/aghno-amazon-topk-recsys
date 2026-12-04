"""E092 (diagnostic, no training): top-20 boundary lift of the distance<=10 linking-item feature (docs/new_ideas.md 4절 끝).

Same rows / score / labels / leakage checks as E091 (r101 V2 eval rows, blend LGB pnqw + 1.0*DIN nb3, r101 hold-out).
Feature (r101 fit only): for v with 1 <= |pos_v - pos_u| <= 10 and i in F_v - F_u
    w(d)   = 1 - 0.045*(d-1)        (pre-registered from new_ideas 1절: excess rate at d=10 ~ 0.57 of d=1)
    g(s)   = 1 (s=0), 0.6 (s=1), 2.5 (s>=2 with a shared fit-pop<=30 item), 0.85 (s>=2 otherwise)
    lk_mass10 = sum w g / size_v ; lk_unexp10 = sum w 1[s=0] ; lk_size10 = sum w / size_v
Only rows with within-user blend rank 11..50 are evaluated.
Cells = rank band (11-20, 21-30, 31-50) x holder count (1,2,3,4+) x nearest holder distance (1, 2-3, 4-10),
so the comparison is net of what art_c*/art_dmin already tell the ranker. In each cell split at the median
(ties at the top -> >= median); lift = MH risk ratio top/bottom, 95% CI by Greenland-Robins variance.
Decision (pre-registered): pooled 11-50 lift >= 1.2 and CI lower bound > 1 -> go, else close ideas 1 and 2.
  python experiments/e092_lk10_lift.py
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import pandas as pd
from src.data import load_train
from src.split import random_split
import v2_judge as VJ
import e030_eval as E
from e091_lk_lift import file_pos, leak_checks

SPLIT, DMAX = 101, 10
OUTJ = ROOT / "experiments" / "e092" / "lift.json"
COLS = ("lk_mass10", "lk_unexp10", "lk_size10")
BANDS = [10, 20, 30, 50]


def build_feature(fit, pos):
    F = fit[["user_id", "item_id"]]
    pop = F.item_id.value_counts()
    upos = pd.Series(pos.index.to_numpy(), index=pos.to_numpy())
    nfit = F.groupby("user_id").size()
    Fu = F.rename(columns={"user_id": "u"}); Fv = F.rename(columns={"user_id": "v"})
    out, pst = [], {}
    for d in range(1, DMAX + 1):
        for side in (-d, d):
            U = pd.DataFrame({"u": pos.index.to_numpy(), "v": (pos.to_numpy() + side)})
            U["v"] = U.v.map(upos); U = U.dropna(subset=["v"]); U["v"] = U.v.astype(np.int64)
            sh = U.merge(Fu, on="u").merge(Fv, on=["v", "item_id"])
            sh["rare"] = sh.item_id.map(pop).to_numpy() <= 30
            agg = sh.groupby("u").agg(s=("item_id", "size"), rare=("rare", "max"))
            U = U.set_index("u").join(agg).reset_index()
            U["s"] = U.s.fillna(0).astype(int); U["rare"] = U.rare.fillna(False).astype(bool)
            U["size_v"] = (U.v.map(nfit) - U.s).to_numpy()
            U["g"] = np.select([U.s == 0, U.s == 1, U.rare], [1.0, 0.6, 2.5], 0.85)
            U["w"] = 1 - 0.045 * (d - 1); U["d"] = d
            pst[f"d{d}_share_s0"] = float((U.s == 0).mean()) if side > 0 else pst.get(f"d{d}_share_s0")
            X = U[["u", "v", "g", "w", "d", "size_v", "s"]].merge(Fv, on="v")
            X = X.merge(Fu.assign(_in=1), on=["u", "item_id"], how="left")
            out.append(X[X._in.isna()].drop(columns="_in"))
    X = pd.concat(out, ignore_index=True)
    X["mass"] = X.w * X.g / X.size_v; X["unexp"] = X.w * (X.s == 0); X["inv"] = X.w / X.size_v
    A = X.groupby(["u", "item_id"]).agg(lk_mass10=("mass", "sum"), lk_unexp10=("unexp", "sum"),
                                        lk_size10=("inv", "sum"), cnt=("w", "size"), dmin=("d", "min"))
    return A.reset_index().rename(columns={"u": "user_id"}), pst


def mh(H, col, cells):
    num = den = 0.0; P = Q = R = 0.0                     # Greenland-Robins pieces for var(log RR)
    t = {"rt": 0, "ht": 0, "rb": 0, "hb": 0}
    for _, S in H.groupby(cells, observed=True):
        if len(S) < 2: continue
        med = S[col].median(); top = S[col] > med
        if top.sum() == 0: top = S[col] >= med
        if top.sum() == 0 or (~top).sum() == 0: continue
        n1, n0 = int(top.sum()), int((~top).sum()); a, b = int(S.y[top].sum()), int(S.y[~top].sum()); n = n1 + n0
        t["rt"] += n1; t["ht"] += a; t["rb"] += n0; t["hb"] += b
        num += a * n0 / n; den += b * n1 / n
        P += (n1 * n0 * (a + b) - a * b * n) / n ** 2; Q += a * n0 / n; R += b * n1 / n
    rr = num / den if den else float("nan")
    se = float(np.sqrt(P / (Q * R))) if Q and R else float("nan")
    return dict(lift=rr, ci95=[rr * np.exp(-1.96 * se), rr * np.exp(1.96 * se)], log_se=se, **t)


def main():
    train = load_train()
    fit, val = random_split(train, 0.1, seed=SPLIT)
    chk, kf, kv = leak_checks(train, fit, val)
    A, pst = build_feature(fit, file_pos())
    ka = A.user_id.to_numpy(np.int64) * 100000 + A.item_id.to_numpy()
    kfa, kva = np.fromiter(kf, np.int64), np.fromiter(kv, np.int64)
    chk["feature_pairs_in_fit"] = int(np.isin(ka, kfa).sum())
    chk["feature_built_from"] = "r101 fit only (neighbour sets = neighbours' fit; val never read)"
    parts = []
    for f in ("AB", "BA"):
        keys = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{SPLIT}_r1_{f}.parquet", columns=["user_id", "item_id"])
        keys["score"] = (VJ.comp(keys, "lgb_fix_pnqw", SPLIT, f, [1, 2])
                         + 1.0 * VJ.comp(keys, "dine070sim_nb3", SPLIT, f, [1, 2])).astype(np.float32)
        parts.append(keys)
    D = pd.concat(parts, ignore_index=True); del parts
    kd = D.user_id.to_numpy(np.int64) * 100000 + D.item_id.to_numpy()
    chk["eval_rows_in_fit"] = int(np.isin(kd, kfa).sum())
    D["y"] = np.isin(kd, kva).astype(np.int8)
    D["rank"] = D.groupby("user_id").score.rank(ascending=False, method="first")
    nval = val.groupby("user_id").size().clip(upper=20)
    res = dict(leak_checks=chk, pair_stats=pst, blend_R20=float(D[D["rank"] <= 20].y.sum() / nval.sum()),
               gt_denominator=int(nval.sum()))
    D = D[(D["rank"] > 10) & (D["rank"] <= 50)].merge(A, on=["user_id", "item_id"], how="left")
    D["cnt"] = D.cnt.fillna(0)
    res["band_rows_all"] = {f"{lo+1}-{hi}": dict(rows=int(((D["rank"] > lo) & (D["rank"] <= hi)).sum()),
                                                  pos=int(D.y[(D["rank"] > lo) & (D["rank"] <= hi)].sum()))
                            for lo, hi in zip(BANDS[:-1], BANDS[1:])}
    H = D[D.cnt > 0].copy()
    H["band"] = pd.cut(H["rank"], BANDS, labels=["11-20", "21-30", "31-50"])
    H["cb"] = H.cnt.clip(upper=4).astype(int)
    H["db"] = pd.cut(H.dmin, [0, 1, 3, 10], labels=["1", "2-3", "4-10"])
    res["holder_rows"] = int(len(H)); res["holder_pos"] = int(H.y.sum())
    for col in COLS:
        r = {"pooled_11_50": mh(H, col, ["band", "cb", "db"])}
        for b in ("11-20", "21-30", "31-50"):
            r[b] = mh(H[H.band == b], col, ["cb", "db"])
        for db in ("1", "2-3", "4-10"):
            r[f"dmin_{db}"] = mh(H[H.db == db], col, ["band", "cb"])
        res[col] = r
    res["decision"] = {c: bool(res[c]["pooled_11_50"]["lift"] >= 1.2 and res[c]["pooled_11_50"]["ci95"][0] > 1)
                       for c in COLS}
    OUTJ.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUTJ, "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in COLS}, indent=1, default=float))
    for c in COLS:
        print("\n==", c)
        print(pd.DataFrame(res[c]).T[["rt", "ht", "rb", "hb", "lift", "ci95"]].to_string())


if __name__ == "__main__":
    main()
