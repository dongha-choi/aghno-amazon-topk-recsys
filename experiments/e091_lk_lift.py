"""E091 (diagnostic, no training): within-decile lift of the linking-item feature lk_mass_d1 (docs/new_ideas.md idea 1).

Rows   = r101 V2 eval rows (serving-shaped candidate sets, cross-fit AB/BA score files).
Score  = current best V2 blend: z(mean z LGB lgb_fix_pnqw r1,r2) + 1.0 * z(mean z DIN dine070sim_nb3 r1,r2).
Label  = (u,i) in the r101 hold-out (val).
Feature (ONLY from r101 fit; neighbours' hold-outs are hidden too, as at serving):
  for v in {u-1, u+1} (reviews-file user order), i in F_v - F_u:
    s_uv = |F_u & F_v|, size_v = |F_v - F_u|
    g(s)   = 1 (s=0), 0.6 (s=1), 2.5 (s>=2 and some shared item has fit pop <= 30), 0.85 (s>=2 otherwise)
    lk_mass_d1 = sum g(s_uv)/size_v ; lk_expl = sum g(s_uv) ; lk_size = sum 1/size_v ; cnt = number of such v
Lift   = among rows with cnt>0, inside each (score decile, cnt) cell split the variant at its cell median;
         lift = hit rate(top half) / hit rate(bottom half), pooled over cells (rows weighted as is).
  python experiments/e091_lk_lift.py
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import pandas as pd
from src.data import load_train, PROC
from src.split import random_split
import v2_judge as VJ
import e030_eval as E

SPLIT = 101
BANDS = [0, 10, 20, 30, 50, 100]
COLS = ("lk_mass_d1", "lk_unexp", "lk_expl", "lk_size")   # lk_unexp = #holder neighbours whose adjacency is unexplained (s=0)
OUTJ = ROOT / "experiments" / "e091" / "lift.json"


def file_pos():
    r = pd.read_parquet(PROC / "train_reviews.parquet", columns=["user_id"])
    first = pd.Series(np.arange(len(r))).groupby(r.user_id.to_numpy()).min().sort_values()
    return pd.Series(np.arange(len(first)), index=first.index.to_numpy())


def leak_checks(train, fit, val):
    chk = {}
    k = lambda d: d.user_id.astype(np.int64) * 100000 + d.item_id
    kf, kv, kt = set(k(fit)), set(k(val)), set(k(train))
    chk["fit_and_val_disjoint"] = len(kf & kv) == 0
    chk["fit_plus_val_is_train"] = (kf | kv) == kt and len(kf) + len(kv) == len(kt)
    chk["val_frac"] = len(kv) / len(kt)
    return chk, kf, kv


def build_feature(fit, pos):
    """(u,i) -> lk_* using fit only."""
    F = fit[["user_id", "item_id"]].copy(); F["p"] = F.user_id.map(pos).to_numpy()
    pop = F.item_id.value_counts()
    upos = pd.Series(pos.index.to_numpy(), index=pos.to_numpy())          # position -> user
    nfit = F.groupby("user_id").size()
    out = []
    for side in (-1, +1):
        U = pd.DataFrame({"u": pos.index.to_numpy(), "pu": pos.to_numpy()})
        U["v"] = U.pu.add(side).map(upos)
        U = U.dropna(subset=["v"]); U["v"] = U.v.astype(np.int64)
        # shared items between u and v (fit only)
        Fu = F.rename(columns={"user_id": "u"})[["u", "item_id"]]
        Fv = F.rename(columns={"user_id": "v"})[["v", "item_id"]]
        sh = U[["u", "v"]].merge(Fu, on="u").merge(Fv, on=["v", "item_id"])
        sh["rare"] = sh.item_id.map(pop).to_numpy() <= 30
        agg = sh.groupby("u").agg(s=("item_id", "size"), rare=("rare", "max"))
        U = U.set_index("u").join(agg).reset_index()
        U["s"] = U.s.fillna(0).astype(int); U["rare"] = U.rare.fillna(False).astype(bool)
        U["size_v"] = (U.v.map(nfit) - U.s).to_numpy()
        U["g"] = np.select([U.s == 0, U.s == 1, U.rare], [1.0, 0.6, 2.5], 0.85)
        # neighbour items not in F_u
        X = U[["u", "v", "g", "size_v", "s"]].merge(Fv, on="v")
        X = X.merge(Fu.assign(_in=1), on=["u", "item_id"], how="left")
        X = X[X._in.isna()].drop(columns="_in")
        out.append(X)
    X = pd.concat(out, ignore_index=True)
    X["mass"] = X.g / X.size_v; X["inv"] = 1.0 / X.size_v; X["unexp"] = (X.s == 0).astype(float)
    A = X.groupby(["u", "item_id"]).agg(lk_mass_d1=("mass", "sum"), lk_expl=("g", "sum"),
                                        lk_size=("inv", "sum"), lk_unexp=("unexp", "sum"), cnt=("g", "size"), smin=("s", "min"))
    A = A.reset_index().rename(columns={"u": "user_id"})
    pair_stats = dict(pairs=int(len(U)), share_s0=float((U.s == 0).mean()), share_s1=float((U.s == 1).mean()),
                      share_s2p=float((U.s >= 2).mean()))
    return A, pair_stats


def lift_table(D, col):
    rows, tot, mh = [], {"rt": 0, "ht": 0, "rb": 0, "hb": 0}, [0.0, 0.0]
    for dec in range(10):
        r = {"decile": dec + 1}
        for k in tot: r[k] = 0
        for c in (1, 2):
            S = D[(D.dec == dec) & (D.cnt == c)]
            if len(S) < 2: continue
            med = S[col].median()
            top = S[col] > med
            if top.sum() == 0:                           # ties at the top: split at >= median instead
                top = S[col] >= med
            if top.sum() == 0 or (~top).sum() == 0:      # all ties: no split possible in this cell
                continue
            n = len(S); mh[0] += S.y[top].sum() * (~top).sum() / n; mh[1] += S.y[~top].sum() * top.sum() / n
            r["rt"] += int(top.sum()); r["ht"] += int(S.y[top].sum())
            r["rb"] += int((~top).sum()); r["hb"] += int(S.y[~top].sum())
        for k in tot: tot[k] += r[k]
        r["lift"] = (r["ht"] / r["rt"]) / (r["hb"] / r["rb"]) if r["rt"] and r["rb"] and r["hb"] else float("nan")
        if r["ht"] and r["hb"]:
            r["log_se"] = float(np.sqrt(1 / r["ht"] - 1 / r["rt"] + 1 / r["hb"] - 1 / r["rb"]))
        rows.append(r)
    pooled = (tot["ht"] / tot["rt"]) / (tot["hb"] / tot["rb"])
    se = float(np.sqrt(1 / tot["ht"] - 1 / tot["rt"] + 1 / tot["hb"] - 1 / tot["rb"]))
    return rows, dict(mh=mh[0] / mh[1] if mh[1] else float("nan"), pooled=pooled, log_se=se, ci95=[pooled * np.exp(-1.96 * se), pooled * np.exp(1.96 * se)], **tot)


def main():
    train = load_train()
    fit, val = random_split(train, 0.1, seed=SPLIT)
    chk, kf, kv = leak_checks(train, fit, val)
    pos = file_pos()
    A, pst = build_feature(fit, pos)
    # feature table must not contain any fit pair (candidates are unseen items) -> check
    ka = A.user_id.astype(np.int64) * 100000 + A.item_id
    chk["feature_pairs_in_fit"] = int(np.isin(ka.to_numpy(), np.fromiter(kf, np.int64)).sum())
    chk["feature_pairs_that_are_val"] = int(np.isin(ka.to_numpy(), np.fromiter(kv, np.int64)).sum())
    chk["feature_built_from"] = "r101 fit only (neighbour sets = neighbours' fit; val never read)"
    parts = []
    for f in ("AB", "BA"):
        keys = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{SPLIT}_r1_{f}.parquet", columns=["user_id", "item_id"])
        sc = VJ.comp(keys, "lgb_fix_pnqw", SPLIT, f, [1, 2]) + 1.0 * VJ.comp(keys, "dine070sim_nb3", SPLIT, f, [1, 2])
        keys["score"] = sc.astype(np.float32)
        parts.append(keys)
    D = pd.concat(parts, ignore_index=True); del parts
    kd = D.user_id.to_numpy(np.int64) * 100000 + D.item_id.to_numpy()
    chk["eval_rows_in_fit"] = int(np.isin(kd, np.fromiter(kf, np.int64)).sum())
    D["y"] = np.isin(kd, np.fromiter(kv, np.int64)).astype(np.int8)
    chk["val_in_candidates_frac"] = float(D.y.sum() / len(kv))
    D["rank"] = D.groupby("user_id").score.rank(ascending=False, method="first")
    # current blend R@20 (sanity vs V2 numbers)
    nval = val.groupby("user_id").size().clip(upper=20)
    r20 = D[(D["rank"] <= 20)].y.sum() / nval.sum()
    D["dec"] = pd.qcut(D.score.rank(method="first"), 10, labels=False)
    D = D.merge(A, on=["user_id", "item_id"], how="left")
    for c in ("lk_mass_d1", "lk_expl", "lk_size", "lk_unexp", "cnt"): D[c] = D[c].fillna(0)
    H = D[D.cnt > 0].copy()
    res = dict(leak_checks=chk, pair_stats=pst, blend_R20=float(r20), rows=int(len(D)), holder_rows=int(len(H)),
               holder_pos=int(H.y.sum()), all_pos=int(D.y.sum()))
    # context: decile composition
    res["deciles"] = [dict(decile=d + 1, rows=int((D.dec == d).sum()), pos=int(D.y[D.dec == d].sum()),
                           holder_rows=int((H.dec == d).sum()), holder_pos=int(H.y[H.dec == d].sum()))
                      for d in range(10)]
    for col in COLS:
        rows, pooled = lift_table(H, col)
        res[col] = dict(by_decile=rows, pooled=pooled)
        # top-score region: within-user rank <= 100, finer
        Ht = H[H["rank"] <= 100].copy(); Ht["dec"] = pd.cut(Ht["rank"], BANDS, labels=False)
        rr, pp = lift_table(Ht.assign(dec=Ht.dec), col)
        res[col]["rank_bands"] = dict(bands=BANDS, by_band=rr[:len(BANDS) - 1], pooled=pp)
    # explained vs unexplained directly (cnt==1 rows): hit rate by smin
    H1 = H[H.cnt == 1]
    res["cnt1_by_s"] = {str(k): dict(rows=int(len(g)), pos=int(g.y.sum()), rate=float(g.y.mean()))
                        for k, g in H1.groupby(H1.smin.clip(upper=2))}
    res["cnt1_by_s_top_decile"] = {str(k): dict(rows=int(len(g)), pos=int(g.y.sum()), rate=float(g.y.mean()))
                                   for k, g in H1[H1.dec == 9].groupby(H1.smin.clip(upper=2))}
    OUTJ.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUTJ, "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in COLS}, indent=1, default=float))
    for col in COLS:
        print("\n==", col, "pooled", json.dumps(res[col]["pooled"], default=float))
        print(pd.DataFrame(res[col]["by_decile"]).round(3).to_string(index=False))
        print("rank bands", BANDS); print(pd.DataFrame(res[col]["rank_bands"]["by_band"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
