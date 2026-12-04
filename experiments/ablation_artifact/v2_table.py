"""Artifact ablation, V2 (r101 + r102, cross-fit halves, seed reps 1 2): z(mean_r z(LGB)) + w * z(mean_r z(DIN)).

Cells: each component artifact on / off (off = no artifact columns, no artifact-only candidates, no neighbour branch).
Mixed cells (one component off) use the artifact-ON candidate rows; rows the off model never saw get its user minimum
z (same convention in both directions). Pure-off uses the OFF candidate rows. Missing runs are skipped.
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import pandas as pd
import e030_eval as E
from src import ranker as RK
from v2_judge import zs

RUN = {"Lon": "lgb_fix_pnqw", "Loff": "lgb_fix_pnqwnoart", "Don": "dine070sim_nb3", "Dnb0": "dine070sim", "Doff": "dine070sim_noart"}
CELLS = [("on/on", ["Lon", "Don"]), ("LGB on + DIN nb0 (row art on)", ["Lon", "Dnb0"]), ("LGB on + DIN off", ["Lon", "Doff"]),
         ("LGB off + DIN on", ["Loff", "Don"]), ("off/off", ["Loff", "Doff"]),
         ("LGB on only", ["Lon"]), ("LGB off only", ["Loff"]), ("DIN on only", ["Don"]), ("DIN nb0 only", ["Dnb0"]), ("DIN off only", ["Doff"])]
REPS = (1, 2)


def have(run):
    return all((E.SC / f"{run}_s{s}_r{r}_{f}.parquet").exists() for s in (101, 102) for r in REPS for f in ("AB", "BA"))


def comp(keys, run, s, f):
    zz = []
    for r in REPS:
        S = pd.read_parquet(E.SC / f"{run}_s{s}_r{r}_{f}.parquet"); S["z"] = zs(S)
        X = keys.merge(S[["user_id", "item_id", "z"]], on=["user_id", "item_id"], how="left")
        zz.append(X.z.fillna(X.groupby("user_id").z.transform("min")).to_numpy())
    K = keys.copy(); K["score"] = np.mean(zz, 0)
    return zs(K)


def main():
    ok = {k: have(v) for k, v in RUN.items()}; print(ok)
    cells = [(n, c) for n, c in CELLS if all(ok[k] for k in c)]
    H = {n: np.zeros(2) for n, _ in cells}; D = np.zeros(2)
    for j, s in enumerate((101, 102)):
        _, gt = E.gt_of(s)
        for fold, (tr, ev) in E.fold_users().items():
            f = fold.replace("->", ""); cache = {}
            for q, (n, c) in enumerate(cells):
                base = c if all(x in ("Loff", "Doff") for x in c) else [x for x in c if x not in ("Loff", "Doff")]
                kr = RUN[base[0]]
                keys = pd.read_parquet(E.SC / f"{kr}_s{s}_r1_{f}.parquet", columns=["user_id", "item_id"])
                sc = 0
                for x in c:
                    k = (x, len(keys))
                    if k not in cache:
                        cache[k] = comp(keys, RUN[x], s, f)
                    sc = sc + cache[k]
                h, d = RK.hits(RK.top20(keys.user_id.to_numpy(), keys.item_id.to_numpy(), sc), gt, ev)
                H[n][j] += h.sum()
                if q == 0: D[j] += d.sum()
    out = {n: dict(r20=float(H[n].sum() / D.sum()), splits=(H[n] / D).tolist()) for n, _ in cells}
    json.dump(out, open(Path(__file__).parent / "v2_table.json", "w"), indent=1)
    for n, v in out.items():
        print(f"{n:32s} {v['r20']:.5f} {[round(x, 5) for x in v['splits']]}")


if __name__ == "__main__":
    main()
