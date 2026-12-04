"""E090 diagnostic: where does the current best V2 blend (LGB pnqw + 1.0 DIN2-nb3, seed means) lose recall?
Per GT item of the eval halves (both folds, both splits): its rank in the blend (in candidates or not), grouped by user
history length, item popularity (train count in the split history), artifact evidence (nearest file-neighbour holder
distance art_dmin) and similarity evidence. Output: experiments/e090/errors.json
  python experiments/e090_errors.py
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import pandas as pd
import e030_eval as E
from v2_judge import comp
from src import nnrank as NN

rows = []
for split in (101, 102):
    fit, gt = E.gt_of(split)
    ms, mk = E.store(split, False)
    nh = fit.groupby("user_id").size(); pop = fit.groupby("item_id").size()
    for fold, (tr, ev) in E.fold_users().items():
        f = fold.replace("->", "")
        keys = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{split}_r1_{f}.parquet", columns=["user_id", "item_id"])
        keys["s"] = comp(keys, "lgb_fix_pnqw", split, f, [1, 2]) + comp(keys, "dine070sim_nb3", split, f, [1, 2])
        keys["rank"] = keys.groupby("user_id").s.rank(ascending=False, method="first")
        U, I, _, X = NN.load_rows(ms, mk, ["art_dmin", "ials_rank", "emb_bge_knn20"], ev)
        F = pd.DataFrame({"user_id": U, "item_id": I, "art_dmin": X[:, 0], "ials_rank": X[:, 1]})
        g = pd.DataFrame([(u, i) for u in ev if u in gt for i in gt[u]], columns=["user_id", "item_id"])
        g = g.merge(keys[["user_id", "item_id", "rank"]], how="left").merge(F, how="left")
        g["ngt"] = g.groupby("user_id").item_id.transform("size")
        g["w"] = np.minimum(g.ngt, 20) / g.ngt                    # micro R@20 denominator share per GT item
        g["nh"] = g.user_id.map(nh).to_numpy(); g["pop"] = g.item_id.map(pop).fillna(0).to_numpy()
        g["split"] = split; rows.append(g)
G = pd.concat(rows, ignore_index=True)
G["band"] = pd.cut(G["rank"].fillna(1e9), [0, 20, 50, 100, 300, 1e8, 2e9], labels=["1-20", "21-50", "51-100", "101-300", "301+", "out"])
tot = G.w.sum()
out = {"R@20": float(G.w[G.band == "1-20"].sum() / tot), "band_share": (G.groupby("band", observed=False).w.sum() / tot).round(4).to_dict()}
def tab(col, bins, labels):
    c = pd.cut(G[col], bins, labels=labels)
    t = G.groupby(c, observed=False).apply(lambda d: pd.Series({"weight_share": d.w.sum() / tot, "R@20": d.w[d.band == "1-20"].sum() / max(d.w.sum(), 1e-9),
                                                               "in_21_100": d.w[d.band.isin(["21-50", "51-100"])].sum() / max(d.w.sum(), 1e-9),
                                                               "out_of_cand": d.w[d.band == "out"].sum() / max(d.w.sum(), 1e-9)}))
    return t.round(4).to_dict(orient="index")
out["by_hist_len"] = tab("nh", [0, 12, 20, 32, 64, 1e9], ["<=12", "13-20", "21-32", "33-64", "65+"])
out["by_item_pop"] = tab("pop", [-1, 5, 10, 20, 50, 100, 1e9], ["<=5", "6-10", "11-20", "21-50", "51-100", "100+"])
out["by_art_dmin"] = tab("art_dmin", [-1, 1, 3, 5, 20, 100, 1e9], ["1", "2-3", "4-5", "6-20", "21-100", "101+/none"])
out["by_ials_rank"] = tab("ials_rank", [-1, 20, 100, 300, 1e9], ["<=20", "21-100", "101-300", "301+"])
Path(ROOT / "experiments" / "e090").mkdir(exist_ok=True)
json.dump(out, open(ROOT / "experiments" / "e090" / "errors.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
