"""E086: conditional combiner of the two stage-1 rankers (LGB pnqw, DIN2-nb3) instead of the fixed z(LGB) + 1.0 z(DIN).

Concept: Hybrid (learned, context-dependent blending of a CF/content/artifact GBDT and a target-attention NN).
artifact: through the stage-1 scores and the raw row features (art_* columns; drop them with --no-art for the ablation).
Why: E082/E083 showed that teaching DIN what LGB already knows removes the blend gain; what was never learned is WHEN to
trust which model (history length, item popularity, artifact evidence, the two models' agreement). A small LightGBM
lambdarank over each user's stage-1 top-100 with [z_lgb, z_din, z_sum, their per-user ranks, raw row features] learns that.
Leak-free cross-fit inside each V2 split (same as E084): for eval fold A->B (eval users B) the combiner is trained on A
users whose stage-1 scores are the OOF B->A files (models fit on B), and applied to B users with the A->B files.
Serving (if it passes): train on all OOF users of both splits, apply to the final full-store LGB24 / DIN z-scores.
  python experiments/e086_meta.py [--split 101 102] [--top 100]
"""
import sys, json, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import pandas as pd
import lightgbm as lgb

import e030_eval as E
import e084_ctx2 as C
from src import nnrank as NN, ranker as RK

log = E.log
P = dict(objective="lambdarank", metric="ndcg", eval_at=[20], learning_rate=0.03, num_leaves=31, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, lambdarank_truncation_level=40)


def frame(split, f, users, a, ms, mk, feats):
    C.K = a.top
    top = C.stage1(split, f, users, a.lgb, a.din, a.w)
    g = top.groupby("user_id", sort=False)
    top["rl"] = g.zl.rank(ascending=False).astype(np.float32); top["rd"] = g.zd.rank(ascending=False).astype(np.float32)
    top["dz"] = (top.zd - top.zl).astype(np.float32)
    U, I, Y, X = NN.load_rows(ms, mk, feats, np.sort(top.user_id.unique()))
    R = pd.DataFrame(X, columns=feats).assign(user_id=U, item_id=I, y=Y.astype(np.int32))
    top = top.merge(R, on=["user_id", "item_id"], how="left").sort_values(["user_id", "rk"]).reset_index(drop=True)
    assert top.y.notna().all()
    return top


def hits(df, col, gt, users):
    t = df.sort_values(["user_id", col], ascending=[True, False]).groupby("user_id", sort=False).head(20)
    preds = t.groupby("user_id").item_id.apply(list).to_dict()
    return RK.hits(preds, gt, users)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--lgb", default="lgb_fix_pnqw"); ap.add_argument("--din", default="dine070sim_nb3")
    ap.add_argument("--w", type=float, default=1.0); ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=600); ap.add_argument("--no-art", action="store_true")
    ap.add_argument("--name", default="e086")
    a = ap.parse_args()
    from e063_simfeat import SIM_FEATS
    E.SIM = True; feats = E.FEATS + SIM_FEATS
    cols = ["zl", "zd", "s", "rk", "rl", "rd", "dz"] + [c for c in feats if not (a.no_art and c.startswith("art_"))]
    out = dict(args=vars(a), splits={}); tot = np.zeros(3); t0 = time.time()
    for split in a.split:
        _, gt = E.gt_of(split); ms, mk = E.store(split, False)
        res = {}; hs = np.zeros(3)
        for fold, (tr, ev) in E.fold_users().items():
            fa, fb = fold.split("->")
            D = frame(split, fb + fa, tr, a, ms, mk, feats); V = frame(split, fa + fb, ev, a, ms, mk, feats)
            rng = np.random.default_rng(3); uu = D.user_id.unique(); iv = set(rng.choice(uu, len(uu) // 10, replace=False))
            m = D.user_id.isin(iv).to_numpy()
            grp = lambda d: d.groupby("user_id", sort=False).size().to_numpy()
            dtr = lgb.Dataset(D.loc[~m, cols], D.y[~m], group=grp(D[~m])); dva = lgb.Dataset(D.loc[m, cols], D.y[m], group=grp(D[m]))
            preds, best = [], []
            for seed in (0, 1):
                bst = lgb.train({**P, "seed": seed}, dtr, a.rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(80, verbose=False)])
                preds.append(bst.predict(V[cols], num_iteration=bst.best_iteration)); best.append(bst.best_iteration)
            V["meta"] = np.mean(preds, 0)
            hb, d = hits(V, "s", gt, ev); hn, _ = hits(V, "meta", gt, ev)
            r = dict(base=float(hb.sum() / d.sum()), new=float(hn.sum() / d.sum()), delta=float((hn.sum() - hb.sum()) / d.sum()), rounds=best)
            hs += [hb.sum(), hn.sum(), d.sum()]; res[fold] = r
            log(json.dumps(dict(split=split, fold=fold, **r)))
            if fold == "A->B":
                imp = pd.Series(bst.feature_importance("gain"), index=cols).sort_values(ascending=False)
                log("  top gain: " + ", ".join(f"{k} {v / imp.sum():.3f}" for k, v in imp.head(12).items()))
        res["delta"] = float((hs[1] - hs[0]) / hs[2]); tot += hs; out["splits"][str(split)] = res
        del ms
    out["pooled_delta"] = float((tot[1] - tot[0]) / tot[2]); out["minutes"] = round((time.time() - t0) / 60, 1)
    out["pass"] = bool(out["pooled_delta"] >= 0.0006 and all(v["delta"] > 0 for v in out["splits"].values()))
    json.dump(out, open(ROOT / "experiments" / f"v2_{a.name}.json", "w"), indent=1)
    log(json.dumps(out))


if __name__ == "__main__":
    main()
