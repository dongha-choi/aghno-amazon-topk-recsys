"""E031 final: E026 LightGBM recipe (6 leak-fixed training stores, 55 feats, lambdarank, seeds 0 1 2, presample 300,
rounds from the s101-label inner curve) with per-query weights = #positives (src/rerank_v14.py), full store scored.
Then blend with the E029 NN final scores (z + w z, w = 1.0) and write the submission.
  lgb     -> data/processed/scores/e031_lgbqw_final.parquet, models e031_lgbqw_final_m*.txt, summary_final_lgb.json
  submit  -> submissions/<date>_e031_<name>.csv  (--nn-scores, --w, --name)
"""
import sys, json, time, argparse, gc
from datetime import date
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.data import load_train, PROC, N_USERS
from src.split import random_split, to_gt
from src import rerank_v7 as R7, rerank_v8 as R8, rerank_v14 as R14, ranker as RK
from src.submission import write
import importlib.util
spec = importlib.util.spec_from_file_location("e029", ROOT / "experiments" / "e029_nn.py")
E29 = importlib.util.module_from_spec(spec); spec.loader.exec_module(E29)

OUT = ROOT / "experiments" / "e031"
SC, MODELS = PROC / "scores", PROC / "models"
log = R8.log
FEATS = E29.FEATS


def cmd_lgb(a):
    t0 = time.time()
    train = load_train()
    allu = np.arange(N_USERS)
    seeds = [0, 1, 2]
    ivu = R7.inner_val_users(allu, seeds)
    none = np.array([], np.int64)
    parts = []
    for k, name in enumerate(["r101", "r102", "r103", "r104", "s42", "s7"]):
        ms, mk = E29.open_split(name)
        parts.append((ms, mk, allu, ivu if k == 0 else none))
    D = R7.Data7(parts, FEATS, presample_neg=300)
    log(f"training data: {len(D.y):,} rows, {int(D.y.sum()):,} positives")
    _, val101 = random_split(train, 0.1, seed=101)
    models, R, curves = R14.train(D, allu, to_gt(val101), seeds, "lambdarank")
    del D; gc.collect()
    np.save(OUT / "curves_final_lgb.npy", np.array(curves))
    m = np.mean(curves, 0)
    log(f"final: {R} rounds (curve {m[R // RK.STEP - 1]:.5f}, max {m.max():.5f})")
    full, mk = E29.open_split("full")
    S = R8.score_all(full, mk, FEATS, allu, models)
    S.to_parquet(SC / "e031_lgbqw_final.parquet", index=False)
    R8.save_models(models, MODELS, "e031_lgbqw_final")
    g = np.mean([b.feature_importance("gain") for b in models], 0)
    imp = pd.DataFrame({"feature": FEATS, "gain": g}).sort_values("gain", ascending=False)
    imp["gain_share"] = imp.gain / imp.gain.sum(); imp.to_csv(OUT / "importance_final_lgb.csv", index=False)
    base = R8.top20_of(pd.read_parquet(SC / "e026_final.parquet")); p = R8.top20_of(S)
    res = dict(rounds=int(R), curve_at_rounds=float(m[R // RK.STEP - 1]), curve_max=float(m.max()),
               diff_vs_e026=float(np.mean([20 - len(set(p[u]) & set(base[u])) for u in p])),
               minutes=round((time.time() - t0) / 60, 1))
    json.dump(res, open(OUT / "summary_final_lgb.json", "w"), indent=1)
    log(json.dumps(res))


def zscore(S):
    g = S.groupby("user_id").score
    return ((S.score - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


def cmd_submit(a):
    train = load_train()
    L = pd.read_parquet(SC / a.lgb_scores)
    parts = [zscore(L)]
    if a.nn_scores:
        N = L[["user_id", "item_id"]].merge(pd.read_parquet(SC / a.nn_scores), on=["user_id", "item_id"], how="left")
        assert N.score.notna().all()
        parts.append(a.w * zscore(N))
    M = L[["user_id", "item_id"]].copy(); M["score"] = np.sum(parts, 0)
    preds = R8.top20_of(M)
    prev = pd.read_csv(ROOT / "submissions" / a.best_file)
    diff = float(np.mean([20 - len(set(map(int, x.split())) & set(preds[u])) for u, x in zip(prev.user_id, prev.item_id)]))
    f = ROOT / "submissions" / f"{date.today():%Y%m%d}_e031_{a.name}.csv"
    write(preds, f, train, local_r20=a.local_r20, note=a.note)
    M.to_parquet(SC / f"e031_{a.name}.parquet", index=False)
    r = dict(file=str(f.relative_to(ROOT)), lgb_scores=a.lgb_scores, nn_scores=a.nn_scores, w=a.w,
             diff_vs_best_file=diff, best_file=a.best_file)
    json.dump(r, open(OUT / f"submit_{a.name}.json", "w"), indent=1)
    log(json.dumps(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lgb", "submit"])
    ap.add_argument("--lgb-scores", default="e031_lgbqw_final.parquet")
    ap.add_argument("--nn-scores", default="e029_nn_final.parquet")
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--name", default="lgbqw_nn")
    ap.add_argument("--best-file", default="20261124_e029_lgb_nn.csv")
    ap.add_argument("--local-r20", type=float, default=float("nan"))
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    {"lgb": cmd_lgb, "submit": cmd_submit}[a.cmd](a)


if __name__ == "__main__":
    main()
