"""E007: LightGBM LambdaRank re-ranking (first version).

Local protocol (random split seed 42):
  candidate models trained on fit (80% of train), labels = held-out items.
  users split in half (rng seed 0): ranker-train half / ranker-valid half (R@20 reported on the valid half).
  ranker-train: users with >=1 positive candidate, all positives + NEG random negatives per user;
  10% of ranker-train users (all candidates) are used for early stopping (ndcg@20).
Submission: candidate models retrained on the full train, same ranker applied (features use scale=1.0).

Run: python experiments/e007_rerank.py            (local: candidates, coverage, rankers, ablation)
     python experiments/e007_rerank.py submit     (full train candidates + best ranker -> submission)
"""
import sys, json, gc
from datetime import date
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import lightgbm as lgb
import importlib.util

from src.data import load_train, load_test_users, PROC, N_USERS
from src.split import random_split, to_gt
from src.metrics import recall_at_k, recall_macro
from src import rerank as RR, cf, artifact as A
from src.submission import write

CACHE = PROC / "cache"
OUT_DIR = ROOT / "experiments" / "e007"
OUT_DIR.mkdir(exist_ok=True)
NEG = 100
SEED = 42
train = load_train()
order = A.file_user_order()

spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)

VARIANTS = {
    "full": dict(feats=RR.ALL_FEATS, drop_art_only=False),
    "no_artifact_feats": dict(feats=[f for f in RR.ALL_FEATS if f not in RR.ART_FEATS], drop_art_only=False),
    "no_artifact (feats + art candidates)": dict(feats=[f for f in RR.ALL_FEATS if f not in RR.ART_FEATS],
                                                 drop_art_only=True),
    "no_content_feats": dict(feats=[f for f in RR.ALL_FEATS if f not in RR.CONTENT_FEATS], drop_art_only=False),
}
PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[20], learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambdarank_truncation_level=40, verbose=-1, seed=SEED, num_threads=8)
ART_BIT = 1 << RR.SOURCES.index("art")


def top20(C, pred):
    d = pd.DataFrame({"u": C.user_id.to_numpy(), "i": C.item_id.to_numpy(), "p": pred})
    d = d.sort_values(["u", "p"], ascending=[True, False])
    d = d.groupby("u", sort=False).head(20)
    return d.groupby("u")["i"].apply(list).to_dict()


def group_sizes(C):
    return C.groupby("user_id", sort=False).size().to_numpy()


def prepare():
    """Candidates/features (cached), labels, coverage, user split. Returns dict of frames."""
    fit, val = random_split(train, 0.2, seed=SEED)
    gt = to_gt(val)
    p = CACHE / "e007_local.parquet"
    if p.exists():
        C = pd.read_parquet(p)
    else:
        UV = e5.ials_factors("seed42", fit)
        C = RR.build(fit, UV, scale=1.25, order=order)
        C.to_parquet(p)
    vk = set((val.user_id.astype(np.int64) * 100_000 + val.item_id).tolist())
    C["label"] = np.isin(C.user_id.astype(np.int64) * 100_000 + C.item_id, list(vk)).astype(np.int8)

    # ---------------- coverage
    n_val = len(val)
    cov = {"union": C.label.sum() / n_val, "pairs/user": len(C) / N_USERS}
    for b, s in enumerate(RR.SOURCES):
        m = (C.src.to_numpy() & (1 << b)) > 0
        cov[f"{s} recall"] = C.label.to_numpy()[m].sum() / n_val
        cov[f"{s} only recall"] = C.label.to_numpy()[C.src.to_numpy() == (1 << b)].sum() / n_val
    cov["cands/user p10/p50/p90"] = np.percentile(C.groupby("user_id").size(), [10, 50, 90]).tolist()
    print("coverage:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in cov.items()},
                                  ensure_ascii=False), flush=True)

    # ---------------- users split
    rng = np.random.default_rng(0)
    perm = rng.permutation(N_USERS)
    tr_users, va_users = np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])
    es_users = np.sort(rng.choice(tr_users, len(tr_users) // 10, replace=False))
    fit_users = np.setdiff1d(tr_users, es_users)
    Ctr = C[C.user_id.isin(fit_users)]
    pos_users = Ctr.groupby("user_id").label.max()
    Ctr = Ctr[Ctr.user_id.isin(pos_users[pos_users > 0].index)]
    neg = Ctr[Ctr.label == 0].groupby("user_id", group_keys=False).sample(n=NEG, random_state=SEED, replace=False)
    Ctr = pd.concat([Ctr[Ctr.label == 1], neg]).sort_values(["user_id", "item_id"])
    Ces = C[C.user_id.isin(es_users)]
    Cva = C[C.user_id.isin(va_users)]
    gt_va = {u: gt[u] for u in va_users if u in gt}
    print(f"ranker-train rows {len(Ctr):,} ({Ctr.user_id.nunique()} users), es rows {len(Ces):,}, "
          f"valid rows {len(Cva):,} ({len(va_users)} users)", flush=True)
    return dict(fit=fit, gt_va=gt_va, va_users=va_users, Ctr=Ctr, Ces=Ces, Cva=Cva, cov=cov)


def train_eval(D, feats, drop_art_only=False, params=None, cats=None):
    params = {**PARAMS, **(params or {})}
    sel = (lambda X: X[X.src != ART_BIT]) if drop_art_only else (lambda X: X)
    Dtr, Des, Dva = sel(D["Ctr"]), sel(D["Ces"]), sel(D["Cva"])
    cats = [f for f in (RR.CAT_FEATS if cats is None else cats) if f in feats]
    dtr = lgb.Dataset(Dtr[feats], Dtr.label, group=group_sizes(Dtr), categorical_feature=cats, free_raw_data=False)
    des = lgb.Dataset(Des[feats], Des.label, group=group_sizes(Des), categorical_feature=cats, reference=dtr)
    bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[des],
                    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    preds = top20(Dva, bst.predict(Dva[feats], num_iteration=bst.best_iteration))
    return bst, recall_at_k(preds, D["gt_va"]), recall_macro(preds, D["gt_va"])


def local():
    D = prepare()
    fit, gt_va, va_users, Cva, cov = D["fit"], D["gt_va"], D["va_users"], D["Cva"], D["cov"]

    # ---------------- baselines on the valid half
    rows = []
    U, V = e5.ials_factors("seed42", fit)
    base = cf.topk(e5.Fixed(U, V), cf.to_csr(fit), va_users, 40)
    b20 = {u: l[:20] for u, l in base.items()}
    rows.append(dict(model="iALS alone", r20=recall_at_k(b20, gt_va), r20_macro=recall_macro(b20, gt_va)))
    spec = importlib.util.spec_from_file_location("e5b", ROOT / "experiments" / "e005b_wide.py")
    e5b = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5b)
    Cb = e5b.candidates(fit, [20])[("dist1", 20)]
    p5b = A.insert_ranked(base, Cb, lambda u, items: U[u] @ V[items].T, 3, min_value=1.5)
    rows.append(dict(model="E005b (iALS + gap dist1 W20 thr1.5 m3)", r20=recall_at_k(p5b, gt_va),
                     r20_macro=recall_macro(p5b, gt_va)))
    del Cb; gc.collect()
    rows.append(dict(model="candidate union recall (upper bound @all)", r20=Cva.label.sum() / sum(len(v) for v in gt_va.values()),
                     r20_macro=np.nan))

    # ---------------- rankers
    imps = {}
    for name, cfg in VARIANTS.items():
        feats = cfg["feats"]
        bst, r, rm = train_eval(D, feats, cfg["drop_art_only"])
        rows.append(dict(model=f"ranker: {name}", r20=r, r20_macro=rm, best_iter=bst.best_iteration,
                         n_feats=len(feats)))
        print(f"{name:40s} R@20(valid half)={r:.5f}  iters={bst.best_iteration}", flush=True)
        bst.save_model(str(CACHE / f"e007_ranker_{name.split(' ')[0]}.txt"), num_iteration=bst.best_iteration)
        imps[name] = pd.Series(bst.feature_importance("gain"), index=feats)
        gc.collect()

    res = pd.DataFrame(rows)
    res["gain_vs_iALS"] = res.r20 - res.r20.iloc[0]
    res.to_csv(OUT_DIR / "e007_results.csv", index=False)
    print(res.to_string(index=False))
    imp = imps["full"].sort_values(ascending=False)
    imp = (imp / imp.sum()).rename("gain_share")
    imp.to_csv(OUT_DIR / "e007_importance_full.csv")
    print(imp.head(20).round(4).to_string())
    json.dump({k: (float(v) if not isinstance(v, list) else v) for k, v in cov.items()},
              open(OUT_DIR / "e007_coverage.json", "w"), ensure_ascii=False, indent=1)


def submit(variant="full"):
    feats = VARIANTS[variant]["feats"]
    bst = lgb.Booster(model_file=str(CACHE / f"e007_ranker_{variant.split(' ')[0]}.txt"))
    p = CACHE / "e007_full.parquet"
    if p.exists():
        C = pd.read_parquet(p)
    else:
        UV = e5.ials_factors("full", train)
        C = RR.build(train, UV, scale=1.0, order=order)
        C.to_parquet(p)
    pred = np.concatenate([bst.predict(C[feats].iloc[s:s + 2_000_000]) for s in range(0, len(C), 2_000_000)])
    preds = top20(C, pred)
    res = pd.read_csv(OUT_DIR / "e007_results.csv")
    local = float(res.loc[res.model == f"ranker: {variant}", "r20"].iloc[0])
    out = ROOT / "submissions" / f"{date.today():%Y%m%d}_e007_lgbrank_{variant.split(' ')[0]}.csv"
    write(preds, out, train, local_r20=local, note=f"E007 LambdaRank {variant} (local = valid half of seed 42)")
    print("wrote", out.relative_to(ROOT), "local R@20 (valid half):", local)


if __name__ == "__main__":
    if sys.argv[1:2] == ["submit"]:
        submit(sys.argv[2] if len(sys.argv) > 2 else "full")
    else:
        local()
