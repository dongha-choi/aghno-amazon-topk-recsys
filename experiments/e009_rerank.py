"""E009: re-ranking improvements over E007 (seed 42 random split, same user halves as E007).

Protocol: candidate models on fit; ranker trained on half A (minus an early-stopping subset), evaluated on half B
(= E007's valid half). Every change is evaluated and logged to experiments/e009/e009_results.csv.
Decision rules (no human in the loop, written to the report):
  1. candidate set: the variant with the highest R@20
  2. feature groups and training changes: added one at a time, kept only if R@20 improves
  3. cross-fit: the final config is also trained on B and evaluated on A -> out-of-fold R@20 over all users
  4. submission model: trained on ALL users with num_boost_round = 1.1 x mean(best_iter of A- and B-models)
Run: python experiments/e009_rerank.py           (local study)
     python experiments/e009_rerank.py submit    (full-train candidates + final model)
"""
import sys, json, gc, time
from datetime import date
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import lightgbm as lgb
import importlib.util

from src.data import load_train, load_test_users, PROC, N_USERS, N_ITEMS
from src.split import random_split, to_gt
from src.metrics import recall_at_k, recall_macro
from src import rerank as RR, rerank_v2 as R2, artifact as A
from src.submission import write

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e009"
OUT.mkdir(exist_ok=True)
RES = OUT / "e009_results.csv"
SEED = 42
train = load_train()
order = A.file_user_order()
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[20], learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambdarank_truncation_level=40, verbose=-1, seed=SEED, num_threads=8)
E007_FEATS = RR.ALL_FEATS
B = R2.BIT
BASE_OTHER = B["rp3"] | B["ease"] | B["knn"] | B["art"] | B["pop"]


def masks(src, ials_rank):
    base = (((src & B["ials"]) > 0) & (ials_rank < 200)) | ((src & BASE_OTHER) > 0)
    return {
        "base (E007)": base,
        "+iALS top500": base | ((src & B["ials"]) > 0),
        "+art W100/W200": base | ((src & (B["art100"] | B["art200"])) > 0),
        "+content": base | ((src & B["content"]) > 0),
        "all": np.ones(len(src), dtype=bool),
    }


def log_row(row):
    new = not RES.exists()
    pd.DataFrame([row]).to_csv(RES, mode="a", header=new, index=False)
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, ensure_ascii=False),
          flush=True)


class Study:
    def __init__(self):
        fit, val = random_split(train, 0.2, seed=SEED)
        self.gt = to_gt(val)
        p = CACHE / "e009_local"
        if not (p / "dup_partner.npy").exists():
            self.C = R2.build(p, fit, e5.ials_factors("seed42", fit), scale=1.25, order=order)
        else:
            self.C = R2.ColStore(p)
        C = self.C
        if not C.has("label"):
            vk = np.unique(val.user_id.to_numpy().astype(np.int64) * N_ITEMS + val.item_id.to_numpy())
            C["label"] = np.isin(C.user_id.to_numpy().astype(np.int64) * N_ITEMS + C.item_id.to_numpy(), vk).astype(
                np.int8)
        self.u = C.user_id.to_numpy().copy(); self.y = C["label"].to_numpy().copy()
        self.src = C.src.to_numpy().copy(); self.irank = C["ials_rank"].to_numpy().copy()
        self.bounds = np.searchsorted(self.u, np.arange(N_USERS + 1))
        self.n_val = len(val)
        rng = np.random.default_rng(0)  # same halves as E007
        perm = rng.permutation(N_USERS)
        self.half = {"A": np.sort(perm[: N_USERS // 2]), "B": np.sort(perm[N_USERS // 2:])}
        self.masks = masks(self.src, self.irank)

    def rows_of(self, users, mask):
        idx = np.concatenate([np.arange(self.bounds[u], self.bounds[u + 1]) for u in users])
        return idx[mask[idx]]

    def coverage(self):
        for name, m in self.masks.items():
            print(f"coverage {name:16s}: recall {self.y[m].sum() / self.n_val:.4f}  pairs/user {m.sum() / N_USERS:.1f}",
                  flush=True)
        for s in R2.SOURCES:
            m = (self.src & B[s]) > 0
            only = self.src == B[s]
            print(f"  source {s:8s}: recall {self.y[m].sum() / self.n_val:.4f}  only-this-source {self.y[only].sum() / self.n_val:.4f}")

    def run(self, tag, feats, cand="base (E007)", neg=100, es_frac=0.1, train_half="A", keep_model=False):
        t0 = time.time()
        mask = self.masks[cand]
        eval_half = "B" if train_half == "A" else "A"
        rng = np.random.default_rng(SEED)
        tr_users = self.half[train_half]
        es_users = np.sort(rng.choice(tr_users, int(len(tr_users) * es_frac), replace=False))
        fit_users = np.setdiff1d(tr_users, es_users)
        idx = self.rows_of(fit_users, mask)
        uu, yy = self.u[idx], self.y[idx]
        has_pos = pd.Series(yy).groupby(uu).transform("max").to_numpy() > 0
        idx, uu, yy = idx[has_pos], uu[has_pos], yy[has_pos]
        pri = rng.random(len(idx)); pri[yy == 1] = -1  # positives first, then random negatives
        o = np.lexsort((pri, uu)); idx, uu, yy = idx[o], uu[o], yy[o]
        cc = np.arange(len(uu)) - np.searchsorted(uu, uu)
        npos = pd.Series(yy.astype(np.int64)).groupby(uu).transform("sum").to_numpy()
        keep = (yy == 1) | (cc < npos + neg)
        tr_idx = np.sort(idx[keep])
        es_idx = self.rows_of(es_users, mask)
        cats = [f for f in RR.CAT_FEATS if f in feats]
        Xtr = self.C.frame(feats, tr_idx); Xes = self.C.frame(feats, es_idx)
        gtr = np.diff(np.searchsorted(self.u[tr_idx], np.unique(self.u[tr_idx]).tolist() + [N_USERS]))
        ges = np.diff(np.searchsorted(self.u[es_idx], np.unique(self.u[es_idx]).tolist() + [N_USERS]))
        dtr = lgb.Dataset(Xtr, self.y[tr_idx], group=gtr, categorical_feature=cats, free_raw_data=True)
        des = lgb.Dataset(Xes, self.y[es_idx], group=ges, categorical_feature=cats, reference=dtr)
        bst = lgb.train(PARAMS, dtr, 3000, valid_sets=[des],
                        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        del Xtr, Xes, dtr, des; gc.collect()
        preds = self.predict(bst, self.half[eval_half], mask, feats)
        gt = {u: self.gt[u] for u in self.half[eval_half] if u in self.gt}
        row = dict(tag=tag, cand=cand, n_feats=len(feats), neg=neg, es_frac=es_frac, train_half=train_half,
                   r20=recall_at_k(preds, gt), r20_macro=recall_macro(preds, gt), best_iter=bst.best_iteration,
                   train_rows=len(tr_idx), es_rows=len(es_idx), minutes=round((time.time() - t0) / 60, 1))
        log_row(row)
        imp = pd.Series(bst.feature_importance("gain"), index=feats)
        return row, (bst if keep_model else None), preds, imp / imp.sum()

    def predict(self, bst, users, mask, feats, chunk=3000):
        out = {}
        for s in range(0, len(users), chunk):
            idx = self.rows_of(users[s:s + chunk], mask)
            p = bst.predict(self.C.frame(feats, idx), num_iteration=bst.best_iteration)
            d = pd.DataFrame({"u": self.u[idx], "i": self.C.item_id.to_numpy()[idx], "p": p})
            d = d.sort_values(["u", "p"], ascending=[True, False]).groupby("u", sort=False).head(20)
            out.update(d.groupby("u")["i"].apply(list).to_dict())
        return out


def local(resume_train=False):
    S = Study()
    if resume_train:  # steps 0-2 already logged in e009_results.csv (crash in step 3 fixed: int8 overflow)
        res = pd.read_csv(RES)
        best_cand = "all"
        feats = list(E007_FEATS) + R2.EXTRA_VEC + R2.EXTRA_NB + R2.EXTRA_DUP
        best = float(res.loc[res.tag == "feat +dup_partner", "r20"].iloc[-1])
        print("resume: candidate set", best_cand, "| features", len(feats), "| best", best, flush=True)
        return train_steps(S, best_cand, feats, best)
    S.coverage()
    # 0. reproduce E007 inside the new pipeline
    r0, _, _, _ = S.run("E007 reproduce", E007_FEATS)
    # 1. candidates (E007 features)
    best_cand, best = "base (E007)", r0["r20"]
    for cand in ["+iALS top500", "+art W100/W200", "+content", "all"]:
        r, _, _, _ = S.run(f"cand {cand}", E007_FEATS, cand=cand)
        if r["r20"] > best:
            best_cand, best = cand, r["r20"]
    print("chosen candidate set:", best_cand, best, flush=True)
    # 2. features, cumulative, keep if improves
    feats = list(E007_FEATS)
    for name, grp in [("art c100/c200/d2/d5/conc200", R2.EXTRA_ART), ("iALS item-vector sim", R2.EXTRA_VEC),
                      ("neighbour mean vector", R2.EXTRA_NB), ("dup_partner", R2.EXTRA_DUP)]:
        r, _, _, _ = S.run(f"feat +{name}", feats + grp, cand=best_cand)
        if r["r20"] > best:
            feats, best = feats + grp, r["r20"]
    print("chosen features:", len(feats), best, flush=True)
    return train_steps(S, best_cand, feats, best)


def train_steps(S, best_cand, feats, best):
    # 3. training
    cfg = dict(neg=100, es_frac=0.1)
    for name, ch in [("ES 20%", dict(es_frac=0.2)), ("neg 200", dict(neg=200))]:
        trial = {**cfg, **ch}
        r, _, _, _ = S.run(f"train {name}", feats, cand=best_cand, **trial)
        if r["r20"] > best:
            cfg, best = trial, r["r20"]
    # final config, both halves (cross-fit) -> OOF over all users
    rA, _, pA, impA = S.run("final (train A -> eval B)", feats, cand=best_cand, train_half="A", **cfg)
    rB, _, pB, impB = S.run("final (train B -> eval A)", feats, cand=best_cand, train_half="B", **cfg)
    oof = {**pA, **pB}
    r_oof = recall_at_k(oof, S.gt)
    log_row(dict(tag="final cross-fit OOF (all users)", cand=best_cand, n_feats=len(feats), r20=r_oof,
                 r20_macro=recall_macro(oof, S.gt), best_iter=(rA["best_iter"] + rB["best_iter"]) / 2, **cfg))
    imp = ((impA + impB) / 2).sort_values(ascending=False)
    imp.to_csv(OUT / "e009_importance_final.csv")
    json.dump(dict(cand=best_cand, feats=feats, **cfg, rounds=int(round(1.1 * (rA["best_iter"] + rB["best_iter"]) / 2)),
                   r20_halfB=rA["r20"], r20_oof=r_oof), open(OUT / "e009_final_config.json", "w"), indent=1)
    print(imp.head(20).round(4).to_string())


def submit():
    cfg = json.load(open(OUT / "e009_final_config.json"))
    feats, cand = cfg["feats"], cfg["cand"]
    S = Study()  # local store: train the ALL-users model
    mask = S.masks[cand]
    rng = np.random.default_rng(SEED)
    idx = S.rows_of(np.arange(N_USERS), mask)
    uu, yy = S.u[idx], S.y[idx]
    has_pos = pd.Series(yy).groupby(uu).transform("max").to_numpy() > 0
    idx, uu, yy = idx[has_pos], uu[has_pos], yy[has_pos]
    pri = rng.random(len(idx)); pri[yy == 1] = -1
    o = np.lexsort((pri, uu)); idx, uu, yy = idx[o], uu[o], yy[o]
    cc = np.arange(len(uu)) - np.searchsorted(uu, uu)
    npos = pd.Series(yy.astype(np.int64)).groupby(uu).transform("sum").to_numpy()
    tr_idx = np.sort(idx[(yy == 1) | (cc < npos + cfg["neg"])])
    g = np.diff(np.searchsorted(S.u[tr_idx], np.unique(S.u[tr_idx]).tolist() + [N_USERS]))
    cats = [f for f in RR.CAT_FEATS if f in feats]
    dtr = lgb.Dataset(S.C.frame(feats, tr_idx), S.y[tr_idx], group=g, categorical_feature=cats)
    bst = lgb.train(PARAMS, dtr, cfg["rounds"])
    bst.save_model(str(CACHE / "e009_ranker_allusers.txt"))
    RR.log(f"all-users ranker trained: {len(tr_idx):,} rows, {cfg['rounds']} rounds")
    del dtr, S; gc.collect()
    # full-train candidates
    p = CACHE / "e009_full"
    if not (p / "dup_partner.npy").exists():
        Cf = R2.build(p, train, e5.ials_factors("full", train), scale=1.0, order=order)
    else:
        Cf = R2.ColStore(p)
    u = Cf.user_id.to_numpy(); src = Cf.src.to_numpy(); ir = Cf["ials_rank"].to_numpy()
    m = masks(src, ir)[cand]
    bounds = np.searchsorted(u, np.arange(N_USERS + 1))
    preds = {}
    for s in range(0, N_USERS, 3000):
        idx = np.arange(bounds[s], bounds[min(N_USERS, s + 3000)])
        idx = idx[m[idx]]
        pr = bst.predict(Cf.frame(feats, idx))
        d = pd.DataFrame({"u": u[idx], "i": Cf.item_id.to_numpy()[idx], "p": pr})
        d = d.sort_values(["u", "p"], ascending=[True, False]).groupby("u", sort=False).head(20)
        preds.update(d.groupby("u")["i"].apply(list).to_dict())
    out = ROOT / "submissions" / f"{date.today():%Y%m%d}_e009_lgbrank_v2.csv"
    write(preds, out, train, local_r20=cfg["r20_halfB"],
          note=f"E009 LambdaRank v2 all-users model (local = valid half B; OOF all users {cfg['r20_oof']:.5f})")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    if sys.argv[1:2] == ["submit"]:
        submit()
    else:
        local(resume_train=sys.argv[1:2] == ["resume"])
