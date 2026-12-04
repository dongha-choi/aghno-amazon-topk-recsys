"""E010: feature-group check on top of the E009 ranker (one group at a time vs the E009 baseline).

Protocol (same split/halves as E009): random split seed 42, candidates/features from the E009 local store
(data/processed/cache/e009_local, 39 features, candidate set "all"). For each sampling seed s:
  train users = n_train sampled from half A (10% of them for early stopping), eval users = n_eval from half B.
  LightGBM params = E009, seed 42+s; negatives 100 per user. Baseline and variants share users -> paired deltas.
Variants (each added alone to the E009 baseline):
  +time    4 features  (src/rerank_v3.py TIME_FEATS)
  +nbsim   2 features  (NBSIM_FEATS)
  +uknn_f  UserKNN rank/z as features only (existing candidates)
  +uknn    UserKNN rank/z + UserKNN top-100 as extra candidates (new pairs get all 39 E009 features)
  +all3    time + nbsim + uknn (features and candidates)
UserKNN k is chosen from (100, 200) by standalone R@20 on the TRAIN sample users.
Delta standard error: paired over eval users (micro recall: delta = sum(dhits)/sum(den)).

Run: python experiments/e010_features.py                         (MacBook: 6,000 / 6,000 users, seeds 0 1)
     python experiments/e010_features.py --n-train 0 --n-eval 0    (0 = whole half; desktop)
     options: --seeds 0 1 2   --tag <name for the results file>
"""
import sys, json, gc, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import lightgbm as lgb
import importlib.util

from src.data import load_train, PROC, N_USERS, N_ITEMS
from src.split import random_split, to_gt
from src import rerank as RR, rerank_v2 as R2, rerank_v3 as R3, artifact as A, cf

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e010"
OUT.mkdir(exist_ok=True)
SCALE = 1.25
log = RR.log
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
CFG = json.load(open(ROOT / "experiments" / "e009" / "e009_final_config.json"))
BASE_FEATS = CFG["feats"]
E9_PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[20], learning_rate=0.05, num_leaves=63,
                 min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                 lambdarank_truncation_level=40, verbose=-1, num_threads=8)
UKNN_BIT = 1 << len(R2.SOURCES)


def sample_users(n_train, n_eval, seed):
    perm = np.random.default_rng(0).permutation(N_USERS)  # E007/E009 halves
    hA, hB = np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])
    r = np.random.default_rng(seed)
    tr = hA if n_train <= 0 or n_train >= len(hA) else np.sort(r.choice(hA, n_train, replace=False))
    ev = hB if n_eval <= 0 or n_eval >= len(hB) else np.sort(r.choice(hB, n_eval, replace=False))
    return tr, ev


def load_rows(users):
    S = R2.ColStore(CACHE / "e009_local")
    u = S.user_id.to_numpy()
    b = np.searchsorted(u, np.arange(N_USERS + 1))
    idx = np.concatenate([np.arange(b[x], b[x + 1]) for x in users])
    D = S.frame(["user_id", "item_id", "src", "label"] + BASE_FEATS, idx)
    D["src"] = D.src.astype(np.int32)
    return D


def prepare(users, fit, val, UV):
    """E009 rows for `users` + E010 features; UserKNN candidates as extra rows (flag `is_new`)."""
    t0 = time.time()
    D = load_rows(users)
    log(f"loaded E009 rows: {len(D):,} ({len(D) / len(users):.0f}/user)")
    X = cf.to_csr(fit)
    order = A.file_user_order()
    # UserKNN: choose k on the train users later; compute candidates for both k here
    res = {}
    for k in (100, 200):
        t = time.time()
        res[k] = R3.uknn_topk(X, users, k, 100)
        log(f"uknn k={k} top-100 ({time.time() - t:.0f}s)")
    log(f"prepare base done ({time.time() - t0:.0f}s)")
    return D, X, order, res


def add_new_pairs(D, users, top, fit, val, UV, order):
    have = set((D.user_id.to_numpy().astype(np.int64) * N_ITEMS + D.item_id.to_numpy()).tolist())
    uk = np.repeat(users.astype(np.int64), top.shape[1]) * N_ITEMS + top.ravel()
    new = np.array(sorted(set(uk.tolist()) - have), dtype=np.int64)
    P = pd.DataFrame({"user_id": (new // N_ITEMS).astype(np.int32), "item_id": (new % N_ITEMS).astype(np.int32)})
    log(f"uknn new pairs: {len(P):,} ({len(P) / len(users):.1f}/user)")
    P = R3.e009_features_for_new_pairs(P, fit, UV, order, SCALE)
    vk = np.unique(val.user_id.to_numpy().astype(np.int64) * N_ITEMS + val.item_id.to_numpy())
    P["label"] = np.isin(P.user_id.to_numpy().astype(np.int64) * N_ITEMS + P.item_id.to_numpy(), vk).astype(np.int8)
    P["src"] = np.int32(UKNN_BIT)
    D["is_new"] = False; P["is_new"] = True
    D = pd.concat([D, P[D.columns.intersection(P.columns)]], ignore_index=True)
    D = D.sort_values(["user_id", "item_id"], kind="stable").reset_index(drop=True)
    # mark existing pairs that UserKNN also proposes
    q = D.user_id.to_numpy().astype(np.int64) * N_ITEMS + D.item_id.to_numpy()
    m = np.isin(q, uk) & ~D.is_new.to_numpy()
    D.loc[m, "src"] = D.loc[m, "src"] | UKNN_BIT
    return D


def add_e010_features(D, fit, UV, order, X, k):
    uu = D.user_id.to_numpy(); ii = D.item_id.to_numpy()
    t = time.time()
    for c, v in R3.time_features(uu, ii, fit).items():
        D[c] = v
    log(f"time features ({time.time() - t:.0f}s)")
    t = time.time()
    for c, v in R3.nbsim_features(uu, ii, fit, order, UV[0], SCALE).items():
        D[c] = v
    log(f"nbsim features ({time.time() - t:.0f}s)")
    t = time.time()
    users = np.unique(uu)
    D["uknn_rank"], D["uknn_z"] = R3.score_features(R3.uknn_scores(X, users, k), uu, ii, users)
    log(f"uknn features k={k} ({time.time() - t:.0f}s)")
    # nb_pct is a within-user percentile: recompute on the merged candidate set (used by the +uknn variants)
    D["nb_pct_merged"] = R3.within_user_pct(uu, D.nb_cos.to_numpy())
    return D


def per_user_hits(preds, gt, users):
    h = np.array([len(set(preds.get(u, [])) & set(gt[u])) for u in users])
    d = np.array([min(len(gt[u]), 20) for u in users])
    return h, d


def run(D, feats, tr_users, ev_users, gt, seed, use_new):
    sel = np.isin(D.user_id.to_numpy(), np.concatenate([tr_users, ev_users]))
    if not use_new:
        sel &= ~D.is_new.to_numpy()
    cols = [("nb_pct_merged" if (use_new and f == "nb_pct") else f) for f in feats]
    F = D.loc[sel, cols].reset_index(drop=True); F.columns = feats  # one copy, only this seed's users
    u = D.user_id.to_numpy()[sel]; y = D.label.to_numpy()[sel]; items = D.item_id.to_numpy()[sel]
    rng = np.random.default_rng(42 + seed)
    es_users = np.sort(rng.choice(tr_users, max(1, len(tr_users) // 10), replace=False))
    fit_users = np.setdiff1d(tr_users, es_users)
    m_fit = np.isin(u, fit_users)
    idx = np.flatnonzero(m_fit)
    uu, yy = u[idx], y[idx]
    has_pos = pd.Series(yy).groupby(uu).transform("max").to_numpy() > 0
    idx, uu, yy = idx[has_pos], uu[has_pos], yy[has_pos]
    pri = rng.random(len(idx)); pri[yy == 1] = -1
    o = np.lexsort((pri, uu)); idx, uu, yy = idx[o], uu[o], yy[o]
    cc = np.arange(len(uu)) - np.searchsorted(uu, uu)
    npos = pd.Series(yy.astype(np.int64)).groupby(uu).transform("sum").to_numpy()
    tr_idx = np.sort(idx[(yy == 1) | (cc < npos + CFG["neg"])])
    es_idx = np.flatnonzero(np.isin(u, es_users))
    grp = lambda ix: np.unique(u[ix], return_counts=True)[1]
    cats = [f for f in RR.CAT_FEATS if f in feats]
    dtr = lgb.Dataset(F.iloc[tr_idx], y[tr_idx], group=grp(tr_idx), categorical_feature=cats)
    des = lgb.Dataset(F.iloc[es_idx], y[es_idx], group=grp(es_idx), categorical_feature=cats, reference=dtr)
    bst = lgb.train({**E9_PARAMS, "seed": 42 + seed}, dtr, 3000, valid_sets=[des],
                    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    ev_idx = np.flatnonzero(np.isin(u, ev_users))
    p = bst.predict(F.iloc[ev_idx], num_iteration=bst.best_iteration)
    d = pd.DataFrame({"u": u[ev_idx], "i": items[ev_idx], "p": p})
    d = d.sort_values(["u", "p"], ascending=[True, False]).groupby("u", sort=False).head(20)
    preds = d.groupby("u")["i"].apply(list).to_dict()
    ev = [x for x in ev_users if x in gt]
    h, den = per_user_hits(preds, gt, ev)
    imp = pd.Series(bst.feature_importance("gain"), index=feats)
    return h, den, bst.best_iteration, len(tr_idx), imp / imp.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-eval", type=int, default=6000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or f"tr{a.n_train or 'all'}_ev{a.n_eval or 'all'}"
    t_all = time.time()
    train = load_train()
    fit, val = random_split(train, 0.2, seed=42)
    gt = to_gt(val)
    UV = e5.ials_factors("seed42", fit)
    samples = {s: sample_users(a.n_train, a.n_eval, s) for s in a.seeds}
    users = np.unique(np.concatenate([np.concatenate(v) for v in samples.values()]))
    log(f"E010 [{tag}] seeds {a.seeds}: {len(users)} distinct users "
        f"(train {len(samples[a.seeds[0]][0])}, eval {len(samples[a.seeds[0]][1])} per seed)")
    D, X, order, uknn_top = prepare(users, fit, val, UV)

    # UserKNN k: standalone R@20 on the train users of all seeds (never the eval users)
    pos = {u: j for j, u in enumerate(users)}
    tr_all = np.unique(np.concatenate([v[0] for v in samples.values()]))
    kres = {}
    for k, top in uknn_top.items():
        h, den = per_user_hits({u: top[pos[u], :20].tolist() for u in tr_all}, gt, [u for u in tr_all if u in gt])
        kres[k] = h.sum() / den.sum()
    k_best = max(kres, key=kres.get)
    log(f"UserKNN standalone R@20 on train users: {kres} -> k={k_best}")
    top = uknn_top[k_best]
    D = add_new_pairs(D, users, top, fit, val, UV, order)
    D = add_e010_features(D, fit, UV, order, X, k_best)
    n_val = {s: sum(len(gt[u]) for u in v[1] if u in gt) for s, v in samples.items()}
    for s, (tr, ev) in samples.items():
        m_ev = np.isin(D.user_id.to_numpy(), ev)
        old = m_ev & ~D.is_new.to_numpy()
        log(f"seed {s}: eval coverage E009 cands {D.label.to_numpy()[old].sum() / n_val[s]:.4f}, "
            f"+uknn {D.label.to_numpy()[m_ev].sum() / n_val[s]:.4f}")

    variants = {
        "E009 baseline": (BASE_FEATS, False),
        "+time": (BASE_FEATS + R3.TIME_FEATS, False),
        "+nbsim": (BASE_FEATS + R3.NBSIM_FEATS, False),
        "+uknn_f (features only)": (BASE_FEATS + R3.UKNN_FEATS, False),
        "+uknn (features + candidates)": (BASE_FEATS + R3.UKNN_FEATS, True),
        "+all3": (BASE_FEATS + R3.TIME_FEATS + R3.NBSIM_FEATS + R3.UKNN_FEATS, True),
    }
    rows, imps = [], {}
    for s, (tr, ev) in samples.items():
        base_h = None
        for name, (feats, use_new) in variants.items():
            t = time.time()
            h, den, it, ntr, imp = run(D, feats, tr, ev, gt, s, use_new)
            if base_h is None:
                base_h = h
            dh = h - base_h
            row = dict(tag=tag, seed=s, variant=name, n_feats=len(feats), r20=h.sum() / den.sum(),
                       delta=dh.sum() / den.sum(), delta_se=np.sqrt(len(dh)) * dh.std() / den.sum(),
                       best_iter=it, train_rows=ntr, minutes=round((time.time() - t) / 60, 2), uknn_k=k_best)
            rows.append(row); imps[(s, name)] = imp
            log(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()},
                           ensure_ascii=False))
            gc.collect()
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"e010_results_{tag}.csv", index=False)
    S = R.groupby("variant", sort=False).agg(r20_mean=("r20", "mean"), delta_mean=("delta", "mean"),
                                              delta_se_mean=("delta_se", "mean"), best_iter=("best_iter", "mean"))
    S["deltas_per_seed"] = R.groupby("variant", sort=False).delta.apply(lambda x: " / ".join(f"{v:+.5f}" for v in x))
    S.to_csv(OUT / f"e010_summary_{tag}.csv")
    print(S.round(5).to_string())
    new_feats = R3.TIME_FEATS + R3.NBSIM_FEATS + R3.UKNN_FEATS
    I = pd.concat([imps[(s, "+all3")] for s in samples], axis=1).mean(axis=1).sort_values(ascending=False)
    I.to_csv(OUT / f"e010_importance_all3_{tag}.csv")
    print("new features in +all3 (gain share, rank of 48):")
    for f in new_feats:
        print(f"  {f:14s} {I[f]:.4f}  #{list(I.index).index(f) + 1}")
    log(f"total {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
