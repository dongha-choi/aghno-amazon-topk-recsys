"""E030: LB-like local evaluation on the 0.1 splits (r101, r102) + back-test on configs with known LB.

Evaluation (per split s in {101, 102}, then summed over both splits):
  * store = cache/e017_r10s<s> (features from 90% of train, scale 1/0.9; closer to the 100% serving store than the
    80% seed-42 store). Labels = random_split(train, 0.1, seed=s) hold-out.
  * cross-fit inside the split: halves A/B (same as E023-E029), train on one half's rows of THIS store only, score
    the other half. No row of any other split store is used, so nothing built from a history that contains the
    evaluation users' hold-out pairs enters training (the store's own features use only its fit = train - hold-out).
  * evaluation rows are always in SERVING FORM: the E026 leak-fixed columns (cache/e026_fix_r10s) -- in the full
    store i_rating_number / i_average_rating / dup_partner equal the hist-based values, so this is what a model sees
    at submission time. Training rows use the config's own columns (leaky for E018 C / Cb, which were trained on
    the leaky columns).
Configs (rep 1 = model seeds 0 1 2 + presample rng 7, as E026/E027 r1):
  lgb_C    lambdarank, leaky training columns            (LB 0.08364)
  lgb_Cb   binary, leaky training columns                (LB 0.08286)
  lgb_fix  lambdarank, fixed columns = E026              (LB 0.08377)
  nn       E029 f0x5 NN (fixed columns), --qmode train|store
  blend    z(lgb_fix) + w z(nn), w = 1.0 (as submitted) = E029 (LB 0.08390)
Commands: lgb --cfg C|Cb|fix --split 101|102 ; nn --split ... [--qmode store] ; table
Old seed-42 evaluation of Cb (missing so far): old42 --cfg Cb
"""
import sys, json, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch

from src.data import load_train, PROC, N_USERS
from src.split import random_split, to_gt
from src import rerank_v5 as R5, rerank_v6 as R6, rerank_v7 as R7, rerank_v8 as R8, rerank_v12 as R12, ranker as RK
from src import nnrank as NN
from src import rerank_v14 as R14

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e030"
SC = PROC / "scores" / "e030"
log = R12.log
NN.log = log
FEATS = R6.feature_sets("e015", False)
ART_COLS = [f for f in FEATS if f not in R6.feature_sets("e015", True)]   # 15 artifact columns (art_*, nb_*, smoothed CF)
FOLDS = ["A->B", "B->A"]
CFG = {"C": ("lambdarank", True), "Cb": ("binary", True), "fix": ("lambdarank", False)}
REPS = {1: dict(seeds=[0, 1, 2], data_seed=7, nn_seed=0), 2: dict(seeds=[3, 4, 5], data_seed=8, nn_seed=1)}


def halves():
    perm = np.random.default_rng(0).permutation(N_USERS)
    return np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])


def fold_users():
    hA, hB = halves()
    return {"A->B": (hA, hB), "B->A": (hB, hA)}


PRF = False   # E035: stage-1 / pseudo-relevance-feedback columns (cache/e035_prf_r10x)
EXT = False   # E033: extended candidate stores (cache/e033_ext_r10x + e033_fix_r10x)
C4F = False  # E122 ce4 columns (cache/e122_<store>)
E115F = False  # E115 neighbour-kernel columns (cache/e115_<store>, artifact)
E108F = False  # E108 bundle columns (cache/e108_<store>)
C3F = False  # E106: + cEASE variant ce3 columns (cache/e106_c3_<store>)
UR = False   # E104: + user-side ridge columns (cache/e104_ur_<store>)
CF2 = False    # E102: + re-tuned CF columns (cache/e102_cf_<store>)
CE2 = False    # E101: + tuned collective EASE columns (cache/e101_ce_<store>)
NBT = False    # E100: + neighbour review-time columns (cache/e100_nbt_<store>)
CEASE = False  # E099: + cEASE score columns (cache/e099_cease_<store>)
SIM = False   # E063: similarity-distribution + audit-field columns (cache/e063_sim_<store>)


NOART = False  # artifact ablation: drop the artifact feature columns and the candidates proposed only by artifact sources


def set_noart():
    global NOART, FEATS
    NOART = True; FEATS = [f for f in FEATS if f not in ART_COLS]


def store(split, leaky):
    if EXT:
        from src import rerank_v11 as R11
        assert not leaky and split != 42
        _, b = R7.split_paths(split, 0.1)
        ms = R12.ExtStore(CACHE / f"e033_ext_r{split}", b, [CACHE / f"e033_fix_r{split}"])
        return ms, R11.row_mask(ms.src)
    if split == 42:
        p, b = CACHE / "e015_local_trall_evall", CACHE / "e009_local"; name = "s42"
    else:
        p, b = R7.split_paths(split, 0.1); name = f"r{split}"
    extra = ([] if leaky else [CACHE / f"e026_fix_{name}"]) + ([CACHE / f"e035_prf_{name}"] if PRF else []) \
        + ([CACHE / f"e063_sim_{name}"] if SIM else []) + ([CACHE / f"e099_cease_{name}"] if CEASE else []) + ([CACHE / f"e100_nbt_{name}"] if NBT else []) + ([CACHE / f"e101_ce_{name}"] if CE2 else []) + ([CACHE / f"e102_cf_{name}"] if CF2 else []) + ([CACHE / f"e104_ur_{name}"] if UR else []) + ([CACHE / f"e106_c3_{name}"] if C3F else []) + ([CACHE / f"e108_{name}"] if E108F else []) + ([CACHE / f"e115_{name}"] if E115F else []) + ([CACHE / f"e122_{name}"] if C4F else [])
    ms = R12.ExtStore(p, b, extra)
    return ms, R5.row_mask(ms.src, "e015", NOART)


NEST_RATIO = 1 / 9          # of the 0.1-split fit -> hist = 80% of train, nested inside the split's fit


def nest_paths(split, ver=""):
    """ver "" = E030 nested store (extra seed split+1000); "b" = E039 second nested store (extra seed split+2000)."""
    return CACHE / f"e030_n{split}{ver}", CACHE / f"e009_local_e030_n{split}{ver}", CACHE / f"e026_fix_n{split}{ver}"


def nest_split(split, ver=""):
    """hist80 = r10s<split> fit minus a further random 1/9 per user (contains NO pair of the split's hold-out);
    labels = train - hist80 (= split hold-out + the extra 1/9)."""
    train = load_train()
    fit, val = random_split(train, 0.1, seed=split)
    hist, extra = random_split(fit, NEST_RATIO, seed=split + (2000 if ver == "b" else 1000))
    return train, hist, pd.concat([val, extra], ignore_index=True)


def cmd_nest(a):
    import importlib.util
    from src import rerank_v2 as R2, rerank_v13 as R13
    spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
    e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
    train, hist, lab = nest_split(a.split, a.nest_ver)
    path, base, fixd = nest_paths(a.split, a.nest_ver)
    sc = 1.25
    log(f"nest {a.split}: hist {len(hist):,} ({len(hist) / len(train):.4f} of train), labels {len(lab):,}")
    UV = e5.ials_factors(f"e030n{a.split}{a.nest_ver}", hist)
    t = time.time()
    if not (base / "dup_partner.npy").exists():
        R2.build(base, hist, UV, sc); log(f"{base.name} built ({(time.time() - t) / 60:.1f} min)")
    if not (path / "COMPLETE").exists():
        inc = json.loads((CACHE / "e015_local_trall_evall" / "cand_decision.json").read_text())["include_clip"]
        R5.build_scope(path, hist, np.arange(N_USERS), base, UV, sc, lab, include_clip=inc)
        log(f"{path.name} built ({(time.time() - t) / 60:.1f} min)")
    ms = R5.MergedStore(path, base)
    if not (fixd / "COMPLETE").exists():
        R13.save_fixed(fixd, ms, hist, sc)
    mk = R5.row_mask(ms.src, "e015", False)
    log(f"nest {a.split}: {len(ms.user_id):,} rows, coverage {ms.label[mk].sum() / len(lab):.4f}, "
        f"{mk.sum() / N_USERS:.0f} cands/user ({(time.time() - t) / 60:.1f} min)")


def nest_store(split, leaky=False, ver=""):
    """leaky=True: the store's own item_meta-based columns (rating_number = whole-train count -> residual = nested
    label count), i.e. the form E018 C / Cb were trained on."""
    path, base, fixd = nest_paths(split, ver)
    ms = R12.ExtStore(path, base, ([] if leaky else [fixd]) + ([CACHE / f"e063_sim_n{split}{ver}"] if SIM else []) + ([CACHE / f"e099_cease_n{split}{ver}"] if CEASE else []) + ([CACHE / f"e100_nbt_n{split}{ver}"] if NBT else []) + ([CACHE / f"e101_ce_n{split}{ver}"] if CE2 else []) + ([CACHE / f"e102_cf_n{split}{ver}"] if CF2 else []) + ([CACHE / f"e104_ur_n{split}{ver}"] if UR else []) + ([CACHE / f"e106_c3_n{split}{ver}"] if C3F else []) + ([CACHE / f"e108_n{split}{ver}"] if E108F else []) + ([CACHE / f"e115_n{split}{ver}"] if E115F else []) + ([CACHE / f"e122_n{split}{ver}"] if C4F else []))
    return ms, R5.row_mask(ms.src, "e015", NOART)


def gt_of(split):
    train = load_train()
    fit, val = random_split(train, 0.2 if split == 42 else 0.1, seed=split)
    return fit, to_gt(val)


def save_hits(name, hits):
    np.savez(OUT / f"hits_{name}.npz", **{f"{f}|{k}": x for f, (h, d) in hits.items() for k, x in (("h", h), ("d", d))})


def cmd_lgb(a, old42=False):
    rep = REPS[a.rep]; obj, leaky = CFG[a.cfg]
    split = 42 if old42 else a.split
    run = f"lgb_{a.cfg}{a.tag}{'_nest' if a.nest else ''}_s{split}_r{a.rep}"; t0 = time.time()
    _, gt = gt_of(split)
    ms_ev, mk_ev = store(split, leaky if old42 else False)   # old seed-42 evaluation scored the store's own columns
    if a.nest:
        ms_tr, mk = nest_store(split, leaky); gt_tr = to_gt(nest_split(split)[2])
    else:
        ms_tr, mk = store(split, leaky); gt_tr = gt
        assert np.array_equal(mk, mk_ev)
    hits, rows = {}, []
    for fold, (tr, ev) in fold_users().items():
        t = time.time()
        ivu = R7.inner_val_users(tr, rep["seeds"])
        parts = [(ms_tr, mk, tr, ivu)]
        if a.plusnest:   # E037: + the nested 80% store rows of the same training users (no eval-user hold-out inside)
            for ver in [""] + (["b"] if a.nest2 else []):   # E039: a second nested store
                ms_n, mk_n = nest_store(split, ver=ver)
                parts.append((ms_n, mk_n, tr, np.array([], np.int64)))
        D = R7.Data7(parts, FEATS, presample_neg=a.hard_presample if a.hard else 300, seed=rep["data_seed"], hard_neg=a.hard)
        trainer = R14.train if a.qweight else R8.train
        models, R, curves = trainer(D, tr, gt_tr, rep["seeds"], obj, max_rounds=R8.MAX_ROUNDS)
        del D; gc.collect()
        S = R8.score_all(ms_ev, mk_ev, FEATS, ev, models)
        S.to_parquet(SC / f"{run}_{fold.replace('->', '')}.parquet", index=False)
        hits[fold] = RK.hits(R8.top20_of(S), gt, ev)
        rows.append(dict(run=run, fold=fold, rounds=int(R), r20=float(hits[fold][0].sum() / hits[fold][1].sum()),
                         minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
        del models, S; gc.collect()
    save_hits(run, hits)
    json.dump(dict(run=run, folds=rows, minutes=round((time.time() - t0) / 60, 1)), open(OUT / f"summary_{run}.json", "w"), indent=1)


class StorePrep(NN.Prep):
    """Rank-gauss quantiles of ALL active candidate rows of one store (not the negative-subsampled training rows)."""

    def __init__(self, ms, mk, users, sample_users=4000, seed=0):
        rng = np.random.default_rng(seed)
        u = np.sort(rng.choice(users, min(sample_users, len(users)), replace=False))
        _, _, _, X = NN.load_rows(ms, mk, FEATS, u)
        super().__init__(X, sample=len(X), seed=seed)


def cmd_nn(a):
    rep = REPS[a.rep]; split = a.split
    run = f"nn{a.tag}_{a.qmode}{'_nest' if a.nest else ''}_s{split}_r{a.rep}"; t0 = time.time()
    fit, gt = gt_of(split)
    ms_ev, mk_ev = store(split, False)
    if a.nest:
        ms, mk = nest_store(split); gt_tr = to_gt(nest_split(split)[2])
    else:
        ms, mk = ms_ev, mk_ev; gt_tr = gt
    H = np.full((N_USERS, 1), NN.N_ITEMS, np.int64)
    hits, rows = {}, []
    for fold, (tr, ev) in fold_users().items():
        t = time.time()
        rng = np.random.default_rng(500 + a.rep)
        iv = np.sort(rng.choice(tr, int(len(tr) * 0.1), replace=False)); tt = np.setdiff1d(tr, iv)
        Utr, Itr, Ytr, Xtr = NN.load_rows(ms, mk, FEATS, tt, neg=300, seed=rep["data_seed"])
        if a.plusnest:   # E037: + nested 80% store rows of the same training users, as separate queries
            for kk, ver in enumerate([""] + (["b"] if a.nest2 else [])):
                ms_n, mk_n = nest_store(split, ver=ver)
                U2, I2, Y2, X2 = NN.load_rows(ms_n, mk_n, FEATS, tt, neg=300, seed=rep["data_seed"] + 1 + kk)
                Utr = np.concatenate([Utr, U2 + (kk + 1) * N_USERS]); Itr = np.concatenate([Itr, I2])
                Ytr = np.concatenate([Ytr, Y2]); Xtr = np.concatenate([Xtr, X2]); del U2, I2, Y2, X2
        if a.qmode == "train":
            prep_tr = prep_ev = NN.Prep(Xtr, seed=rep["nn_seed"])
        else:   # store's own candidate distribution; train rows -> train-half quantiles, eval rows -> eval-half
            prep_tr = StorePrep(ms, mk, tr, seed=rep["nn_seed"])
            prep_ev = StorePrep(ms_ev, mk_ev, ev, seed=rep["nn_seed"])
        Xtr = prep_tr(Xtr)
        Uiv, Iiv, _, Xiv = NN.load_rows(ms, mk, FEATS, iv); Xiv = prep_tr(Xiv)
        nets, eps = [], []
        for k in range(5):
            net, ep, _ = NN.train(Xtr, Itr, Utr, Ytr, Xiv, Iiv, Uiv, gt_tr, iv, H, seed=rep["nn_seed"] * 100 + k,
                                  epochs=10, d_emb=0)
            nets.append(net); eps.append(ep)
        del Xtr, Itr, Utr, Ytr, Xiv; gc.collect()
        parts = []
        for s in range(0, len(ev), 3000):
            U, I, _, X = NN.load_rows(ms_ev, mk_ev, FEATS, ev[s:s + 3000]); Xp = prep_ev(X)
            parts.append(pd.DataFrame({"user_id": U.astype(np.int32), "item_id": I.astype(np.int32),
                                       "score": np.mean([NN.score(n_, Xp, I, U, H) for n_ in nets], 0)}))
            del X, Xp; gc.collect()
        S = pd.concat(parts, ignore_index=True)
        S.to_parquet(SC / f"{run}_{fold.replace('->', '')}.parquet", index=False)
        hits[fold] = RK.hits(R8.top20_of(S), gt, ev)
        rows.append(dict(run=run, fold=fold, best_epochs=eps, r20=float(hits[fold][0].sum() / hits[fold][1].sum()),
                         minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
        del nets, S; torch.cuda.empty_cache(); gc.collect()
    save_hits(run, hits)
    json.dump(dict(run=run, folds=rows, minutes=round((time.time() - t0) / 60, 1)), open(OUT / f"summary_{run}.json", "w"), indent=1)


def cmd_cat(a):
    """E036: CatBoost YetiRank (GPU) on the same V2 training rows as LightGBM (presample 300, pos + 100 neg per user
    as ranker.train_rows); best iteration on the inner-val users (NDCG@20); eval half fully scored."""
    from catboost import CatBoostRanker, Pool
    rep = REPS[a.rep]; split = a.split
    run = f"cat{a.tag}_s{split}_r{a.rep}"; t0 = time.time()
    _, gt = gt_of(split)
    ms, mk = store(split, False)
    hits, rows = {}, []
    for fold, (tr, ev) in fold_users().items():
        if a.only_fold and fold != a.only_fold:
            continue
        t = time.time()
        ivu = R7.inner_val_users(tr, rep["seeds"][:1])
        D = R7.Data7([(ms, mk, tr, ivu)], FEATS, presample_neg=300, seed=rep["data_seed"])
        rng = np.random.default_rng(42)
        it_users = np.setdiff1d(tr, ivu)
        ti = RK.train_rows(D.q, D.y, np.unique(D.q[np.isin(D.u, it_users)]), rng)
        vi = np.flatnonzero(np.isin(D.u, ivu))
        mk_pool = lambda idx: Pool(D.F.iloc[idx], D.y[idx], group_id=D.q[idx])
        model = CatBoostRanker(loss_function="YetiRank", eval_metric="NDCG:top=20", iterations=a.cat_iters,
                               learning_rate=a.cat_lr, depth=8, task_type="GPU", random_seed=rep["seeds"][0],
                               od_type="Iter", od_wait=300, use_best_model=True, verbose=500, border_count=128)
        model.fit(mk_pool(ti), eval_set=mk_pool(vi))
        best = int(model.get_best_iteration()) + 1
        del D; gc.collect()
        parts = []
        for s0 in range(0, len(ev), 3000):
            r = ms.rows_of(ev[s0:s0 + 3000]); r = r[mk[r]]
            F = R6.frame(ms, FEATS, r)
            parts.append(pd.DataFrame({"user_id": ms.user_id[r].astype(np.int32), "item_id": ms.item_id[r].astype(np.int32),
                                       "score": model.predict(F).astype(np.float32)}))
        S = pd.concat(parts, ignore_index=True)
        S.to_parquet(SC / f"{run}_{fold.replace('->', '')}.parquet", index=False)
        hits[fold] = RK.hits(R8.top20_of(S), gt, ev)
        rows.append(dict(run=run, fold=fold, best_iter=best, r20=float(hits[fold][0].sum() / hits[fold][1].sum()),
                         minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
    if not a.only_fold:
        save_hits(run, hits)
    json.dump(dict(run=run, folds=rows, minutes=round((time.time() - t0) / 60, 1)), open(OUT / f"summary_{run}.json", "w"), indent=1)


def cmd_ctx(a):
    """E032: context ranker (src/nnctx.py) on the V2 split; training sets = ALL candidates of each training user."""
    from src import nnctx as CT
    rep = REPS[a.rep]; split = a.split
    run = f"ctx{a.tag}_s{split}_r{a.rep}"; t0 = time.time()
    _, gt = gt_of(split)
    ms, mk = store(split, False)
    hits, rows = {}, []
    for fold, (tr, ev) in fold_users().items():
        if a.only_fold and fold != a.only_fold:
            continue
        t = time.time()
        rng = np.random.default_rng(500 + a.rep)
        iv = np.sort(rng.choice(tr, int(len(tr) * 0.1), replace=False)); tt = np.setdiff1d(tr, iv)
        Utr, _, Ytr, Xtr = NN.load_rows(ms, mk, FEATS, tt)
        prep = NN.Prep(Xtr, seed=rep["nn_seed"]); Xtr = prep(Xtr)
        Uiv, Iiv, _, Xiv = NN.load_rows(ms, mk, FEATS, iv); Xiv = prep(Xiv)
        log(f"[{run} {fold}] train rows {len(Ytr):,} ({int(Ytr.sum()):,} pos) ({time.time() - t:.0f}s)")
        nets, eps = [], []
        for k in range(a.n_models):
            net, ep, _ = CT.train(Xtr, Utr, Ytr, Xiv, Iiv, Uiv, gt, iv, seed=rep["nn_seed"] * 100 + k, epochs=a.epochs,
                                  log=log)
            nets.append(net); eps.append(ep)
        del Xtr, Utr, Ytr, Xiv; gc.collect()
        parts = []
        for s0 in range(0, len(ev), 3000):
            U, I, _, X = NN.load_rows(ms, mk, FEATS, ev[s0:s0 + 3000]); Xp = prep(X)
            parts.append(pd.DataFrame({"user_id": U.astype(np.int32), "item_id": I.astype(np.int32),
                                       "score": np.mean([CT.score(n_, Xp, U) for n_ in nets], 0)}))
            del X, Xp; gc.collect()
        S = pd.concat(parts, ignore_index=True)
        S.to_parquet(SC / f"{run}_{fold.replace('->', '')}.parquet", index=False)
        hits[fold] = RK.hits(R8.top20_of(S), gt, ev)
        rows.append(dict(run=run, fold=fold, best_epochs=eps, r20=float(hits[fold][0].sum() / hits[fold][1].sum()),
                         minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
        del nets, S; torch.cuda.empty_cache(); gc.collect()
    if not a.only_fold:
        save_hits(run, hits)
    json.dump(dict(run=run, folds=rows, minutes=round((time.time() - t0) / 60, 1)), open(OUT / f"summary_{run}.json", "w"), indent=1)


def zscore(S):
    g = S.groupby("user_id").score
    return ((S.score - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


def blend(lgb_run, nn_run, w, split, name):
    _, gt = gt_of(split)
    hits = {}
    for f, (tr, ev) in fold_users().items():
        k = f.replace("->", "")
        L = pd.read_parquet(SC / f"{lgb_run}_{k}.parquet"); N = pd.read_parquet(SC / f"{nn_run}_{k}.parquet")
        N = L[["user_id", "item_id"]].merge(N, on=["user_id", "item_id"], how="left"); assert N.score.notna().all()
        s = zscore(L) + w * zscore(N)
        hits[f] = RK.hits(RK.top20(L.user_id.to_numpy(), L.item_id.to_numpy(), s), gt, ev)
    save_hits(name, hits)
    return hits


def load_hits(name):
    z = np.load(OUT / f"hits_{name}.npz")
    return np.concatenate([z[f"{f}|h"] for f in FOLDS]), np.concatenate([z[f"{f}|d"] for f in FOLDS])


def pooled(runs):
    H = [load_hits(r) for r in runs]
    return np.concatenate([x[0] for x in H]), np.concatenate([x[1] for x in H]), \
        [float(x[0].sum() / x[1].sum()) for x in H]


def old42_hits():
    """Old seed-42 evaluation (rep 1, eval rows with the store's own columns) of the same configs."""
    E = ROOT / "experiments"
    out = {"C": E / "e025/hits_base_r1.npz", "fix": E / "e027/hits_base_r1.npz", "Cb": OUT / "hits_lgb_Cb_s42_r1.npz"}
    z = {k: np.load(v) for k, v in out.items() if v.exists()}
    res = {k: (np.concatenate([x[f"{f}|h"] for f in FOLDS]), np.concatenate([x[f"{f}|d"] for f in FOLDS])) for k, x in z.items()}
    _, gt = gt_of(42)
    sc = PROC / "scores" / "e029"
    hits = {}
    for f, (tr, ev) in fold_users().items():
        k = f.replace("->", "")
        L = pd.read_parquet(sc / f"lgb_r1_{k}.parquet"); N = pd.read_parquet(sc / f"nn_f0x5_r1_{k}.parquet")
        N = L[["user_id", "item_id"]].merge(N, on=["user_id", "item_id"], how="left")
        hits[f] = RK.hits(RK.top20(L.user_id.to_numpy(), L.item_id.to_numpy(), zscore(L) + zscore(N)), gt, ev)
    res["E029"] = (np.concatenate([hits[f][0] for f in FOLDS]), np.concatenate([hits[f][1] for f in FOLDS]))
    return res


def cmd_table(a):
    """Known-LB configs on: old seed-42 evaluation, V2 (train & eval inside each 0.1 split), V3 (train on the nested
    80% store, eval on the 0.1 split store). Both splits pooled. Deltas vs the E026 config (fix) of the same eval."""
    LB = {"C": 0.08364, "Cb": 0.08286, "fix": 0.08377, "E029": 0.08390}
    rows = []

    def add(ev_name, cfg, h, d, per=None):
        rows.append(dict(eval=ev_name, config=cfg, r20=float(h.sum() / d.sum()), h=h, d=d,
                         **({"s101": per[0], "s102": per[1]} if per and len(per) == 2 else {})))

    for k, (h, d) in old42_hits().items():
        add("old_s42", k, h, d)
    for sfx, ev_name in (("", "V2"), ("_nest", "V3")):
        for c in ("C", "Cb", "fix"):
            runs = [f"lgb_{c}{sfx}_s{s}_r1" for s in (101, 102)]
            if all((OUT / f"hits_{r}.npz").exists() for r in runs):
                add(ev_name, c, *pooled(runs)[:2], pooled(runs)[2])
        for qm in ("train", "store"):
            nn_runs = [f"nn_{qm}{sfx}_s{s}_r1" for s in (101, 102)]
            if not all((OUT / f"hits_{r}.npz").exists() for r in nn_runs):
                continue
            add(ev_name, f"nn_{qm}", *pooled(nn_runs)[:2], pooled(nn_runs)[2])
            br = []
            for s in (101, 102):
                if (OUT / f"hits_lgb_fix{sfx}_s{s}_r1.npz").exists():
                    name = f"blend_{qm}{sfx}_s{s}_r1"
                    if not (OUT / f"hits_{name}.npz").exists():
                        blend(f"lgb_fix{sfx}_s{s}_r1", f"nn_{qm}{sfx}_s{s}_r1", 1.0, s, name)
                    br.append(name)
            if len(br) == 2:
                add(ev_name, "E029" if qm == "train" else "E029_storeq", *pooled(br)[:2], pooled(br)[2])
    T = pd.DataFrame(rows)
    out = []
    for ev_name, G in T.groupby("eval", sort=False):
        if "fix" not in set(G.config):
            continue
        b = G.set_index("config").loc["fix"]
        for r in G.itertuples():
            dh = r.h - b.h
            out.append(dict(eval=ev_name, config=r.config, r20=r.r20, s101=getattr(r, "s101", np.nan), s102=getattr(r, "s102", np.nan),
                            delta_vs_fix=float(dh.sum() / b.d.sum()), se=float(np.sqrt(len(dh)) * dh.std() / b.d.sum()),
                            LB=LB.get(r.config, np.nan), LB_delta=LB.get(r.config, np.nan) - LB["fix"]))
    T = pd.DataFrame(out)
    T.to_csv(OUT / "table.csv", index=False)
    pd.set_option("display.width", 200)
    log("\n" + T.round(5).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lgb", "nn", "old42", "table", "nest", "ctx", "cat"])
    ap.add_argument("--cat-iters", type=int, default=3000)
    ap.add_argument("--cat-lr", type=float, default=0.08)
    ap.add_argument("--n-models", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--only-fold", default="")
    ap.add_argument("--cfg", choices=list(CFG), default="fix")
    ap.add_argument("--split", type=int, default=101)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--qmode", choices=["train", "store"], default="train")
    ap.add_argument("--tag", default="")
    ap.add_argument("--nest", action="store_true")
    ap.add_argument("--qweight", action="store_true", help="E031: LGB query weight = #positives")
    ap.add_argument("--posw", action="store_true", help="E031: NN loss weights every positive equally")
    ap.add_argument("--ext", action="store_true", help="E033: extended candidate stores")
    ap.add_argument("--drop-feats", default="", help="E119: json list of feature columns to drop")
    ap.add_argument("--ff", type=float, default=0.0, help="E111: LGB feature_fraction override (0 = ranker.PARAMS)")
    ap.add_argument("--c4", action="store_true", help="E122: ce4 columns")
    ap.add_argument("--e115", action="store_true", help="E115: + neighbour-kernel columns (artifact)")
    ap.add_argument("--e108", action="store_true", help="E108: + second bundle columns")
    ap.add_argument("--c3", action="store_true", help="E106: + cEASE variant ce3 columns")
    ap.add_argument("--ur", action="store_true", help="E104: + user-side ridge columns")
    ap.add_argument("--cf2", action="store_true", help="E102: + re-tuned CF columns")
    ap.add_argument("--ce2", action="store_true", help="E101: + tuned collective EASE columns")
    ap.add_argument("--nbt", action="store_true", help="E100: + neighbour review-time columns (artifact)")
    ap.add_argument("--cease", action="store_true", help="E099: + cEASE score columns")
    ap.add_argument("--no-artifact", action="store_true", help="artifact ablation: no artifact columns / artifact-only candidates (run name + noart)")
    ap.add_argument("--prf", action="store_true", help="E035: stage-2 with stage-1 / PRF columns")
    ap.add_argument("--plusnest", action="store_true", help="E037: add nested 80%% store rows to LGB training")
    ap.add_argument("--hard", type=int, default=0, help="E046: hard negatives (lowest min CF rank) per user")
    ap.add_argument("--hard-presample", type=int, default=100, help="E046: total negatives per user with --hard")
    ap.add_argument("--nest2", action="store_true", help="E039: with --plusnest, also the second nested store (b)")
    ap.add_argument("--nest-ver", default="", help="nest command: '' or 'b'")
    ap.add_argument("--sim", action="store_true", help="E063: + similarity-distribution / audit-field columns")
    a = ap.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True); SC.mkdir(parents=True, exist_ok=True)
    NN.POS_WEIGHT = a.posw
    global EXT, PRF, FEATS, SIM
    EXT = a.ext
    if a.sim:
        from e063_simfeat import SIM_FEATS
        SIM = True
        FEATS = FEATS + SIM_FEATS
    if a.cease:
        from e099_cease import CEASE_FEATS
        global CEASE
        CEASE = True; FEATS = FEATS + CEASE_FEATS; a.tag += "cease"
    if a.nbt:
        from e100_nbtime import NBT_FEATS
        global NBT
        NBT = True; FEATS = FEATS + NBT_FEATS; a.tag += "nbt"
    if a.ce2:
        from e101_feats import CE_FEATS
        global CE2
        CE2 = True; FEATS = FEATS + CE_FEATS; a.tag += "ce2"
    if a.cf2:
        from e102_feats import FEATS_CF
        global CF2
        CF2 = True; FEATS = FEATS + FEATS_CF; a.tag += "cf2"
    if a.ur:
        from e104_feats import UR_FEATS
        global UR
        UR = True; FEATS = FEATS + UR_FEATS; a.tag += "ur"
    if a.c3:
        from e106_feats import C3_FEATS
        global C3F
        C3F = True; FEATS = FEATS + C3_FEATS; a.tag += "c3"
    if a.e108:
        from e108_feats import E108_FEATS
        global E108F
        E108F = True; FEATS = FEATS + E108_FEATS; a.tag += "e108"
    if a.drop_feats:
        dr = set(json.load(open(a.drop_feats))); assert dr <= set(FEATS), dr - set(FEATS)
        FEATS = [f for f in FEATS if f not in dr]; a.tag += f"drop{len(dr)}"
    if a.ff:
        RK.PARAMS["feature_fraction"] = a.ff; a.tag += f"ff{int(a.ff * 100)}"
    if a.c4:
        global C4F
        C4F = True; FEATS = FEATS + ["c4_z", "c4_pct", "c4_max"]; a.tag += "c4"
    if a.e115:
        from e115_feats import E115_FEATS
        assert not a.no_artifact
        global E115F
        E115F = True; FEATS = FEATS + E115_FEATS; a.tag += "e115"
    if a.no_artifact and a.e108:
        FEATS = [f for f in FEATS if f not in ("s3_z", "s3_pct", "n3_z", "n3_max")]   # E108 artifact columns
    if a.no_artifact and a.ur:
        FEATS = [f for f in FEATS if f not in ("ur_z", "ur_pct")]   # E104 artifact columns
    if a.no_artifact and a.ce2:
        FEATS = [f for f in FEATS if f not in ("sc_z", "sc_pct")]   # E101 artifact-profile columns
    if a.no_artifact:
        assert not a.nbt
        set_noart(); a.tag += "noart"
    if a.prf:
        PRF = True
        FEATS = FEATS + ["s1_z", "s1_rank", "prf_ials_mean", "prf_ials_max", "prf_bge_mean", "prf_bge_max",
                         "prf_co_sum", "prf_co_max"]
    if a.cmd == "lgb":
        cmd_lgb(a)
    elif a.cmd == "old42":
        cmd_lgb(a, old42=True)
    elif a.cmd == "nest":
        cmd_nest(a)
    elif a.cmd == "cat":
        cmd_cat(a)
    elif a.cmd == "ctx":
        cmd_ctx(a)
    elif a.cmd == "nn":
        cmd_nn(a)
    else:
        cmd_table(a)


if __name__ == "__main__":
    main()
