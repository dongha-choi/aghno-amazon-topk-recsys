"""E029: GPU neural listwise ranker (src/nnrank.py) + blend with the LightGBM ranker, judged on the leak-free seed-42
cross-fit OOF (same store / candidates / 55 features / halves as E026-E027 base).

Commands
  lgb --rep 1|2      E027 base config retrained, eval scores saved (hits must equal E027 base_r{rep} hits)
  nn  --rep 1|2      NN per fold: train on the train half minus 10% inner-val users (pos + 300 neg per user),
                     epochs chosen on inner-val R@20, eval half fully scored -> scores + hits
  blend              per-user z(lgb) + w * z(nn); w chosen on the OTHER fold's eval users (cross-fold, no reuse);
                     reps averaged; delta vs lgb alone (= E027 base); pass = >= +0.0006 and both folds > 0
  --n N              smoke (N users per half)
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

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e029"
SC = PROC / "scores" / "e029"
log = R12.log
NN.log = log
THRESH = 0.0006
REPS = {1: dict(seeds=[0, 1, 2], data_seed=7, nn_seed=0), 2: dict(seeds=[3, 4, 5], data_seed=8, nn_seed=1)}
FEATS = R6.feature_sets("e015", False)
WGRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5]
N_SUB = 0
NOART = False
FOLDS = ["A->B", "B->A"]


def open_s42():
    ms = R12.ExtStore(CACHE / "e015_local_trall_evall", CACHE / "e009_local", [CACHE / "e026_fix_s42"])
    return ms, R5.row_mask(ms.src, "e015", NOART)


def halves():
    perm = np.random.default_rng(0).permutation(N_USERS)
    hA, hB = np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])
    if N_SUB:
        hA, hB = hA[:N_SUB], hB[:N_SUB]
    return hA, hB


def fold_users():
    hA, hB = halves()
    return {"A->B": (hA, hB), "B->A": (hB, hA)}


def split42():
    train = load_train()
    fit, val = random_split(train, 0.2, seed=42)
    return fit, to_gt(val)


def save_hits(name, hits):
    np.savez(OUT / f"hits_{name}.npz", **{f"{f}|{k}": x for f, (h, d) in hits.items() for k, x in (("h", h), ("d", d))})


def cmd_lgb(a):
    rep = REPS[a.rep]; run = f"lgb{a.lgb_tag}_r{a.rep}"; t0 = time.time()
    _, gt = split42()
    ms, mk = open_s42()
    hits = {}
    for fold, (tr, ev) in fold_users().items():
        ivu = R7.inner_val_users(tr, rep["seeds"])
        D = R7.Data7([(ms, mk, tr, ivu)], FEATS, presample_neg=300, seed=rep["data_seed"])
        models, R, _ = R8.train(D, tr, gt, rep["seeds"], "lambdarank", max_rounds=R8.MAX_ROUNDS)
        del D; gc.collect()
        S = R8.score_all(ms, mk, FEATS, ev, models)
        S.to_parquet(SC / f"{run}_{fold.replace('->', '')}.parquet", index=False)
        hits[fold] = RK.hits(R8.top20_of(S), gt, ev)
        log(f"[{run} {fold}] rounds {R} R@20 {hits[fold][0].sum() / hits[fold][1].sum():.5f}")
        del models, S; gc.collect()
    save_hits(run, hits)
    ref = ROOT / "experiments/e027" / f"hits_base_r{a.rep}.npz"
    if ref.exists() and not N_SUB and not NOART:
        z = np.load(ref)
        same = {f: bool(np.array_equal(z[f"{f}|h"], hits[f][0])) for f in FOLDS}
        log(f"hits identical to E027 base_r{a.rep}: {same}")
        json.dump(dict(run=run, identical_to_e027=same, minutes=round((time.time() - t0) / 60, 1)),
                  open(OUT / f"summary_{run}.json", "w"), indent=1)


def cmd_nn(a):
    rep = REPS[a.rep]; run = f"nn{a.tag}_r{a.rep}"; t0 = time.time()
    fit, gt = split42()
    ms, mk = open_s42()
    H = NN.hist_lists(fit, np.arange(N_USERS))
    hits, rows = {}, []
    for fold, (tr, ev) in fold_users().items():
        t = time.time()
        rng = np.random.default_rng(500 + a.rep)
        iv = np.sort(rng.choice(tr, int(len(tr) * 0.1), replace=False)); tt = np.setdiff1d(tr, iv)
        Utr, Itr, Ytr, Xtr = NN.load_rows(ms, mk, FEATS, tt, neg=300, seed=rep["data_seed"])
        prep = NN.Prep(Xtr, seed=rep["nn_seed"]); Xtr = prep(Xtr)
        Uiv, Iiv, _, Xiv = NN.load_rows(ms, mk, FEATS, iv); Xiv = prep(Xiv)
        log(f"[{run} {fold}] train rows {len(Ytr):,} ({int(Ytr.sum()):,} pos, {Xtr.shape[1]} inputs), "
            f"inner-val rows {len(Uiv):,} ({time.time() - t:.0f}s)")
        nets, eps, curves = [], [], []
        for k in range(a.n_models):
            net, ep, curve = NN.train(Xtr, Itr, Utr, Ytr, Xiv, Iiv, Uiv, gt, iv, H, seed=rep["nn_seed"] * 100 + k,
                                      epochs=a.epochs, lr=a.lr, d_emb=a.d_emb, hidden=a.hidden, drop=a.drop,
                                      emb_lr_mult=a.emb_lr_mult, emb_wd=a.emb_wd, emb_drop=a.emb_drop)
            nets.append(net); eps.append(ep); curves.append(curve)
        Siv = np.mean([NN.score(n_, Xiv, Iiv, Uiv, H) for n_ in nets], 0)
        iv_ens = float(NN.r20(Uiv, Iiv, Siv, gt, iv))
        log(f"[{run} {fold}] inner-val R@20 of the {len(nets)}-net mean: {iv_ens:.5f}")
        del Xtr, Itr, Utr, Ytr, Xiv; gc.collect()
        parts = []
        for s in range(0, len(ev), 3000):
            U, I, _, X = NN.load_rows(ms, mk, FEATS, ev[s:s + 3000])
            parts.append(pd.DataFrame({"user_id": U.astype(np.int32), "item_id": I.astype(np.int32),
                                       "score": np.mean([NN.score(n_, Xp, I, U, H) for n_ in nets], 0)
                                       if (Xp := prep(X)) is not None else None}))
            del X; gc.collect()
        S = pd.concat(parts, ignore_index=True)
        if not N_SUB:
            S.to_parquet(SC / f"{run}_{fold.replace('->', '')}.parquet", index=False)
        hits[fold] = RK.hits(R8.top20_of(S), gt, ev)
        rows.append(dict(run=run, fold=fold, best_epoch=eps, inner_val_ens=iv_ens,
                         curve=[[round(c, 5) for c in cv] for cv in curves],
                         r20=float(hits[fold][0].sum() / hits[fold][1].sum()), minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
        del nets, S; torch.cuda.empty_cache(); gc.collect()
    save_hits(run, hits)
    H_ = np.concatenate([hits[f][0] for f in hits]); D_ = np.concatenate([hits[f][1] for f in hits])
    res = dict(run=run, oof=float(H_.sum() / D_.sum()), folds=rows, args=vars(a), minutes=round((time.time() - t0) / 60, 1))
    json.dump(res, open(OUT / f"summary_{run}.json", "w"), indent=1)
    log(f"OOF {run}: {res['oof']:.5f}")


def open_split(name):
    """E026 leak-fixed stores (same as experiments/e027_full.py open_store(name, 'base'))."""
    if name == "s42":
        p, b = CACHE / "e015_local_trall_evall", CACHE / "e009_local"
    elif name == "s7":
        p, b = CACHE / "e016_s7", CACHE / "e009_local_s7"
    elif name.startswith("r1"):
        p, b = R7.split_paths(int(name[1:]), 0.1)
    else:
        p, b = CACHE / "e015_full", CACHE / "e009_full"
    ms = R12.ExtStore(p, b, [CACHE / f"e026_fix_{name}"])
    return ms, R5.row_mask(ms.src, "e015", False)


def store_prep(ms, mk, users, sample_users=4000, seed=0):
    """E030: rank-gauss quantiles from all active candidate rows of one store (sample of users)."""
    u = np.sort(np.random.default_rng(seed).choice(users, min(sample_users, len(users)), replace=False))
    _, _, _, X = NN.load_rows(ms, mk, FEATS, u)
    return NN.Prep(X, sample=len(X), seed=seed)


def cmd_final(a):
    """NN on the E026/E018 C training set (0.1 splits 101-104 + 0.2 splits 42, 7; all users minus 10% inner-val
    users, `--neg` negatives per user and store), epochs chosen on inner-val users scored on the r101 store
    (r101 labels, as the LightGBM round curve), full store scored -> blend with E026 final LightGBM scores."""
    t0 = time.time()
    train = load_train()
    allu = np.arange(N_USERS) if not N_SUB else np.unique(np.concatenate(halves()))
    rng = np.random.default_rng(900)
    iv = np.sort(rng.choice(allu, int(len(allu) * 0.1), replace=False)); tt = np.setdiff1d(allu, iv)
    H = np.full((N_USERS, 1), NN.N_ITEMS, np.int64)
    parts = []
    for k, name in enumerate(["r101", "r102", "r103", "r104", "s42", "s7"]):
        ms, mk = open_split(name)
        U, I, Y, X = NN.load_rows(ms, mk, FEATS, tt, neg=a.neg, seed=k)
        if a.qmode == "store":   # E030: rank-gauss with this store's own all-candidate quantiles
            sp = store_prep(ms, mk, allu)
            X = np.concatenate([sp(X[s:s + 2_000_000], np.float16) for s in range(0, len(X), 2_000_000)])
        parts.append((U + k * N_USERS, I, Y, X.astype(np.float16)))
        log(f"  {name}: {len(Y):,} rows, {int(Y.sum()):,} pos")
        if k == 0:
            Uiv, Iiv, _, Xiv = NN.load_rows(ms, mk, FEATS, iv)
            if a.qmode == "store":
                Xiv = sp(Xiv)
        del ms; gc.collect()
    Utr = np.concatenate([p[0] for p in parts]); Itr = np.concatenate([p[1] for p in parts])
    Ytr = np.concatenate([p[2] for p in parts]); Xraw = np.concatenate([p[3] for p in parts]); del parts; gc.collect()
    if a.qmode == "store":
        Xtr = Xraw
    else:
        prep = NN.Prep(Xraw.astype(np.float32)[np.random.default_rng(0).choice(len(Xraw), 3_000_000, replace=False)]
                       if len(Xraw) > 3_000_000 else Xraw.astype(np.float32))
        Xtr = np.concatenate([prep(Xraw[s:s + 2_000_000].astype(np.float32), np.float16) for s in range(0, len(Xraw), 2_000_000)])
        Xiv = prep(Xiv)
    del Xraw; gc.collect()
    _, val101 = random_split(train, 0.1, seed=101); gt101 = to_gt(val101)
    log(f"training rows {len(Ytr):,} ({int(Ytr.sum()):,} pos), inputs {Xtr.shape[1]}, inner-val rows {len(Uiv):,}")
    nets, eps, curves = [], [], []
    for k in range(a.n_models):
        net, ep, curve = NN.train(Xtr, Itr, Utr, Ytr, Xiv, Iiv, Uiv, gt101, iv, H, seed=k, epochs=a.epochs, lr=a.lr,
                                  d_emb=0, hidden=a.hidden, drop=a.drop)
        nets.append(net); eps.append(ep); curves.append(curve)
    Siv = np.mean([NN.score(n_, Xiv, Iiv, Uiv, H) for n_ in nets], 0)
    iv_ens = float(NN.r20(Uiv, Iiv, Siv, gt101, iv))
    log(f"inner-val (r101 labels) R@20 of the {len(nets)}-net mean: {iv_ens:.5f}; best epochs {eps}")
    del Xtr, Itr, Utr, Ytr; gc.collect()
    full, mk = open_split("full")
    if a.qmode == "store":
        prep = store_prep(full, mk, allu)
    out = []
    for s in range(0, len(allu), 3000):
        U, I, _, X = NN.load_rows(full, mk, FEATS, allu[s:s + 3000]); Xp = prep(X)
        out.append(pd.DataFrame({"user_id": U.astype(np.int32), "item_id": I.astype(np.int32),
                                 "score": np.mean([NN.score(n_, Xp, I, U, H) for n_ in nets], 0)}))
        del X, Xp; gc.collect()
    S = pd.concat(out, ignore_index=True)
    res = dict(n_models=a.n_models, epochs=a.epochs, neg=a.neg, best_epochs=eps, inner_val_ens=iv_ens,
               curves=[[round(c, 5) for c in cv] for cv in curves])
    if N_SUB:
        log(f"smoke: {S.user_id.nunique()} users scored"); return
    tag = "" if a.qmode == "train" else "_storeq"
    S.to_parquet(PROC / "scores" / f"e029_nn_final{tag}.parquet", index=False)
    for k, n_ in enumerate(nets):
        torch.save(n_.state_dict(), PROC / "models" / f"e029_nn_final{tag}_m{k}.pt")
    import pickle; pickle.dump(prep, open(PROC / "models" / f"e029_nn_final{tag}_prep.pkl", "wb"))
    json.dump(res, open(OUT / f"summary_final_nn{tag}.json", "w"), indent=1)
    log(f"NN final done ({(time.time() - t0) / 60:.0f} min)")


def cmd_submit(a):
    """Blend E026 final LightGBM scores with the NN final scores (z per user, weight from the OOF compare)."""
    from datetime import date
    from src.submission import write
    train = load_train()
    cmp = json.load(open(OUT / f"compare{a.tag}.json"))
    w = a.w if a.w is not None else float(np.mean([v for r in cmp["per_rep"].values() for v in r["chosen_w"].values()]))
    L = pd.read_parquet(PROC / "scores" / a.lgb_scores)
    N = pd.read_parquet(PROC / "scores" / a.nn_scores)
    M = L.merge(N, on=["user_id", "item_id"], how="left", suffixes=("_l", "_n"))
    assert M.score_n.notna().all() and len(M) == len(L)
    zl = zscore(M.rename(columns={"score_l": "score"})); zn = zscore(M.rename(columns={"score_n": "score"}))
    M["score"] = zl + w * zn
    M[["user_id", "item_id", "score"]].to_parquet(PROC / "scores" / f"e029_blend_{a.name}.parquet", index=False)
    preds = R8.top20_of(M)
    base = R8.top20_of(L); nnp = R8.top20_of(N)
    diff = float(np.mean([20 - len(set(preds[u]) & set(base[u])) for u in preds]))
    diff_nn = float(np.mean([20 - len(set(nnp[u]) & set(base[u])) for u in preds]))
    f = ROOT / "submissions" / f"{date.today():%Y%m%d}_e029_{a.name}.csv"
    b = cmp[f"blend{a.tag}"]
    note = a.note or f"E029 {a.name}: {a.lgb_scores} z + {w:.2f} * NN z; OOF {b['base']:.5f} -> {b['new']:.5f}"
    write(preds, f, train, local_r20=a.local_r20 if a.local_r20 is not None else b["new"], note=note)
    prev = pd.read_csv(ROOT / "submissions" / "20261124_e029_lgb_nn.csv") if (ROOT / "submissions" / "20261124_e029_lgb_nn.csv").exists() else None
    diff_e029 = float(np.mean([20 - len(set(map(int, x.split())) & set(preds[u])) for u, x in zip(prev.user_id, prev.item_id)])) if prev is not None else None
    r = dict(file=str(f.relative_to(ROOT)), w=w, lgb_scores=a.lgb_scores, nn_scores=a.nn_scores, diff_vs_lgb=diff,
             nn_alone_diff_vs_lgb=diff_nn, diff_vs_e029_file=diff_e029)
    json.dump(r, open(OUT / f"submit_{a.name}.json", "w"), indent=1)
    log(json.dumps(r))


def zscore(S):
    g = S.groupby("user_id").score
    return ((S.score - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


def blend_hits(L, N, w, gt, ev):
    s = L.z.to_numpy() + w * N.z.to_numpy()
    return RK.hits(RK.top20(L.user_id.to_numpy(), L.item_id.to_numpy(), s), gt, ev)


def cmd_blend(a):
    _, gt = split42()
    fu = fold_users()
    out = {}
    for r in (1, 2):
        if not all((SC / f"{k}_r{r}_{f.replace('->', '')}.parquet").exists() for k in (f"lgb{a.lgb_tag}", f"nn{a.tag}") for f in FOLDS):
            continue
        per_w = {}
        data = {}
        for f in FOLDS:
            L = pd.read_parquet(SC / f"lgb{a.lgb_tag}_r{r}_{f.replace('->', '')}.parquet")
            N = pd.read_parquet(SC / f"nn{a.tag}_r{r}_{f.replace('->', '')}.parquet")
            N = L[["user_id", "item_id"]].merge(N, on=["user_id", "item_id"], how="left")
            assert N.score.notna().all()
            L["z"] = zscore(L); N["z"] = zscore(N)
            data[f] = (L, N)
            ev = fu[f][1]
            per_w[f] = {w: blend_hits(L, N, w, gt, ev) for w in WGRID}
        curve = {f: {w: float(h.sum() / d.sum()) for w, (h, d) in per_w[f].items()} for f in FOLDS}
        chosen = {f: max(WGRID, key=lambda w: curve[[g for g in FOLDS if g != f][0]][w]) for f in FOLDS}
        hits = {f: per_w[f][chosen[f]] for f in FOLDS}
        save_hits(f"blend{a.tag}_r{r}", hits)
        out[r] = dict(curve=curve, chosen_w=chosen)
        log(f"rep {r}: chosen w {chosen}\n{pd.DataFrame(curve).to_string()}")
    reps = sorted(out)
    res = dict(reps=reps, per_rep=out)
    for name in (f"blend{a.tag}", f"nn{a.tag}"):
        zb = [np.load(OUT / f"hits_lgb{a.lgb_tag}_r{r}.npz") for r in reps]; zn = [np.load(OUT / f"hits_{name}_r{r}.npz") for r in reps]
        d = {f: zb[0][f"{f}|d"] for f in FOLDS}; D0 = np.concatenate([d[f] for f in FOLDS])
        Hb = {f: np.mean([z[f"{f}|h"] for z in zb], 0) for f in FOLDS}
        Hn = {f: np.mean([z[f"{f}|h"] for z in zn], 0) for f in FOLDS}
        dH = np.concatenate([Hn[f] - Hb[f] for f in FOLDS])
        res[name] = dict(base=float(np.concatenate([Hb[f] for f in FOLDS]).sum() / D0.sum()),
                         new=float(np.concatenate([Hn[f] for f in FOLDS]).sum() / D0.sum()),
                         delta=float(dH.sum() / D0.sum()), se=float(np.sqrt(len(dH)) * dH.std() / D0.sum()),
                         per_fold={f: float((Hn[f] - Hb[f]).sum() / d[f].sum()) for f in FOLDS},
                         per_rep={r: float(np.concatenate([zn[k][f"{f}|h"] - zb[k][f"{f}|h"] for f in FOLDS]).sum() / D0.sum())
                                  for k, r in enumerate(reps)})
        res[name]["pass"] = bool(res[name]["delta"] >= THRESH and all(v > 0 for v in res[name]["per_fold"].values()))
    json.dump(res, open(OUT / f"compare{a.tag}.json", "w"), indent=1, default=str)
    log(json.dumps({k: v for k, v in res.items() if k != "per_rep"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lgb", "nn", "blend", "final", "submit"])
    ap.add_argument("--neg", type=int, default=200)
    ap.add_argument("--w", type=float, default=None)
    ap.add_argument("--lgb-scores", default="e026_final.parquet")
    ap.add_argument("--name", default="blend")
    ap.add_argument("--qmode", choices=["train", "store"], default="train")
    ap.add_argument("--nn-scores", default="e029_nn_final.parquet")
    ap.add_argument("--local-r20", type=float, default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--rep", type=int, choices=[1, 2], default=1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-emb", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--emb-lr-mult", type=float, default=1.0)
    ap.add_argument("--emb-wd", type=float, default=0.0)
    ap.add_argument("--emb-drop", type=float, default=0.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-models", type=int, default=1)
    ap.add_argument("--lgb-tag", default="")
    ap.add_argument("--no-artifact", action="store_true")
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    global N_SUB, OUT, SC, NOART, FEATS
    if a.no_artifact:
        NOART = True; FEATS = R6.feature_sets("e015", True)
    N_SUB = a.n
    if a.n:
        OUT = OUT / "smoke"; SC = SC / "smoke"
    (OUT / "logs").mkdir(parents=True, exist_ok=True); SC.mkdir(parents=True, exist_ok=True)
    {"lgb": cmd_lgb, "nn": cmd_nn, "blend": cmd_blend, "final": cmd_final, "submit": cmd_submit}[a.cmd](a)


if __name__ == "__main__":
    main()
