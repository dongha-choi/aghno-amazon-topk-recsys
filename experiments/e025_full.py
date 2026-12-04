"""E025: artifact structure feature bundle (src/rerank_v12.py) -> seed-42 cross-fit OOF (2 repetitions per config)
-> if it passes, features on every training split + the full store and an E018-C-style final model + submission.

Commands
  diag                    step-1 hypothesis diagnosis (user order = min/max sort key over items?) -> diag.json
  feats --stores ...      art2 features for stores (s42 s7 r101 r102 r103 r104 full) -> cache/e025_art2_<store>/
  oof --config base|new --rep 1|2
                          seed-42 cross-fit (E015 halves; E018 C trainer: lambdarank, MAX_ROUNDS 1500, inner curve on
                          seed-42 labels). rep 1 = model seeds 0 1 2 + presample rng 7, rep 2 = seeds 3 4 5 + rng 8
                          (training noise ~ +-0.0005, E023).
  compare                 per-user hits averaged over the reps; delta new - base, paired SE, per fold; verdict
                          (>= +0.0006 and both folds > 0)
  final                   E018 C training set (0.2 splits 42, 7 + 0.1 splits 101-104) with 55 + art2 features,
                          rounds from the inner curve on s101 labels, seeds 0 1 2 -> full-store scores, models, submission
  --n N                   smoke (N users per half; experiments/e025/smoke)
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
from src.artifact import file_user_order
from src import rerank_v5 as R5, rerank_v6 as R6, rerank_v7 as R7, rerank_v8 as R8, rerank_v12 as R12, ranker as RK
from src.submission import write

CACHE, SCORES, MODELS = PROC / "cache", PROC / "scores", PROC / "models"
OUT = ROOT / "experiments" / "e025"
log = R12.log
THRESH = 0.0006
REPS = {1: dict(seeds=[0, 1, 2], data_seed=7), 2: dict(seeds=[3, 4, 5], data_seed=8)}
N_SUB = 0


def store_spec(name):
    """(store path, base path, split seed, ratio, scale); ratio None = full train."""
    if name == "s42":
        return CACHE / "e015_local_trall_evall", CACHE / "e009_local", 42, 0.2, 1.25
    if name == "s7":
        return CACHE / "e016_s7", CACHE / "e009_local_s7", 7, 0.2, 1.25
    if name.startswith("r1"):
        s = int(name[1:]); p, b = R7.split_paths(s, 0.1)
        return p, b, s, 0.1, R7.scale_of(0.1)
    if name == "full":
        return CACHE / "e015_full", CACHE / "e009_full", None, None, 1.0
    raise ValueError(name)


def feat_dir(name):
    return CACHE / f"e025_art2_{name}"


def open_store(name, with_art2=True):
    p, b, *_ = store_spec(name)
    extra = [feat_dir(name)] if with_art2 else []
    if with_art2:
        assert (feat_dir(name) / "COMPLETE").exists(), f"art2 features of {name} missing: run `feats`"
    return R12.ExtStore(p, b, extra)


def mask_of(ms):
    return R5.row_mask(ms.src, "e015", False)


def feats_of(config):
    return R6.feature_sets("e015", False) + (R12.ART2_FEATS if config == "new" else [])


def halves():
    perm = np.random.default_rng(0).permutation(N_USERS)
    hA, hB = np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])
    if N_SUB:
        hA, hB = hA[:N_SUB], hB[:N_SUB]
    return hA, hB


# ---------------------------------------------------------------- diag
def cmd_diag(a):
    t = time.time()
    train = load_train()
    fit, val = random_split(train, 0.2, seed=42)
    res = R12.diagnose(fit, val, file_user_order())
    res["minutes"] = round((time.time() - t) / 60, 1)
    json.dump(res, open(OUT / "diag.json", "w"), indent=1)
    rows = [dict(stat=k, file=res["file"][k], random=res["random"][k], ratio=res["ratio_file_over_random"][k])
            for k in res["file"]]
    D = pd.DataFrame(rows); D.to_csv(OUT / "diag.csv", index=False)
    log("\n" + D.to_string(index=False))
    log(json.dumps({k: v for k, v in res.items() if k.startswith("seg") or k.startswith("adj")}))


# ---------------------------------------------------------------- feats
def cmd_feats(a):
    train = load_train()
    order = file_user_order()
    for name in a.stores:
        if (feat_dir(name) / "COMPLETE").exists():
            log(f"{name}: exists"); continue
        p, b, seed, ratio, scale = store_spec(name)
        hist = train if ratio is None else random_split(train, ratio, seed=seed)[0]
        ms = R5.MergedStore(p, b)
        R12.save_features(feat_dir(name), ms, hist, order, scale)
        del ms; gc.collect()


# ---------------------------------------------------------------- oof
def cmd_oof(a):
    t_all = time.time()
    rep = REPS[a.rep]; run = f"{a.config}_r{a.rep}"
    log(f"E025 oof {run}: {vars(a)} {rep}")
    train = load_train()
    _, val = random_split(train, 0.2, seed=42)
    gt = to_gt(val)
    ms = open_store("s42", a.config == "new"); mk = mask_of(ms)
    feats = feats_of(a.config)
    hA, hB = halves()
    hits, rows = {}, []
    for fold, (tr, ev) in {"A->B": (hA, hB), "B->A": (hB, hA)}.items():
        t = time.time()
        ivu = R7.inner_val_users(tr, rep["seeds"])
        D = R7.Data7([(ms, mk, tr, ivu)], feats, presample_neg=300, seed=rep["data_seed"])
        models, R, curves = R8.train(D, tr, gt, rep["seeds"], "lambdarank", max_rounds=a.max_rounds)
        del D; gc.collect()
        np.save(OUT / f"curves_{run}_{fold.replace('->', '')}.npy", np.array(curves))
        preds = R6.predict(ms, mk, feats, ev, models)
        hits[fold] = RK.hits(preds, gt, ev)
        rows.append(dict(run=run, fold=fold, rounds=int(R), r20=float(hits[fold][0].sum() / hits[fold][1].sum()),
                         minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
        if fold == "A->B":
            g = np.mean([b.feature_importance("gain") for b in models], 0)
            imp = pd.DataFrame({"feature": feats, "gain": g}).sort_values("gain", ascending=False)
            imp["gain_share"] = imp.gain / imp.gain.sum()
            imp.to_csv(OUT / f"importance_{run}.csv", index=False)
        del models; gc.collect()
    H = np.concatenate([hits[f][0] for f in hits]); Dn = np.concatenate([hits[f][1] for f in hits])
    res = dict(run=run, oof=float(H.sum() / Dn.sum()), per_fold={f: float(h[0].sum() / h[1].sum()) for f, h in hits.items()},
               rounds={r["fold"]: r["rounds"] for r in rows}, minutes=round((time.time() - t_all) / 60, 1))
    np.savez(OUT / f"hits_{run}.npz", **{f"{f}|{k}": x for f, (h, d) in hits.items() for k, x in (("h", h), ("d", d))})
    pd.DataFrame(rows).to_csv(OUT / f"results_{run}.csv", index=False)
    json.dump(res, open(OUT / f"summary_{run}.json", "w"), indent=1)
    log(f"OOF {run}: {res['oof']:.5f} {res['per_fold']} ({res['minutes']} min)")


# ---------------------------------------------------------------- compare
def cmd_compare(a):
    folds = ["A->B", "B->A"]
    z = {(c, r): np.load(OUT / f"hits_{c}_r{r}.npz") for c in ("base", "new") for r in (1, 2)
         if (OUT / f"hits_{c}_r{r}.npz").exists()}
    reps = sorted({r for c, r in z if (("base", r) in z and ("new", r) in z)})
    d = {f: z[("base", reps[0])][f"{f}|d"] for f in folds}
    H = {c: {f: np.mean([z[(c, r)][f"{f}|h"] for r in reps], 0) for f in folds} for c in ("base", "new")}
    D0 = np.concatenate([d[f] for f in folds])
    rows = []
    for c in ("base", "new"):
        for r in reps:
            rows.append(dict(config=c, rep=r, oof=float(np.concatenate([z[(c, r)][f"{f}|h"] for f in folds]).sum() / D0.sum()),
                             **{f: float(z[(c, r)][f"{f}|h"].sum() / d[f].sum()) for f in folds}))
        rows.append(dict(config=c, rep="mean", oof=float(np.concatenate([H[c][f] for f in folds]).sum() / D0.sum()),
                         **{f: float(H[c][f].sum() / d[f].sum()) for f in folds}))
    dH = np.concatenate([H["new"][f] - H["base"][f] for f in folds])
    res = dict(reps=reps, delta=float(dH.sum() / D0.sum()), se=float(np.sqrt(len(dH)) * dH.std() / D0.sum()),
               per_fold={f: float((H["new"][f] - H["base"][f]).sum() / d[f].sum()) for f in folds},
               per_rep={r: float(np.concatenate([z[("new", r)][f"{f}|h"] - z[("base", r)][f"{f}|h"] for f in folds]).sum()
                                 / D0.sum()) for r in reps})
    res["pass"] = bool(res["delta"] >= THRESH and all(v > 0 for v in res["per_fold"].values()))
    res["verdict"] = "최종 모델 진행" if res["pass"] else "기각"
    T = pd.DataFrame(rows); T.to_csv(OUT / "compare.csv", index=False)
    json.dump(res, open(OUT / "compare.json", "w"), indent=1)
    log(f"\n{T.to_string(index=False)}\n{json.dumps(res, indent=1)}")


# ---------------------------------------------------------------- final
def cmd_final(a):
    t_all = time.time()
    feats = feats_of("new")
    train = load_train()
    allu = np.arange(N_USERS) if not N_SUB else np.unique(np.concatenate(halves()))
    seeds = [0, 1, 2]
    ivu = R7.inner_val_users(allu, seeds)
    none = np.array([], np.int64)
    parts = []
    for k, name in enumerate(["r101", "r102", "r103", "r104", "s42", "s7"]):
        ms = open_store(name)
        parts.append((ms, mask_of(ms), allu, ivu if k == 0 else none))
    D = R7.Data7(parts, feats, presample_neg=300)
    log(f"training data: {len(D.y):,} rows, {int(D.y.sum()):,} positives")
    _, val101 = random_split(train, 0.1, seed=101)
    models, R, curves = R8.train(D, allu, to_gt(val101), seeds, "lambdarank", max_rounds=a.max_rounds)
    del D; gc.collect()
    np.save(OUT / "curves_final.npy", np.array(curves))
    m = np.mean(curves, 0)
    log(f"final: {R} rounds (mean curve {m[R // RK.STEP - 1]:.5f}, max {m.max():.5f})")
    g = np.mean([b.feature_importance("gain") for b in models], 0)
    imp = pd.DataFrame({"feature": feats, "gain": g}).sort_values("gain", ascending=False)
    imp["gain_share"] = imp.gain / imp.gain.sum()
    imp.to_csv(OUT / "importance_final.csv", index=False)
    full = open_store("full"); mk = mask_of(full)
    S = R8.score_all(full, mk, feats, allu, models)
    preds = R8.top20_of(S)
    res = dict(rounds=int(R), curve_at_rounds=float(m[R // RK.STEP - 1]), curve_max=float(m.max()),
               top_features=imp.feature.head(15).tolist())
    if N_SUB:
        log(f"smoke: {len(preds)} users scored")
    else:
        S.to_parquet(SCORES / "e025_final.parquet", index=False)
        R8.save_models(models, MODELS, "e025_final")
        cmp = json.load(open(OUT / "compare.json"))
        ref = pd.read_parquet(SCORES / "e018_C.parquet")
        pc = R8.top20_of(ref)
        res["diff_vs_C"] = float(np.mean([20 - len(set(preds[u]) & set(pc[u])) for u in preds]))
        f = ROOT / "submissions" / f"{date.today():%Y%m%d}_e025_final.csv"
        write(preds, f, train, local_r20=float("nan"),
              note=f"E025 final: E018 C set + art2 ({len(feats)} feats), {R} rounds; seed-42 OOF delta {cmp['delta']:+.5f}")
        res["submission"] = str(f.relative_to(ROOT))
        log(f"wrote {res['submission']} (items/user differing from C: {res['diff_vs_C']:.2f})")
    res["minutes"] = round((time.time() - t_all) / 60, 1)
    json.dump(res, open(OUT / "summary_final.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["diag", "feats", "oof", "compare", "final"])
    ap.add_argument("--config", choices=["base", "new"], default="base")
    ap.add_argument("--rep", type=int, choices=[1, 2], default=1)
    ap.add_argument("--stores", nargs="+", default=["s42"])
    ap.add_argument("--max-rounds", type=int, default=R8.MAX_ROUNDS)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    global N_SUB, OUT
    N_SUB = a.n
    OUT = OUT / "smoke" if a.n else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    {"diag": cmd_diag, "feats": cmd_feats, "oof": cmd_oof, "compare": cmd_compare, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
