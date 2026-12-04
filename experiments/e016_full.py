"""E016: E015 + (1) within-user z/pct of shift-prone features, (2) a second split (seed 7) as extra ranker training
data, (3) num_leaves x min_data_in_leaf. Code: src/rerank_v6.py. Each step is adopted only if its cross-fit OOF R@20
(seed-42 split, all users, seeds 0 1 2) beats the previously adopted setting by >= +0.0005.

Commands
  cv      cross-fit A->B / B->A (+ optional shift simulation on A->B, final all-users model and submission)
            --variant e015|z_add|z_rep  --extra7  --leaves N --min-leaf N  --no-artifact  --ref RUN  --shift
            --final [--submit]
  grid    A->B, seed 0 only: num_leaves {63,127,255} x min_data_in_leaf {100,300} (rounds re-selected per setting)
  build7  stores for the seed-7 split: data/processed/cache/e009_local_s7 (E009 store) + e016_s7 (E015 merged store)
Leakage rule for --extra7: the model evaluated on half B gets split-7 rows of half-A users only (and vice versa),
so no evaluation user's held-out items enter training as labels. The final model uses both splits, all users.
Outputs: experiments/e016/ (hits_<run>.npz, oof_top20_<run>.parquet, curves, summary_<run>.json, importance, shift)
"""
import sys, json, time, argparse, gc
from datetime import date
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import importlib.util

from src.data import load_train, PROC, N_USERS
from src.split import random_split, to_gt
from src import rerank_v2 as R2, rerank_v5 as R5, rerank_v6 as R6, ranker as RK
from src.submission import write

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e016"
OUT.mkdir(exist_ok=True)
log = R6.log
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
LOCAL, BASE_LOCAL = CACHE / "e015_local_trall_evall", CACHE / "e009_local"
FULL, BASE_FULL = CACHE / "e015_full", CACHE / "e009_full"
S7, BASE_S7 = CACHE / "e016_s7", CACHE / "e009_local_s7"
SHIFT_GROUPS = {"rv": ["rv_cos", "rv_max", "rv_mean"], "art_cnt": R6.NORM_ART,
                "emb": ["emb_bge_knn20", "emb_clip_knn20", "emb_bge_meanc_cos"]}


def halves():
    perm = np.random.default_rng(0).permutation(N_USERS)  # E007-E015 halves
    return np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])


N_SUB = 0  # --n: users per half (smoke tests); 0 = all


def folds():
    hA, hB = halves()
    if N_SUB:
        hA, hB = hA[:N_SUB], hB[:N_SUB]
    return {"A->B": (hA, hB), "B->A": (hB, hA)}


def run_name(a):
    s = a.variant + ("_x7" if a.extra7 else "")
    if a.leaves or a.min_leaf:
        s += f"_nl{a.leaves or RK.PARAMS['num_leaves']}_md{a.min_leaf or RK.PARAMS['min_data_in_leaf']}"
    return s + ("_noart" if a.no_artifact else "")


def params_of(a):
    p = {}
    if a.leaves: p["num_leaves"] = a.leaves
    if a.min_leaf: p["min_data_in_leaf"] = a.min_leaf
    return p


def ref_hits(ref):
    """{fold: h} of an earlier run: 'e015' / 'e015_noart' (E015 files) or an E016 run name."""
    if ref in ("e015", "e015_noart"):
        z = np.load(ROOT / "experiments" / "e015" / f"hits_trall_evall_s012{ref[4:]}.npz")
        return {f: (z[f"{f}|e015|h"], z[f"{f}|e015|d"]) for f in folds()}
    z = np.load(OUT / f"hits_{ref}.npz")
    return {f: (z[f"{f}|h"], z[f"{f}|d"]) for f in folds()}


def paired(hits, ref):
    dH = np.concatenate([hits[f][0] - ref[f][0] for f in hits]); D = np.concatenate([ref[f][1] for f in hits])
    return dH.sum() / D.sum(), np.sqrt(len(dH)) * dH.std() / D.sum(), \
        {f: (hits[f][0] - ref[f][0]).sum() / ref[f][1].sum() for f in hits}


def r20(h):
    return h[0].sum() / h[1].sum()


def stores(a):
    ms = R6.MergedStore(LOCAL, BASE_LOCAL)
    m7 = R6.MergedStore(S7, BASE_S7) if a.extra7 else None
    return ms, m7


def mask_of(ms, no_artifact):
    return R5.row_mask(ms.src, "e015", no_artifact)


# ---------------------------------------------------------------- cv
def cmd_cv(a):
    t_all = time.time()
    run = run_name(a)
    log(f"E016 cv {run}: {vars(a)}")
    train = load_train()
    _, val = random_split(train, 0.2, seed=42)
    gt = to_gt(val)
    feats = R6.feature_sets(a.variant, a.no_artifact)
    params = params_of(a)
    ms, m7 = stores(a)
    mk, mk7 = mask_of(ms, a.no_artifact), (mask_of(m7, a.no_artifact) if m7 else None)
    log(f"{len(feats)} features; params {params or 'ranker.py defaults'}; extra7 {a.extra7}")
    if a.reuse:   # cross-fit already done (deterministic): final model / submission only
        res = json.load(open(OUT / f"summary_{run}.json"))
        assert res["feats"] == feats and res["params"] == params
        log(f"reusing cross-fit of {run}: OOF {res['oof']:.5f}, rounds {res['rounds']}")
        res.update(final(a, run, feats, params, res["rounds"], train, res["oof"], ms, m7, mk, mk7))
        json.dump(res, open(OUT / f"summary_{run}.json", "w"), indent=1, default=float)
        return
    hits, rounds, oof, rows, shift = {}, {}, {}, [], {}
    for fold, (tr, ev) in folds().items():
        t = time.time()
        parts = [(ms, mk, tr)] + ([(m7, mk7, tr)] if m7 else [])
        D = R6.Data(parts, feats)
        log(f"  [{fold}] training rows: {len(D.y):,} ({int((~D.main).sum()):,} from split 7)")
        models, R, curves = R6.train(D, tr, gt, a.seeds, params=params)
        del D; gc.collect()
        np.save(OUT / f"curves_{run}_{fold.replace('->', '')}.npy", np.array(curves))
        preds = R6.predict(ms, mk, feats, ev, models)
        hits[fold] = RK.hits(preds, gt, ev); rounds[fold] = R; oof.update(preds)
        rows.append(dict(run=run, fold=fold, n_feats=len(feats), rounds=R, r20=r20(hits[fold]),
                         minutes=round((time.time() - t) / 60, 2)))
        log(json.dumps(rows[-1]))
        if a.shift and fold == "A->B":
            shift = shift_sim(a, ms, mk, feats, ev, models, gt, hits[fold])
            if a.shift_only:   # diagnostic only: nothing else is written (keeps the run's cv outputs intact)
                json.dump(shift, open(OUT / f"shift_{run}.json", "w"), indent=1)
                return
        del models; gc.collect()
    users = {f: np.array([x for x in ev if x in gt]) for f, (_, ev) in folds().items()}
    np.savez(OUT / f"hits_{run}.npz", **{f"{f}|{k}": v for f, (h, d) in hits.items() for k, v in (("h", h), ("d", d))},
             **{f"{f}|users": v for f, v in users.items()})
    pd.DataFrame({"user_id": list(oof), "items": [" ".join(map(str, v)) for v in oof.values()]}) \
        .sort_values("user_id").to_parquet(OUT / f"oof_top20_{run}.parquet", index=False)
    H = np.concatenate([hits[f][0] for f in hits]); Dn = np.concatenate([hits[f][1] for f in hits])
    res = dict(run=run, args=vars(a), feats=feats, params=params, oof=H.sum() / Dn.sum(),
               per_fold={f: r20(h) for f, h in hits.items()}, rounds=rounds, shift=shift)
    if a.ref:
        d, se, pf = paired(hits, ref_hits(a.ref))
        res.update(ref=a.ref, delta=d, delta_se=se, delta_per_fold=pf)
        log(f"OOF {res['oof']:.5f}  vs {a.ref}: {d:+.5f} (paired SE {se:.5f}; "
            f"{', '.join(f'{k} {v:+.5f}' for k, v in pf.items())})")
    else:
        log(f"OOF {res['oof']:.5f}")
    pd.DataFrame(rows).to_csv(OUT / f"results_{run}.csv", index=False)
    json.dump(res, open(OUT / f"summary_{run}.json", "w"), indent=1, default=float)
    if a.final:
        res.update(final(a, run, feats, params, rounds, train, res["oof"], ms, m7, mk, mk7))
        json.dump(res, open(OUT / f"summary_{run}.json", "w"), indent=1, default=float)
    log(f"total {(time.time() - t_all) / 60:.1f} min")


def shift_sim(a, ms, mk, feats, ev, models, gt, h0):
    """R@20 of the A->B models on half B with features quantile-mapped local -> full (all / per group)."""
    t = time.time()
    full = R6.MergedStore(FULL, BASE_FULL)
    us = np.sort(np.random.default_rng(5).choice(ev, min(3000, len(ev)), replace=False))
    maps, stats = R6.quantile_maps(ms, full, feats, us, mk, mask_of(full, a.no_artifact))
    stats.to_csv(OUT / f"shift_stats_{run_name(a)}.csv", index=False)
    groups = {"all": feats}
    if a.shift_groups:
        for g, cols in SHIFT_GROUPS.items():
            groups[g] = [f for f in feats if any(f == c or f.startswith(c + "__") for c in cols)]
        groups["other"] = [f for f in feats if not any(f in groups[g] for g in SHIFT_GROUPS)]
    out = {"none": float(r20(h0))}
    for g, cols in groups.items():
        p = R6.predict(ms, mk, feats, ev, models, qmaps={f: maps[f] for f in cols if f in maps})
        out[g] = float(r20(RK.hits(p, gt, ev)))
        log(f"  shift sim [{g}] ({len(cols)} feats): R@20 {out[g]:.5f} (loss {out['none'] - out[g]:+.5f})")
    log(f"  shift simulation ({time.time() - t:.0f}s)")
    del full; gc.collect()
    return out


def final(a, run, feats, params, rounds, train, oof, ms, m7, mk, mk7):
    t = time.time()
    R = int(round(1.1 * np.mean(list(rounds.values()))))
    allu = np.arange(N_USERS) if not N_SUB else np.unique(np.concatenate(list(folds()["A->B"])))
    parts = [(ms, mk, allu)] + ([(m7, mk7, allu)] if m7 else [])
    D = R6.Data(parts, feats, presample_from=0)
    log(f"final: {len(D.y):,} training rows, {R} rounds")
    models, _, _ = R6.train(D, allu, None, a.seeds, rounds=R, params=params)
    del D; gc.collect()
    g = np.mean([m.feature_importance("gain") for m in models], 0)
    imp = pd.DataFrame({"feature": feats, "gain": g}).sort_values("gain", ascending=False)
    imp["gain_share"] = imp.gain / imp.gain.sum()
    imp.to_csv(OUT / f"importance_{run}.csv", index=False)
    log(f"final model ({time.time() - t:.0f}s); top features {imp.feature.head(10).tolist()}")
    out = dict(final_rounds=R)
    if a.submit:
        full = R6.MergedStore(FULL, BASE_FULL)
        preds = R6.predict(full, mask_of(full, a.no_artifact), feats, allu, models)
        if N_SUB:
            log(f"smoke: predicted {len(preds)} users on the full scope, no file written")
            return out
        f = ROOT / "submissions" / f"{date.today():%Y%m%d}_e016_{run}.csv"
        write(preds, f, train, local_r20=oof, note=f"E016 {run}: OOF cross-fit R@20 all users, seeds {a.seeds}")
        log(f"wrote {f.relative_to(ROOT)}")
        out["submission"] = str(f.relative_to(ROOT))
    return out


# ---------------------------------------------------------------- grid (step 3)
def cmd_grid(a):
    run = run_name(a) + "_grid"
    train = load_train()
    _, val = random_split(train, 0.2, seed=42)
    gt = to_gt(val)
    feats = R6.feature_sets(a.variant, a.no_artifact)
    ms, m7 = stores(a)
    mk, mk7 = mask_of(ms, a.no_artifact), (mask_of(m7, a.no_artifact) if m7 else None)
    tr, ev = folds()["A->B"]
    D = R6.Data([(ms, mk, tr)] + ([(m7, mk7, tr)] if m7 else []), feats)
    rows = []
    for nl in (63, 127, 255):
        for md in (100, 300):
            t = time.time()
            p = dict(num_leaves=nl, min_data_in_leaf=md)
            models, R, curves = R6.train(D, tr, gt, [0], params=p)
            h = RK.hits(R6.predict(ms, mk, feats, ev, models), gt, ev)
            rows.append(dict(num_leaves=nl, min_data_in_leaf=md, rounds=R, r20_AB=r20(h), inner_best=float(max(curves[0])),
                             minutes=round((time.time() - t) / 60, 2)))
            log(json.dumps(rows[-1]))
            np.savez(OUT / f"hitsgrid_{run}_nl{nl}_md{md}.npz", h=h[0], d=h[1])
            pd.DataFrame(rows).to_csv(OUT / f"{run}.csv", index=False)


# ---------------------------------------------------------------- build7
def cmd_build7(a):
    train = load_train()
    fit7, val7 = random_split(train, 0.2, seed=7)
    UV = e5.ials_factors("seed7", fit7)
    if not (BASE_S7 / "dup_partner.npy").exists():
        t = time.time()
        R2.build(BASE_S7, fit7, UV, 1.25)
        log(f"e009_local_s7 built ({(time.time() - t) / 60:.1f} min)")
    if not (S7 / "COMPLETE").exists():
        decision = json.loads((LOCAL / "cand_decision.json").read_text())
        R5.build_scope(S7, fit7, np.arange(N_USERS), BASE_S7, UV, 1.25, val7, include_clip=decision["include_clip"])
    m7 = R6.MergedStore(S7, BASE_S7)
    n_val = len(val7)
    mk = mask_of(m7, False)
    log(f"e016_s7: {len(m7.user_id):,} rows, coverage {m7.label[mk].sum() / n_val:.4f} "
        f"({mk.sum() / N_USERS:.0f} cands/user)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cv", "grid", "build7"])
    ap.add_argument("--variant", default="e015", choices=["e015", "z_add", "z_rep"])
    ap.add_argument("--extra7", action="store_true")
    ap.add_argument("--leaves", type=int, default=0)
    ap.add_argument("--min-leaf", type=int, default=0)
    ap.add_argument("--no-artifact", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ref", default=None)
    ap.add_argument("--shift", action="store_true")
    ap.add_argument("--shift-groups", action="store_true")
    ap.add_argument("--shift-only", action="store_true", help="A->B + shift simulation only")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="final/submit from an existing cv summary")
    ap.add_argument("--n", type=int, default=0, help="users per half (smoke test); 0 = all")
    a = ap.parse_args()
    global N_SUB
    N_SUB = a.n
    if a.n:
        global OUT
        OUT = OUT / "smoke"; OUT.mkdir(exist_ok=True)
    {"cv": cmd_cv, "grid": cmd_grid, "build7": cmd_build7}[a.cmd](a)


if __name__ == "__main__":
    main()
