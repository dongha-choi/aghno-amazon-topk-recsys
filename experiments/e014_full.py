"""E014: integrated pipeline (src/rerank_v4.py) - cross-fit A/B evaluation -> all-users final model -> submission.

One command does everything:
  1. local scope (random split seed 42, fit pairs only): sampled users of half A and half B
     (--n-train / --n-eval per half, 0 = whole half), merged candidates + features (cached in
     data/processed/cache/e014_local_<tag>, E009 features read from e009_local)
  2. cross-fit: fold A->B (train on A users, evaluate on B users) and fold B->A.
     configs: baseline = E011 (b) (E009 + UserKNN candidates/features + time), e014 = + review candidates/features
     + smoothed CF + embeddings (if data/processed/emb exists). Training = src/ranker.py defaults (lambdarank,
     lr 0.03, fixed rounds chosen inside the training users with select_rounds). Model scores averaged over --seeds.
  3. final model on the training users of both folds (all users when n=0), rounds = 1.1 x mean fold rounds
  4. full scope (whole train, all 36,043 users; E009 features from e009_full) -> submission file
Options: --seeds 0 1 2 (model-score averaging), --no-artifact (artifact features + artifact-only candidates
removed everywhere, for the report's ablation), --n-train / --n-eval, --no-submit.

MacBook check : python experiments/e014_full.py --n-train 3000 --n-eval 3000 --seeds 0
Desktop (full): python experiments/e014_full.py --n-train 0 --n-eval 0 --seeds 0 1 2
                python experiments/e014_full.py --n-train 0 --n-eval 0 --seeds 0 1 2 --no-artifact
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
from src import rerank_v4 as R4, ranker as RK
from src.submission import write

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e014"
OUT.mkdir(exist_ok=True)
log = R4.log
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)


def halves():
    perm = np.random.default_rng(0).permutation(N_USERS)  # E007-E011 halves
    return np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])


def pick(h, rng):
    """Nested sample: training users = first n_train of a fixed permutation, eval users = first n_eval."""
    p = rng.permutation(h)
    return (lambda k: np.sort(p if k <= 0 or k >= len(h) else p[:k]))


def train_predict(ms, gt, feats, mask, tr, ev, seeds, rounds=None):
    rt = ms.rows_of(tr); rt = rt[mask[rt]]
    F = ms.frame(feats, rt); u = ms.user_id[rt]; y = ms.label[rt]; it = ms.item_id[rt]
    curves = None
    if rounds is None:
        curves = [RK.curve(F, y, u, it, tr, gt, np.random.default_rng(1000 + s), seed=42 + s) for s in seeds]
        rounds = RK.select_rounds(curves)[0]
    models = [RK.fit(F, y, u, RK.train_rows(u, y, tr, np.random.default_rng(42 + s)), rounds, seed=42 + s)
              for s in seeds]
    del F; gc.collect()
    if ev is None:
        return models, rounds, None, None
    re_ = ms.rows_of(ev); re_ = re_[mask[re_]]
    Fe = ms.frame(feats, re_)
    p = np.mean([m.predict(Fe) for m in models], 0)
    h, d = RK.hits(RK.top20(ms.user_id[re_], ms.item_id[re_], p), gt, ev)
    return models, rounds, (h, d), curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-eval", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--no-artifact", action="store_true")
    ap.add_argument("--no-submit", action="store_true")
    a = ap.parse_args()
    t_all = time.time()
    tag = f"tr{a.n_train or 'all'}_ev{a.n_eval or 'all'}"
    run = f"{tag}_s{''.join(map(str, a.seeds))}{'_noart' if a.no_artifact else ''}"
    train = load_train()
    fit, val = random_split(train, 0.2, seed=42)
    gt = to_gt(val)

    # ---------------- 1. local scope
    hA, hB = halves()
    rng = np.random.default_rng(2024)
    pa, pb = pick(hA, rng), pick(hB, rng)
    folds = {"A->B": (pa(a.n_train), pb(a.n_eval)), "B->A": (pb(a.n_train), pa(a.n_eval))}
    users = np.unique(np.concatenate([np.concatenate(v) for v in folds.values()]))
    lp = CACHE / f"e014_local_{tag}"
    if (lp / "COMPLETE").exists():
        R4.add_missing_emb(lp, fit)
        ms = R4.MergedStore(lp, CACHE / "e009_local")
        log(f"cached local scope {lp.name}: {len(ms.user_id):,} rows")
    else:
        ms = R4.build_scope(lp, fit, users, CACHE / "e009_local", e5.ials_factors("seed42", fit), 1.25, val)
    feats_b, feats_e = R4.feature_sets(lp.name, a.no_artifact)
    log(f"features: baseline {len(feats_b)}, e014 {len(feats_e)} (+{sorted(set(feats_e) - set(feats_b))})")
    masks = {c: R4.row_mask(ms.src, c, a.no_artifact) for c in ("baseline", "e014")}
    for c, m in masks.items():
        n_val = sum(len(gt[u]) for u in users if u in gt)
        sel = np.isin(ms.user_id, users) & m
        log(f"coverage {c}: {ms.label[sel].sum() / n_val:.4f} ({sel.sum() / len(users):.0f} cands/user)")

    # ---------------- 2. cross-fit
    rows, hits, rounds = [], {}, {}
    for fold, (tr, ev) in folds.items():
        for cfg, feats in (("baseline", feats_b), ("e014", feats_e)):
            t = time.time()
            _, R, (h, d), curves = train_predict(ms, gt, feats, masks[cfg], tr, ev, a.seeds)
            hits[(fold, cfg)] = (h, d); rounds[(fold, cfg)] = R
            rows.append(dict(run=run, fold=fold, config=cfg, n_feats=len(feats), rounds=R, r20=h.sum() / d.sum(),
                             n_train=len(tr), n_eval=len(ev), minutes=round((time.time() - t) / 60, 2)))
            log(json.dumps(rows[-1]))
    summ = []
    for cfg in ("baseline", "e014"):
        H = np.concatenate([hits[(f, cfg)][0] for f in folds]); D = np.concatenate([hits[(f, cfg)][1] for f in folds])
        summ.append(dict(run=run, config=cfg, r20_oof=H.sum() / D.sum()))
    dH = np.concatenate([hits[(f, "e014")][0] - hits[(f, "baseline")][0] for f in folds])
    D = np.concatenate([hits[(f, "baseline")][1] for f in folds])
    delta, se = dH.sum() / D.sum(), np.sqrt(len(dH)) * dH.std() / D.sum()
    per_fold = {f: (hits[(f, "e014")][0] - hits[(f, "baseline")][0]).sum() / hits[(f, "baseline")][1].sum() for f in folds}
    log(f"OOF R@20 baseline {summ[0]['r20_oof']:.5f} | e014 {summ[1]['r20_oof']:.5f} | delta {delta:+.5f} "
        f"(paired SE {se:.5f}; per fold {', '.join(f'{k} {v:+.5f}' for k, v in per_fold.items())})")
    pd.DataFrame(rows).to_csv(OUT / f"e014_results_{run}.csv", index=False)
    res = dict(run=run, args=vars(a), feats_baseline=feats_b, feats_e014=feats_e, oof=summ, delta=delta, delta_se=se,
               delta_per_fold=per_fold, rounds={f"{k[0]} {k[1]}": v for k, v in rounds.items()})

    # ---------------- 3. final model (training users of both folds)
    if not a.no_submit:
        t = time.time()
        R_final = int(round(1.1 * np.mean([rounds[(f, "e014")] for f in folds])))
        tr_all = np.unique(np.concatenate([v[0] for v in folds.values()]))
        models, _, _, _ = train_predict(ms, gt, feats_e, masks["e014"], tr_all, None, a.seeds, rounds=R_final)
        log(f"final model: {len(tr_all)} users, {R_final} rounds, {len(models)} seed(s) ({time.time() - t:.0f}s)")
        del ms; gc.collect()

        # ---------------- 4. full scope -> submission
        fp = CACHE / "e014_full"
        if (fp / "COMPLETE").exists():
            R4.add_missing_emb(fp, train)
            mf = R4.MergedStore(fp, CACHE / "e009_full")
            log(f"cached full scope: {len(mf.user_id):,} rows")
        else:
            mf = R4.build_scope(fp, train, np.arange(N_USERS), CACHE / "e009_full", e5.ials_factors("full", train), 1.0)
        missing = [f for f in feats_e if f.startswith("emb_") and not (fp / f"{f}.npy").exists()]
        assert not missing, f"embedding features missing in the full scope: {missing}"
        mask_f = R4.row_mask(mf.src, "e014", a.no_artifact)
        preds = {}
        for s in range(0, N_USERS, 3000):
            r = mf.rows_of(np.arange(s, min(N_USERS, s + 3000))); r = r[mask_f[r]]
            F = mf.frame(feats_e, r)
            p = np.mean([m.predict(F) for m in models], 0)
            preds.update(RK.top20(mf.user_id[r], mf.item_id[r], p))
        sfx = ("_noart" if a.no_artifact else "") + ("" if tag == "trall_evall" else f"_{tag}")
        out = ROOT / "submissions" / f"{date.today():%Y%m%d}_e014_full{sfx}.csv"
        # only full-scale runs are registered in experiments/local_scores.csv (sample runs are pipeline checks)
        write(preds, out, train, local_r20=summ[1]["r20_oof"] if tag == "trall_evall" else None,
              note=f"E014 {run}: OOF cross-fit R@20 on sampled users (baseline {summ[0]['r20_oof']:.5f})")
        log(f"wrote {out.relative_to(ROOT)} ({time.time() - t:.0f}s)")
        res.update(final_rounds=R_final, final_users=int(len(tr_all)), submission=str(out.relative_to(ROOT)))
    json.dump(res, open(OUT / f"e014_summary_{run}.json", "w"), indent=1, default=float)
    log(f"total {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
