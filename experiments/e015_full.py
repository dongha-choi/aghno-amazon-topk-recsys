"""E015: E014 integrated pipeline + E013 embedding candidates/features (src/rerank_v5.py), full run on the desktop.

Same protocol as experiments/e014_full.py (cross-fit A/B on the seed-42 split -> all-users final model -> submission),
with these additions:
  - configs: baseline = E011 (b); e015 = E014 (review + smoothed CF) + E013 embeddings (rerank_v5)
    --no-emb  : e015 without embedding features and embedding-only candidate rows (= E014 on all users), for the
                E013 contribution; --baseline-from RUN reuses the baseline hits of an earlier run with the same
                baseline setting (identical data/seeds) instead of retraining it
  - per-user hits of every fold/config  -> experiments/e015/hits_<run>.npz   (paired deltas between runs)
  - OOF top-20 of the e015 config        -> experiments/e015/oof_top20_<run>.parquet (error analysis)
  - feature importance (gain, mean over the final models' seeds) -> experiments/e015/importance_<run>.csv
Run (desktop, in this order):
  python experiments/e015_full.py --n-train 0 --n-eval 0 --seeds 0 1 2
  python experiments/e015_full.py --n-train 0 --n-eval 0 --seeds 0 1 2 --no-artifact
  python experiments/e015_full.py --n-train 0 --n-eval 0 --seeds 0 1 2 --no-emb --no-submit --baseline-from trall_evall_s012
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
from src import rerank_v5 as R5, ranker as RK
from src.submission import write

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e015"
OUT.mkdir(exist_ok=True)
log = R5.log
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)


def halves():
    perm = np.random.default_rng(0).permutation(N_USERS)  # E007-E014 halves
    return np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])


def pick(h, rng):
    p = rng.permutation(h)
    return (lambda k: np.sort(p if k <= 0 or k >= len(h) else p[:k]))


def train_predict(ms, gt, feats, mask, tr, ev, seeds, rounds=None):
    """As e014_full.train_predict, also returning the eval predictions (top-20 per user)."""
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
        return models, rounds, None, None, None
    re_ = ms.rows_of(ev); re_ = re_[mask[re_]]
    Fe = ms.frame(feats, re_)
    p = np.mean([m.predict(Fe) for m in models], 0)
    del Fe; gc.collect()
    preds = RK.top20(ms.user_id[re_], ms.item_id[re_], p)
    return models, rounds, RK.hits(preds, gt, ev), curves, preds


def importance(models, feats):
    g = np.mean([m.feature_importance("gain") for m in models], 0)
    s = np.mean([m.feature_importance("split") for m in models], 0)
    d = pd.DataFrame({"feature": feats, "gain": g, "split": s}).sort_values("gain", ascending=False)
    d["gain_share"] = d.gain / d.gain.sum()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-eval", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--no-artifact", action="store_true")
    ap.add_argument("--no-emb", action="store_true")
    ap.add_argument("--no-submit", action="store_true")
    ap.add_argument("--baseline-from", default=None)
    a = ap.parse_args()
    t_all = time.time()
    tag = f"tr{a.n_train or 'all'}_ev{a.n_eval or 'all'}"
    run = f"{tag}_s{''.join(map(str, a.seeds))}{'_noart' if a.no_artifact else ''}{'_noemb' if a.no_emb else ''}"
    log(f"E015 run {run}: {vars(a)}")
    train = load_train()
    fit, val = random_split(train, 0.2, seed=42)
    gt = to_gt(val)

    # ---------------- 1. local scope
    hA, hB = halves()
    rng = np.random.default_rng(2024)
    pa, pb = pick(hA, rng), pick(hB, rng)
    folds = {"A->B": (pa(a.n_train), pb(a.n_eval)), "B->A": (pb(a.n_train), pa(a.n_eval))}
    users = np.unique(np.concatenate([np.concatenate(v) for v in folds.values()]))
    lp = CACHE / f"e015_local_{tag}"
    if (lp / "COMPLETE").exists():
        ms = R5.MergedStore(lp, CACHE / "e009_local")
        log(f"cached local scope {lp.name}: {len(ms.user_id):,} rows")
    else:
        ms = R5.build_scope(lp, fit, users, CACHE / "e009_local", e5.ials_factors("seed42", fit), 1.25, val)
    decision = json.loads((lp / "cand_decision.json").read_text())
    feats_b, feats_e = R5.feature_sets(a.no_artifact, a.no_emb)
    log(f"features: baseline {len(feats_b)}, e015 {len(feats_e)} (+{sorted(set(feats_e) - set(feats_b))})")
    masks = {c: R5.row_mask(ms.src, c, a.no_artifact, a.no_emb) for c in ("baseline", "e015")}
    n_val = sum(len(gt[u]) for u in users if u in gt)
    cov = {}
    for c, m in masks.items():
        sel = np.isin(ms.user_id, users) & m
        cov[c] = dict(recall=float(ms.label[sel].sum() / n_val), cands_per_user=float(sel.sum() / len(users)))
        log(f"coverage {c}: {cov[c]['recall']:.4f} ({cov[c]['cands_per_user']:.0f} cands/user)")

    # ---------------- 2. cross-fit
    base_hits = None
    if a.baseline_from:
        z = np.load(OUT / f"hits_{a.baseline_from}.npz")
        base_hits = {f: (z[f"{f}|baseline|h"], z[f"{f}|baseline|d"]) for f in folds}
        prev = json.load(open(OUT / f"e015_summary_{a.baseline_from}.json"))
        assert prev["feats_baseline"] == feats_b, "baseline features differ from --baseline-from run"
    rows, hits, rounds, oof = [], {}, {}, {}
    for fold, (tr, ev) in folds.items():
        for cfg, feats in (("baseline", feats_b), ("e015", feats_e)):
            t = time.time()
            if cfg == "baseline" and base_hits is not None:
                hits[(fold, cfg)] = base_hits[fold]
                rounds[(fold, cfg)] = prev["rounds"][f"{fold} baseline"]
                rows.append(dict(run=run, fold=fold, config=cfg, n_feats=len(feats), rounds=rounds[(fold, cfg)],
                                 r20=base_hits[fold][0].sum() / base_hits[fold][1].sum(), n_train=len(tr),
                                 n_eval=len(ev), minutes=0.0, reused_from=a.baseline_from))
                log(json.dumps(rows[-1]))
                continue
            _, R, (h, d), curves, preds = train_predict(ms, gt, feats, masks[cfg], tr, ev, a.seeds)
            hits[(fold, cfg)] = (h, d); rounds[(fold, cfg)] = R
            if cfg == "e015":
                oof.update(preds)
            rows.append(dict(run=run, fold=fold, config=cfg, n_feats=len(feats), rounds=R, r20=h.sum() / d.sum(),
                             n_train=len(tr), n_eval=len(ev), minutes=round((time.time() - t) / 60, 2)))
            log(json.dumps(rows[-1]))
            np.save(OUT / f"curves_{run}_{fold.replace('->', '')}_{cfg}.npy", np.array(curves))
    np.savez(OUT / f"hits_{run}.npz", **{f"{f}|{c}|{k}": v for (f, c), (h, d) in hits.items()
                                           for k, v in (("h", h), ("d", d))},
             **{f"{f}|users": np.array([x for x in folds[f][1] if x in gt]) for f in folds})
    pd.DataFrame({"user_id": list(oof), "items": [" ".join(map(str, v)) for v in oof.values()]}) \
        .sort_values("user_id").to_parquet(OUT / f"oof_top20_{run}.parquet", index=False)
    summ = []
    for cfg in ("baseline", "e015"):
        H = np.concatenate([hits[(f, cfg)][0] for f in folds]); D = np.concatenate([hits[(f, cfg)][1] for f in folds])
        summ.append(dict(run=run, config=cfg, r20_oof=H.sum() / D.sum()))
    dH = np.concatenate([hits[(f, "e015")][0] - hits[(f, "baseline")][0] for f in folds])
    D = np.concatenate([hits[(f, "baseline")][1] for f in folds])
    delta, se = dH.sum() / D.sum(), np.sqrt(len(dH)) * dH.std() / D.sum()
    per_fold = {f: (hits[(f, "e015")][0] - hits[(f, "baseline")][0]).sum() / hits[(f, "baseline")][1].sum() for f in folds}
    log(f"OOF R@20 baseline {summ[0]['r20_oof']:.5f} | e015 {summ[1]['r20_oof']:.5f} | delta {delta:+.5f} "
        f"(paired SE {se:.5f}; per fold {', '.join(f'{k} {v:+.5f}' for k, v in per_fold.items())})")
    pd.DataFrame(rows).to_csv(OUT / f"e015_results_{run}.csv", index=False)
    res = dict(run=run, args=vars(a), feats_baseline=feats_b, feats_e015=feats_e, coverage=cov, cand_decision=decision,
               oof=summ, delta=delta, delta_se=se, delta_per_fold=per_fold,
               rounds={f"{k[0]} {k[1]}": v for k, v in rounds.items()})
    json.dump(res, open(OUT / f"e015_summary_{run}.json", "w"), indent=1, default=float)

    # ---------------- 3. final model (all users when n=0)
    t = time.time()
    R_final = int(round(1.1 * np.mean([rounds[(f, "e015")] for f in folds])))
    tr_all = np.unique(np.concatenate([v[0] for v in folds.values()]))
    models, _, _, _, _ = train_predict(ms, gt, feats_e, masks["e015"], tr_all, None, a.seeds, rounds=R_final)
    imp = importance(models, feats_e)
    imp.to_csv(OUT / f"importance_{run}.csv", index=False)
    log(f"final model: {len(tr_all)} users, {R_final} rounds, {len(models)} seed(s) ({time.time() - t:.0f}s); "
        f"top features: {imp.feature.head(10).tolist()}")
    res.update(final_rounds=R_final, final_users=int(len(tr_all)))
    del ms; gc.collect()

    # ---------------- 4. full scope -> submission
    if not a.no_submit:
        t = time.time()
        fp = CACHE / "e015_full"
        if (fp / "COMPLETE").exists():
            mf = R5.MergedStore(fp, CACHE / "e009_full")
            log(f"cached full scope: {len(mf.user_id):,} rows")
        else:
            mf = R5.build_scope(fp, train, np.arange(N_USERS), CACHE / "e009_full", e5.ials_factors("full", train), 1.0,
                                include_clip=decision["include_clip"])
        mask_f = R5.row_mask(mf.src, "e015", a.no_artifact, a.no_emb)
        preds = {}
        for s in range(0, N_USERS, 3000):
            r = mf.rows_of(np.arange(s, min(N_USERS, s + 3000))); r = r[mask_f[r]]
            F = mf.frame(feats_e, r)
            p = np.mean([m.predict(F) for m in models], 0)
            preds.update(RK.top20(mf.user_id[r], mf.item_id[r], p))
        sfx = ("_noart" if a.no_artifact else "") + ("_noemb" if a.no_emb else "") + \
              ("" if tag == "trall_evall" else f"_{tag}")
        out = ROOT / "submissions" / f"{date.today():%Y%m%d}_e015_full{sfx}.csv"
        write(preds, out, train, local_r20=summ[1]["r20_oof"] if tag == "trall_evall" else None,
              note=f"E015 {run}: OOF cross-fit R@20 all users (baseline E011b {summ[0]['r20_oof']:.5f})")
        log(f"wrote {out.relative_to(ROOT)} ({time.time() - t:.0f}s)")
        res.update(submission=str(out.relative_to(ROOT)))
    json.dump(res, open(OUT / f"e015_summary_{run}.json", "w"), indent=1, default=float)
    log(f"total {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
