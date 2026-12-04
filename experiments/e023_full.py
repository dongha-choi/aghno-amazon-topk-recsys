"""E023 step 1: effect of candidate expansion (and time-window features) measured with a clean seed-42-only cross-fit
OOF. Code: src/rerank_v11.py.

Why seed 42 only: the extra splits of E016-E018 (seed 7, 0.1 splits) build features from histories that contain the
evaluation users' seed-42 held-out pairs, so multi-split OOFs can be optimistic. Here the ranker trains on the seed-42
store only (half-A users -> half-B evaluated, and vice versa; E015 style).

Variants (E018 C features/parameters: E015 55 feats, ranker.py defaults, lambdarank, MAX_ROUNDS 1500, rounds from the
inner 80/20 curve on seed-42 labels, seeds 0 1 2, presample 300):
  a  current candidates (e015_local_trall_evall), 55 feats
  b  extended candidates (+ bge centred-mean top-100, + file neighbours +-10 items), 55 feats
  c  b + tw7_sum, tw7_max (E022 7-day co-purchase similarity, fit only)
Commands
  extend          build the extended store data/processed/cache/e023_local_ext (old store only read) + tw features
  check [--n N]   recompute the new-pair feature path on N users' existing new__ rows of the old store and compare
  oof --variant a|b|c
  compare         deltas vs a, paired SE, per-fold deltas, verdict (>= +0.0006 and both folds > 0)
  --n N           smoke test (N users per half; experiments/e023/smoke)
Outputs: experiments/e023/
"""
import sys, json, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import importlib.util

from src.data import load_train, PROC, N_USERS, N_ITEMS
from src.split import random_split, to_gt
from src import rerank_v4 as R4, rerank_v5 as R5, rerank_v6 as R6, rerank_v7 as R7, rerank_v8 as R8, \
    rerank_v11 as R11, ranker as RK
from src.artifact import file_user_order

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e023"
log = R11.log
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
LOCAL, BASE_LOCAL = CACHE / "e015_local_trall_evall", CACHE / "e009_local"
EXT = CACHE / "e023_local_ext"
SCALE = 1.25
THRESH = 0.0006
N_SUB = 0


def halves():
    perm = np.random.default_rng(0).permutation(N_USERS)
    hA, hB = np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])
    if N_SUB:
        hA, hB = hA[:N_SUB], hB[:N_SUB]
    return hA, hB


def split42():
    train = load_train()
    fit, val = random_split(train, 0.2, seed=42)
    return train, fit, val


def coverage(ms, mask, val):
    lab = ms.label[mask]
    return float(lab.sum() / len(val)), float(mask.sum() / N_USERS)


# ---------------------------------------------------------------- extend
def cmd_extend(a):
    t = time.time()
    _, fit, val = split42()
    UV = e5.ials_factors("seed42", fit)
    old = R5.MergedStore(LOCAL, BASE_LOCAL)
    res = {}
    res["old_coverage"], res["old_cands_per_user"] = coverage(old, R5.row_mask(old.src, "e015"), val)
    users = np.arange(N_USERS)
    L = R11.meanc_topk(fit, 100)
    k_meanc = R11.list_keys(users, L)
    k_nb = R11.file_nb_keys(fit, 10)
    log(f"lists: meanc {len(k_meanc):,} pairs, nb10 {len(k_nb):,} pairs ({time.time() - t:.0f}s)")
    vk = np.unique(R11.keys(val.user_id, val.item_id))
    okey = R11.keys(old.user_id, old.item_id)
    for name, k in (("meanc100", k_meanc), ("nb10", k_nb)):
        new = ~np.isin(k, okey)
        res[f"{name}_new_per_user"] = float(new.sum() / N_USERS)
        res[f"{name}_extra_coverage"] = float(np.isin(k[new], vk).sum() / len(val))
    del old; gc.collect()
    if not (EXT / "COMPLETE").exists():
        res["extend"] = R11.extend_store(LOCAL, BASE_LOCAL, EXT, fit, UV, SCALE, val,
                                         {R11.BIT_MEANC: k_meanc, R11.BIT_NB10: k_nb})
    ms = R5.MergedStore(EXT, BASE_LOCAL)
    res["ext_coverage"], res["ext_cands_per_user"] = coverage(ms, R11.row_mask(ms.src), val)
    if not (EXT / "tw7_max.npy").exists():
        tt = time.time()
        W, npairs = R11.tw_matrix(fit, 7)
        log(f"W7: {npairs:,} within-user pairs <= 7 days, nnz {W.nnz:,}")
        for c, v in R11.tw_features(ms.user_id, ms.item_id, fit, W).items():
            np.save(EXT / f"{c}.npy", v)
        log(f"tw features ({time.time() - tt:.0f}s)")
    F = ms.frame(R11.TIME_FEATS)
    lab = ms.label.astype(bool)
    res["tw7_nonzero_share"] = float((F.tw7_sum > 0).mean())
    res["tw7_nonzero_share_pos"] = float((F.tw7_sum[lab] > 0).mean())
    res["minutes"] = round((time.time() - t) / 60, 1)
    json.dump(res, open(OUT / "extend.json", "w"), indent=1)
    log(json.dumps(res, indent=1))


# ---------------------------------------------------------------- check
def cmd_check(a):
    """The new-pair code path of rerank_v11 reproduces the old store's new__ / merged values on its own new rows."""
    _, fit, val = split42()
    UV = e5.ials_factors("seed42", fit)
    old = R5.MergedStore(LOCAL, BASE_LOCAL)
    users = np.sort(np.random.default_rng(1).choice(N_USERS, a.n or 300, replace=False))
    r = old.rows_of(users); r = r[np.asarray(old.base_idx[r]) < 0]
    P = pd.DataFrame({"user_id": old.user_id[r], "item_id": old.item_id[r]})
    smooth = R11.e009_new(P, fit, UV, SCALE, file_user_order())
    m = R11.merged_new(P, fit); m.update(smooth)
    ref = old.frame([c for c in R4.E009_COLS if c != "nb_pct"] + R11.MERGED_COLS, r)
    rows = []
    for c in ref.columns:
        x = P[c].to_numpy(np.float64) if c in P else np.asarray(m[c], np.float64)
        y = ref[c].to_numpy(np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        rows.append(dict(feature=c, max_abs_diff=float(np.abs(x[ok] - y[ok]).max()) if ok.any() else 0.0,
                         nan_mismatch=int((np.isfinite(x) != np.isfinite(y)).sum())))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "check_new_pairs.csv", index=False)
    log(f"check on {len(r):,} new rows of {len(users)} users:\n{D.to_string(index=False)}")


# ---------------------------------------------------------------- oof
def store_of(variant):
    if variant == "a":
        ms = R5.MergedStore(LOCAL, BASE_LOCAL)
        return ms, R5.row_mask(ms.src, "e015"), R6.feature_sets("e015", False)
    ms = R5.MergedStore(EXT, BASE_LOCAL)
    feats = R6.feature_sets("e015", False) + (R11.TIME_FEATS if variant == "c" else [])
    return ms, R11.row_mask(ms.src), feats


def cmd_oof(a):
    t_all = time.time()
    v = a.variant
    log(f"E023 oof {v}: {vars(a)}")
    _, fit, val = split42()
    gt = to_gt(val)
    ms, mk, feats = store_of(v)
    hA, hB = halves()
    hits, rounds, rows = {}, {}, []
    for fold, (tr, ev) in {"A->B": (hA, hB), "B->A": (hB, hA)}.items():
        t = time.time()
        ivu = R7.inner_val_users(tr, a.seeds)
        D = R7.Data7([(ms, mk, tr, ivu)], feats, presample_neg=a.presample)
        log(f"  [{fold}] training data: {len(D.y):,} rows, {int(D.y.sum()):,} positives")
        models, R, curves = R8.train(D, tr, gt, a.seeds, "lambdarank", max_rounds=a.max_rounds)
        del D; gc.collect()
        np.save(OUT / f"curves_{v}_{fold.replace('->', '')}.npy", np.array(curves))
        preds = R6.predict(ms, mk, feats, ev, models)
        hits[fold] = RK.hits(preds, gt, ev); rounds[fold] = int(R)
        rows.append(dict(variant=v, fold=fold, rounds=int(R), r20=float(hits[fold][0].sum() / hits[fold][1].sum()),
                         minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
        if fold == "A->B":
            g = np.mean([b.feature_importance("gain") for b in models], 0)
            imp = pd.DataFrame({"feature": feats, "gain": g}).sort_values("gain", ascending=False)
            imp["gain_share"] = imp.gain / imp.gain.sum()
            imp.to_csv(OUT / f"importance_{v}.csv", index=False)
        del models; gc.collect()
    H = np.concatenate([hits[f][0] for f in hits]); Dn = np.concatenate([hits[f][1] for f in hits])
    res = dict(variant=v, n_feats=len(feats), oof=float(H.sum() / Dn.sum()),
               per_fold={f: float(h[0].sum() / h[1].sum()) for f, h in hits.items()}, rounds=rounds,
               minutes=round((time.time() - t_all) / 60, 1))
    np.savez(OUT / f"hits_{v}.npz", **{f"{f}|{k}": x for f, (h, d) in hits.items() for k, x in (("h", h), ("d", d))})
    pd.DataFrame(rows).to_csv(OUT / f"results_{v}.csv", index=False)
    json.dump(res, open(OUT / f"summary_{v}.json", "w"), indent=1)
    log(f"OOF {v}: {res['oof']:.5f} {res['per_fold']} (total {res['minutes']} min)")


# ---------------------------------------------------------------- compare
def cmd_compare(a):
    z = {v: np.load(OUT / f"hits_{v}.npz") for v in "abc" if (OUT / f"hits_{v}.npz").exists()}
    folds = ["A->B", "B->A"]
    D0 = np.concatenate([z["a"][f"{f}|d"] for f in folds])
    rows = []
    for v in z:
        H = np.concatenate([z[v][f"{f}|h"] for f in folds])
        row = dict(variant=v, oof=H.sum() / D0.sum())
        if v != "a":
            dH = H - np.concatenate([z["a"][f"{f}|h"] for f in folds])
            row.update(delta=dH.sum() / D0.sum(), se=np.sqrt(len(dH)) * dH.std() / D0.sum())
            for f in folds:
                row[f"delta_{f}"] = (z[v][f"{f}|h"] - z["a"][f"{f}|h"]).sum() / z["a"][f"{f}|d"].sum()
            row["pass"] = bool(row["delta"] >= THRESH and all(row[f"delta_{f}"] > 0 for f in folds))
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "compare.csv", index=False)
    verdict = "2단계 진행 권장" if T.get("pass", pd.Series([False])).fillna(False).any() else "기각"
    json.dump(dict(verdict=verdict, threshold=THRESH, table=T.to_dict("records")), open(OUT / "compare.json", "w"),
              indent=1, default=float)
    log(f"\n{T.to_string(index=False)}\nverdict: {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extend", "check", "oof", "compare"])
    ap.add_argument("--variant", choices=["a", "b", "c"], default="a")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--presample", type=int, default=300)
    ap.add_argument("--max-rounds", type=int, default=R8.MAX_ROUNDS)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    global N_SUB, OUT
    if a.cmd in ("oof", "compare"):
        N_SUB = a.n
        OUT = OUT / "smoke" if a.n else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    {"extend": cmd_extend, "check": cmd_check, "oof": cmd_oof, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
