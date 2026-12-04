"""E028: E023 (b) candidate expansion (+ bge centred-mean top-100, + file neighbours +-10) re-judged on the leak-free
E026 baseline. The extended seed-42 store (cache/e023_local_ext, built from fit only) gets the E026 fixed columns
recomputed on its rows (cache/e028_fix_s42ext); features = the 55 E015 features.

Commands
  fix                 E026 fixed columns (i_rating_number, i_average_rating, dup_partner) for the extended store
  oof --rep 1|2       seed-42 cross-fit, E018 C trainer, same seeds / rng as E027 (rep1 seeds 0 1 2 rng 7, rep2 3 4 5 rng 8)
  compare             vs E027 base_r1/base_r2 hits (same eval users and labels); pass = >= +0.0006 and both folds > 0
"""
import sys, json, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.data import load_train, PROC, N_USERS
from src.split import random_split, to_gt
from src import rerank_v5 as R5, rerank_v6 as R6, rerank_v7 as R7, rerank_v8 as R8, rerank_v11 as R11, \
    rerank_v12 as R12, rerank_v13 as R13, ranker as RK

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e028"
E027 = ROOT / "experiments" / "e027"
EXT, BASE_LOCAL, FIX = CACHE / "e023_local_ext", CACHE / "e009_local", CACHE / "e028_fix_s42ext"
log = R12.log
THRESH = 0.0006
REPS = {1: dict(seeds=[0, 1, 2], data_seed=7), 2: dict(seeds=[3, 4, 5], data_seed=8)}
FEATS = R6.feature_sets("e015", False)


def halves():
    perm = np.random.default_rng(0).permutation(N_USERS)
    return np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])


def cmd_fix(a):
    train = load_train()
    fit, _ = random_split(train, 0.2, seed=42)
    ms = R5.MergedStore(EXT, BASE_LOCAL)
    if not (FIX / "COMPLETE").exists():
        R13.save_fixed(FIX, ms, fit, 1.25)
    # sanity: on the rows shared with the old store the values equal cache/e026_fix_s42
    old = R5.MergedStore(CACHE / "e015_local_trall_evall", BASE_LOCAL)
    n_old = len(old.user_id)
    from src.data import N_ITEMS
    ke = np.asarray(ms.user_id).astype(np.int64) * N_ITEMS + np.asarray(ms.item_id)
    ko = np.asarray(old.user_id).astype(np.int64) * N_ITEMS + np.asarray(old.item_id)
    oi = np.argsort(ko); pos = np.searchsorted(ko[oi], ke); pos = np.minimum(pos, len(ko) - 1)
    hit = ko[oi][pos] == ke
    assert hit.sum() == n_old, (hit.sum(), n_old)
    res = {}
    for c in R13.FIX_FEATS:
        x = np.load(FIX / f"{c}.npy")[hit].astype(np.float64)
        y = np.load(CACHE / "e026_fix_s42" / f"{c}.npy")[oi[pos[hit]]].astype(np.float64)
        res[c] = float((np.isclose(x, y) | (np.isnan(x) & np.isnan(y))).mean())
    log(f"share equal to e026_fix_s42 on the {n_old:,} old rows: {res}")
    json.dump(dict(rows=int(len(ms.user_id)), old_rows=int(n_old), share_equal_old=res), open(OUT / "fix.json", "w"), indent=1)


def cmd_oof(a):
    t_all = time.time()
    rep = REPS[a.rep]; run = f"ext_r{a.rep}"
    log(f"E028 oof {run}: {rep}")
    train = load_train()
    _, val = random_split(train, 0.2, seed=42)
    gt = to_gt(val)
    ms = R12.ExtStore(EXT, BASE_LOCAL, [FIX]); mk = R11.row_mask(ms.src)
    hA, hB = halves()
    hits, rows = {}, []
    for fold, (tr, ev) in {"A->B": (hA, hB), "B->A": (hB, hA)}.items():
        t = time.time()
        ivu = R7.inner_val_users(tr, rep["seeds"])
        D = R7.Data7([(ms, mk, tr, ivu)], FEATS, presample_neg=300, seed=rep["data_seed"])
        models, R, curves = R8.train(D, tr, gt, rep["seeds"], "lambdarank", max_rounds=a.max_rounds)
        del D; gc.collect()
        np.save(OUT / f"curves_{run}_{fold.replace('->', '')}.npy", np.array(curves))
        preds = R6.predict(ms, mk, FEATS, ev, models)
        hits[fold] = RK.hits(preds, gt, ev)
        rows.append(dict(run=run, fold=fold, rounds=int(R), r20=float(hits[fold][0].sum() / hits[fold][1].sum()),
                         minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
        if fold == "A->B":
            g = np.mean([b.feature_importance("gain") for b in models], 0)
            imp = pd.DataFrame({"feature": FEATS, "gain": g}).sort_values("gain", ascending=False)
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


def compare(base_files, new_files, out_name):
    folds = ["A->B", "B->A"]
    zb = [np.load(f) for f in base_files]; zn = [np.load(f) for f in new_files]
    d = {f: zb[0][f"{f}|d"] for f in folds}
    for z in zb + zn:
        for f in folds:
            assert np.array_equal(z[f"{f}|d"], d[f])
    Hb = {f: np.mean([z[f"{f}|h"] for z in zb], 0) for f in folds}
    Hn = {f: np.mean([z[f"{f}|h"] for z in zn], 0) for f in folds}
    D0 = np.concatenate([d[f] for f in folds])
    oof = lambda H: float(np.concatenate([H[f] for f in folds]).sum() / D0.sum())
    dH = np.concatenate([Hn[f] - Hb[f] for f in folds])
    res = dict(base_files=[str(Path(f).relative_to(ROOT)) for f in base_files],
               new_files=[str(Path(f).relative_to(ROOT)) for f in new_files],
               base_each=[oof({f: z[f"{f}|h"] for f in folds}) for z in zb],
               new_each=[oof({f: z[f"{f}|h"] for f in folds}) for z in zn],
               base=oof(Hb), new=oof(Hn), delta=float(dH.sum() / D0.sum()),
               se=float(np.sqrt(len(dH)) * dH.std() / D0.sum()),
               per_fold={f: float((Hn[f] - Hb[f]).sum() / d[f].sum()) for f in folds},
               per_fold_base={f: float(Hb[f].sum() / d[f].sum()) for f in folds},
               per_fold_new={f: float(Hn[f].sum() / d[f].sum()) for f in folds})
    res["pass"] = bool(res["delta"] >= THRESH and all(v > 0 for v in res["per_fold"].values()))
    json.dump(res, open(OUT / out_name, "w"), indent=1)
    log(json.dumps(res, indent=1))
    return res


def cmd_compare(a):
    compare([E027 / "hits_base_r1.npz", E027 / "hits_base_r2.npz"], [OUT / "hits_ext_r1.npz", OUT / "hits_ext_r2.npz"],
            "compare.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fix", "oof", "compare"])
    ap.add_argument("--rep", type=int, choices=[1, 2], default=1)
    ap.add_argument("--max-rounds", type=int, default=R8.MAX_ROUNDS)
    a = ap.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    {"fix": cmd_fix, "oof": cmd_oof, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
