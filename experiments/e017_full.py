"""E017: train the ranker on rows whose features come from 90%-of-train histories (0.1 hold-out splits), closer to
the serving store (100% of train) than the 80% stores used so far. Code: src/rerank_v7.py.

Hypothesis (E016 report): LB/OOF fell 1.114 -> 1.084 -> 1.076; OOF gains reach the LB at ~60%. The ranker learns on
features of an 80% history and is served features of the full history.

Training sets (features / parameters = E016 main submission: E015 55 features, ranker.py defaults, seeds 0 1 2):
  A  rows of the two 0.1 splits (seed 101, 102)
  B  A + the E016 rows (0.2 splits seed 42 and seed 7)
Rounds: inner 80/20 curve inside the training users, scored on the labels of the seed-101 0.1 split (main store) for
both A and B; inner-val users' rows of every split are left out of inner training (rerank_v6.curve).

Commands
  build            stores of random_split(train, 0.1, seed) for seed 101, 102 (data/processed/cache/e017_r10s<seed>,
                   e009_local_r10s<seed>; scale 1/0.9)
  oof   --set A|B  reference OOF on the seed-42 split: half B evaluated (seed-42 store = 80% features) by a model
                   trained on half-A users' rows of the training set (and vice versa). Paired vs E016 (e015_x7).
                   The evaluation features (80%) differ from A's training features (90%), so the OOF may understate A;
                   the decision is made on the LB.
  final --set A|B  all users -> serve the full store -> submission (local_r20 = the set's OOF; run oof first)
  --n N            smoke test: N users per half (writes to experiments/e017/smoke, no submission file)
Outputs: experiments/e017/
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
from src import rerank_v5 as R5, rerank_v6 as R6, rerank_v7 as R7, ranker as RK
from src.submission import write

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e017"
OUT.mkdir(exist_ok=True)
log = R7.log
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
LOCAL, BASE_LOCAL = CACHE / "e015_local_trall_evall", CACHE / "e009_local"
FULL, BASE_FULL = CACHE / "e015_full", CACHE / "e009_full"
S7, BASE_S7 = CACHE / "e016_s7", CACHE / "e009_local_s7"
RATIO, NEW_SEEDS = 0.1, (101, 102)
RUN = {"A": "r10", "B": "r10_e016"}
N_SUB = 0


def halves():
    perm = np.random.default_rng(0).permutation(N_USERS)  # E007-E016 halves
    hA, hB = np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])
    if N_SUB:
        hA, hB = hA[:N_SUB], hB[:N_SUB]
    return hA, hB


def folds():
    hA, hB = halves()
    return {"A->B": (hA, hB), "B->A": (hB, hA)}


def r20(h):
    return h[0].sum() / h[1].sum()


def mask_of(ms):
    return R5.row_mask(ms.src, "e015", False)


def new_stores(train):
    """{seed: (MergedStore, gt)} of the 0.1 splits (must be built)."""
    out = {}
    for s in NEW_SEEDS:
        path, base = R7.split_paths(s, RATIO)
        assert (path / "COMPLETE").exists(), f"{path.name} missing: run `build` first"
        _, val = random_split(train, RATIO, seed=s)
        out[s] = (R6.MergedStore(path, base), to_gt(val))
    return out


def parts_of(st, users, seeds, which):
    """Training parts; part 0 = seed-101 split (curve labels), its inner-val users kept with every candidate row."""
    ivu = R7.inner_val_users(users, seeds)
    ms101 = st[NEW_SEEDS[0]][0]
    parts = [(ms101, mask_of(ms101), users, ivu)]
    for s in NEW_SEEDS[1:]:
        ms = st[s][0]
        parts.append((ms, mask_of(ms), users, np.array([], np.int64)))
    if which == "B":
        for p, b in ((LOCAL, BASE_LOCAL), (S7, BASE_S7)):
            ms = R6.MergedStore(p, b)
            parts.append((ms, mask_of(ms), users, np.array([], np.int64)))
    return parts


def train_set(st, users, seeds, which, feats):
    t = time.time()
    D = R7.Data7(parts_of(st, users, seeds, which), feats)
    log(f"  training data: {len(D.y):,} rows, {int(D.y.sum()):,} positives, "
        f"{len(np.unique(D.q)):,} queries ({time.time() - t:.0f}s)")
    gt101 = st[NEW_SEEDS[0]][1]
    models, R, curves = R6.train(D, users, gt101, seeds)
    del D; gc.collect()
    return models, R, curves


# ---------------------------------------------------------------- build
def cmd_build(a):
    train = load_train()
    for s in NEW_SEEDS:
        t = time.time()
        ms, val = R7.build_split(train, s, RATIO, e5.ials_factors, LOCAL)
        mk = mask_of(ms)
        log(f"{R7.split_tag(s, RATIO)}: {len(ms.user_id):,} rows, val {len(val):,} pairs, "
            f"coverage {ms.label[mk].sum() / len(val):.4f} ({mk.sum() / N_USERS:.0f} cands/user) "
            f"({(time.time() - t) / 60:.1f} min)")


# ---------------------------------------------------------------- oof
def cmd_oof(a):
    t_all = time.time()
    run = RUN[a.set]
    log(f"E017 oof {run}: {vars(a)}")
    train = load_train()
    _, val42 = random_split(train, 0.2, seed=42)
    gt42 = to_gt(val42)
    feats = R6.feature_sets("e015", False)
    st = new_stores(train)
    loc = R6.MergedStore(LOCAL, BASE_LOCAL); mk_loc = mask_of(loc)
    hits, rounds, rows, oof = {}, {}, [], {}
    for fold, (tr, ev) in folds().items():
        t = time.time()
        models, R, curves = train_set(st, tr, a.seeds, a.set, feats)
        np.save(OUT / f"curves_{run}_{fold.replace('->', '')}.npy", np.array(curves))
        preds = R6.predict(loc, mk_loc, feats, ev, models)
        hits[fold] = RK.hits(preds, gt42, ev); rounds[fold] = R; oof.update(preds)
        rows.append(dict(run=run, fold=fold, rounds=R, r20=r20(hits[fold]), minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
        del models; gc.collect()
    H = np.concatenate([hits[f][0] for f in hits]); Dn = np.concatenate([hits[f][1] for f in hits])
    res = dict(run=run, set=a.set, args=vars(a), feats=feats, oof=H.sum() / Dn.sum(),
               per_fold={f: r20(h) for f, h in hits.items()}, rounds=rounds)
    if not N_SUB:
        z = np.load(ROOT / "experiments" / "e016" / "hits_e015_x7.npz")
        dH = np.concatenate([hits[f][0] - z[f"{f}|h"] for f in hits]); D0 = np.concatenate([z[f"{f}|d"] for f in hits])
        res.update(ref="e016 e015_x7", ref_oof=float(sum(z[f"{f}|h"].sum() for f in hits) / D0.sum()),
                   delta=dH.sum() / D0.sum(), delta_se=np.sqrt(len(dH)) * dH.std() / D0.sum(),
                   delta_per_fold={f: (hits[f][0] - z[f"{f}|h"]).sum() / z[f"{f}|d"].sum() for f in hits})
        log(f"OOF {res['oof']:.5f} vs E016 {res['ref_oof']:.5f}: {res['delta']:+.5f} (paired SE {res['delta_se']:.5f}; "
            f"{', '.join(f'{k} {v:+.5f}' for k, v in res['delta_per_fold'].items())})")
    else:
        log(f"OOF {res['oof']:.5f} (smoke)")
    np.savez(OUT / f"hits_{run}.npz", **{f"{f}|{k}": v for f, (h, d) in hits.items() for k, v in (("h", h), ("d", d))})
    pd.DataFrame({"user_id": list(oof), "items": [" ".join(map(str, v)) for v in oof.values()]}) \
        .sort_values("user_id").to_parquet(OUT / f"oof_top20_{run}.parquet", index=False)
    pd.DataFrame(rows).to_csv(OUT / f"results_{run}.csv", index=False)
    json.dump(res, open(OUT / f"summary_{run}.json", "w"), indent=1, default=float)
    log(f"total {(time.time() - t_all) / 60:.1f} min")


# ---------------------------------------------------------------- final
def cmd_final(a):
    t_all = time.time()
    run = RUN[a.set]
    log(f"E017 final {run}: {vars(a)}")
    sp = OUT / f"summary_{run}.json"
    res = json.load(open(sp)) if sp.exists() else {}
    if "oof" not in res and not N_SUB:
        raise SystemExit(f"run `oof --set {a.set}` first (submission needs its local score)")
    train = load_train()
    feats = R6.feature_sets("e015", False)
    st = new_stores(train)
    allu = np.arange(N_USERS) if not N_SUB else np.unique(np.concatenate(halves()))
    models, R, curves = train_set(st, allu, a.seeds, a.set, feats)
    np.save(OUT / f"curves_{run}_final.npy", np.array(curves))
    log(f"final: {R} rounds (inner curve on all users)")
    g = np.mean([m.feature_importance("gain") for m in models], 0)
    imp = pd.DataFrame({"feature": feats, "gain": g}).sort_values("gain", ascending=False)
    imp["gain_share"] = imp.gain / imp.gain.sum()
    imp.to_csv(OUT / f"importance_{run}.csv", index=False)
    log(f"top features {imp.feature.head(10).tolist()}")
    full = R6.MergedStore(FULL, BASE_FULL)
    preds = R6.predict(full, mask_of(full), feats, allu, models)
    res.update(final_rounds=R, final_minutes=round((time.time() - t_all) / 60, 1))
    if N_SUB:
        log(f"smoke: predicted {len(preds)} users on the full store, no file written")
    else:
        pd.DataFrame({"user_id": list(preds), "items": [" ".join(map(str, v)) for v in preds.values()]}) \
            .sort_values("user_id").to_parquet(OUT / f"test_top20_{run}.parquet", index=False)
        f = ROOT / "submissions" / f"{date.today():%Y%m%d}_e017_{run}.csv"
        write(preds, f, train, local_r20=res["oof"],
              note=f"E017 {run}: OOF ref (seed-42 cross-fit, 80% eval features), seeds {a.seeds}, {R} rounds")
        log(f"wrote {f.relative_to(ROOT)}")
        res["submission"] = str(f.relative_to(ROOT))
    json.dump(res, open(sp, "w"), indent=1, default=float)
    log(f"total {(time.time() - t_all) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "oof", "final"])
    ap.add_argument("--set", choices=["A", "B"], default="A")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n", type=int, default=0, help="users per half (smoke test); 0 = all")
    a = ap.parse_args()
    global N_SUB, OUT
    N_SUB = a.n
    if a.n:
        OUT = OUT / "smoke"; OUT.mkdir(exist_ok=True)
    {"build": cmd_build, "oof": cmd_oof, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
