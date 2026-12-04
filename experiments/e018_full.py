"""E018: more training splits (0.1 hold-out seeds 101-104) and objective variants; final models only (judged on the LB,
which is computed on the whole test set). Code: src/rerank_v8.py (+ rerank_v7 stores / Data7).

Features / parameters = E017 B (E015 55 features, ranker.py defaults, seeds 0 1 2). MAX_ROUNDS 1500; rounds from the
inner 80/20 curve inside the training data, scored on the seed-101 0.1-split labels (E017 method).

Training sets
  C  0.2 splits seed 42, 7 + 0.1 splits seed 101-104      objectives: lambdarank (C), rank_xendcg (Cx), binary (Cb)
  D  0.1 splits seed 101-104                              lambdarank
Commands
  build                     stores of the 0.1 splits seed 103, 104 (as E017: scale 1/0.9)
  final --set C|D --objectives ...   one Data7 per set, one model per objective -> submission, test scores, models
  oof   --set C               cross-fit OOF on the seed-42 split (as E017 oof; report only)
  --presample N             negatives kept per (split, user) before training (default 300)
  --n N                     smoke test (N users per half; experiments/e018/smoke, nothing written elsewhere)
Outputs
  experiments/e018/          summary_<name>.json, curves, importance, logs
  data/processed/scores/e018_<name>.parquet   test candidate scores (user_id, item_id, score) of the full store
  data/processed/models/e018_<name>_m<k>.txt  LightGBM models (seed k)
  submissions/<date>_e018_<name>.csv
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
from src import rerank_v5 as R5, rerank_v6 as R6, rerank_v7 as R7, rerank_v8 as R8, ranker as RK
from src.submission import write

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e018"
SCORES, MODELS = PROC / "scores", PROC / "models"
log = R8.log
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
LOCAL, BASE_LOCAL = CACHE / "e015_local_trall_evall", CACHE / "e009_local"
FULL, BASE_FULL = CACHE / "e015_full", CACHE / "e009_full"
S7, BASE_S7 = CACHE / "e016_s7", CACHE / "e009_local_s7"
RATIO, R10_SEEDS, NEW_SEEDS = 0.1, (101, 102, 103, 104), (103, 104)
NAME = {("C", "lambdarank"): "C", ("C", "rank_xendcg"): "Cx", ("C", "binary"): "Cb", ("D", "lambdarank"): "D"}
N_SUB = 0


def halves():
    perm = np.random.default_rng(0).permutation(N_USERS)
    hA, hB = np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])
    if N_SUB:
        hA, hB = hA[:N_SUB], hB[:N_SUB]
    return hA, hB


def mask_of(ms):
    return R5.row_mask(ms.src, "e015", False)


def r20(h):
    return h[0].sum() / h[1].sum()


def r10_stores(train):
    out = {}
    for s in R10_SEEDS:
        path, base = R7.split_paths(s, RATIO)
        assert (path / "COMPLETE").exists(), f"{path.name} missing: run `build` first"
        _, val = random_split(train, RATIO, seed=s)
        out[s] = (R6.MergedStore(path, base), to_gt(val))
    return out


def build_data(st, users, seeds, which, feats, presample):
    """Part 0 = seed-101 split (curve labels; its inner-val users kept in full), then 102-104, then (C) seed 42, 7."""
    ivu = R7.inner_val_users(users, seeds)
    none = np.array([], np.int64)
    parts = []
    for k, s in enumerate(R10_SEEDS):
        ms = st[s][0]
        parts.append((ms, mask_of(ms), users, ivu if k == 0 else none))
    if which == "C":
        for p, b in ((LOCAL, BASE_LOCAL), (S7, BASE_S7)):
            ms = R6.MergedStore(p, b)
            parts.append((ms, mask_of(ms), users, none))
    t = time.time()
    D = R7.Data7(parts, feats, presample_neg=presample)
    log(f"  training data: {len(D.y):,} rows, {int(D.y.sum()):,} positives, {len(np.unique(D.q)):,} queries "
        f"({time.time() - t:.0f}s)")
    return D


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


# ---------------------------------------------------------------- final
def cmd_final(a):
    t_all = time.time()
    log(f"E018 final {a.set}: {vars(a)}")
    train = load_train()
    feats = R6.feature_sets("e015", False)
    st = r10_stores(train)
    allu = np.arange(N_USERS) if not N_SUB else np.unique(np.concatenate(halves()))
    D = build_data(st, allu, a.seeds, a.set, feats, a.presample)
    gt101 = st[R10_SEEDS[0]][1]
    full = R6.MergedStore(FULL, BASE_FULL); mk_full = mask_of(full)
    for obj in a.objectives:
        name = NAME[(a.set, obj)]
        t = time.time()
        log(f"[{name}] objective {obj}")
        models, R, curves = R8.train(D, allu, gt101, a.seeds, obj, max_rounds=a.max_rounds)
        np.save(OUT / f"curves_{name}_final.npy", np.array(curves))
        m = np.mean(curves, 0)
        log(f"[{name}] {R} rounds (mean curve at R {m[R // RK.STEP - 1]:.5f}, max {m.max():.5f}; "
            f"training {(time.time() - t) / 60:.1f} min)")
        g = np.mean([b.feature_importance("gain") for b in models], 0)
        imp = pd.DataFrame({"feature": feats, "gain": g}).sort_values("gain", ascending=False)
        imp["gain_share"] = imp.gain / imp.gain.sum()
        imp.to_csv(OUT / f"importance_{name}.csv", index=False)
        S = R8.score_all(full, mk_full, feats, allu, models)
        preds = R8.top20_of(S)
        res = dict(name=name, set=a.set, objective=obj, seeds=a.seeds, presample=a.presample, max_rounds=a.max_rounds,
                   rounds=int(R), curve_at_rounds=float(m[R // RK.STEP - 1]), curve_max=float(m.max()),
                   train_rows=int(len(D.y)), minutes=round((time.time() - t) / 60, 1),
                   top_features=imp.feature.head(10).tolist())
        if N_SUB:
            log(f"smoke [{name}]: {len(preds)} users scored, {len(S):,} rows")
        else:
            SCORES.mkdir(parents=True, exist_ok=True)
            S.to_parquet(SCORES / f"e018_{name}.parquet", index=False)
            R8.save_models(models, MODELS, f"e018_{name}")
            f = ROOT / "submissions" / f"{date.today():%Y%m%d}_e018_{name}.csv"
            write(preds, f, train, local_r20=float("nan"),
                  note=f"E018 {name}: final model only (no OOF), {obj}, {R} rounds, seeds {a.seeds}")
            res["submission"] = str(f.relative_to(ROOT))
            log(f"[{name}] wrote {res['submission']}, scores data/processed/scores/e018_{name}.parquet")
        json.dump(res, open(OUT / f"summary_{name}.json", "w"), indent=1, default=float)
        del models, S; gc.collect()
    log(f"total {(time.time() - t_all) / 60:.1f} min")


# ---------------------------------------------------------------- oof (report only)
def cmd_oof(a):
    t_all = time.time()
    log(f"E018 oof {a.set}: {vars(a)}")
    train = load_train()
    _, val42 = random_split(train, 0.2, seed=42)
    gt42 = to_gt(val42)
    feats = R6.feature_sets("e015", False)
    st = r10_stores(train)
    gt101 = st[R10_SEEDS[0]][1]
    loc = R6.MergedStore(LOCAL, BASE_LOCAL); mk_loc = mask_of(loc)
    hA, hB = halves()
    hits, rounds, rows = {}, {}, []
    name = NAME[(a.set, "lambdarank")]
    for fold, (tr, ev) in {"A->B": (hA, hB), "B->A": (hB, hA)}.items():
        t = time.time()
        D = build_data(st, tr, a.seeds, a.set, feats, a.presample)
        models, R, curves = R8.train(D, tr, gt101, a.seeds, "lambdarank", max_rounds=a.max_rounds)
        del D; gc.collect()
        np.save(OUT / f"curves_{name}_oof_{fold.replace('->', '')}.npy", np.array(curves))
        preds = R6.predict(loc, mk_loc, feats, ev, models)
        hits[fold] = RK.hits(preds, gt42, ev); rounds[fold] = R
        rows.append(dict(name=name, fold=fold, rounds=R, r20=r20(hits[fold]), minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
        del models; gc.collect()
    H = np.concatenate([hits[f][0] for f in hits]); Dn = np.concatenate([hits[f][1] for f in hits])
    res = dict(name=name, oof=H.sum() / Dn.sum(), per_fold={f: r20(h) for f, h in hits.items()}, rounds=rounds)
    if not N_SUB:
        for ref, fz in (("E016", ROOT / "experiments/e016/hits_e015_x7.npz"), ("E017B", ROOT / "experiments/e017/hits_r10_e016.npz")):
            z = np.load(fz)
            dH = np.concatenate([hits[f][0] - z[f"{f}|h"] for f in hits]); D0 = np.concatenate([z[f"{f}|d"] for f in hits])
            res[f"delta_vs_{ref}"] = dH.sum() / D0.sum(); res[f"se_vs_{ref}"] = np.sqrt(len(dH)) * dH.std() / D0.sum()
            log(f"OOF {res['oof']:.5f} vs {ref}: {res[f'delta_vs_{ref}']:+.5f} (paired SE {res[f'se_vs_{ref}']:.5f})")
        np.savez(OUT / f"hits_{name}_oof.npz", **{f"{f}|{k}": v for f, (h, d) in hits.items() for k, v in (("h", h), ("d", d))})
    pd.DataFrame(rows).to_csv(OUT / f"results_{name}_oof.csv", index=False)
    json.dump(res, open(OUT / f"summary_{name}_oof.json", "w"), indent=1, default=float)
    log(f"total {(time.time() - t_all) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "final", "oof"])
    ap.add_argument("--set", choices=["C", "D"], default="C")
    ap.add_argument("--objectives", nargs="+", default=["lambdarank"], choices=["lambdarank", "rank_xendcg", "binary"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--presample", type=int, default=300)
    ap.add_argument("--max-rounds", type=int, default=R8.MAX_ROUNDS)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    global N_SUB, OUT
    N_SUB = a.n
    OUT = OUT / "smoke" if a.n else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    {"build": cmd_build, "final": cmd_final, "oof": cmd_oof}[a.cmd](a)


if __name__ == "__main__":
    main()
