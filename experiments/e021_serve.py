"""E021: serving-feature distribution alignment. Code: src/rerank_v10.py.

Problem (E016-E018): the ranker is trained on rows whose features come from 80-90% train histories, but served on
features of the whole train (C: LB/OOF 1.068). Here the serving side is moved to the training distribution instead:
the saved E018 C models (no retraining) score two serving stores built from 90% random subsets of train
(random_split(train, 0.1, seed) for seed 201, 202; same code and scale 1/0.9 as the 0.1-split training rows). The
removed 10% are purchases, so they are filtered out (seen = train 100%).

Commands
  build  [--seeds 201 202]   serving stores (data/processed/cache/e021_serve_s<seed>, e009_serve_s<seed>)
  serve                       C models on both stores -> per-store scores -> per-(user, item) mean of the raw scores
                              -> file 1 (submissions/<date>_e021_serve90.csv); tools/blend.py rank average of
                              (file-1 scores + e018_C full-store scores) -> file 2 (<date>_e021_serve90_C.csv);
                              items/user differing from the C submission
  shift  [--users 3000]       E016 SMD vs the 0.1-split training rows (seed 101 store) on the same users:
                              C full serving store, serving stores 201 / 202, and the seed-102 training store
                              (noise floor: another 90% subset of the same kind)
  --n N                       smoke test on the first N users (experiments/e021/smoke, no submission file)
Outputs: experiments/e021/ (serve.json, diff.csv, shift_smd.csv, shift_summary.csv, logs),
         data/processed/scores/e021_serve_s<seed>.parquet, e021_serve90.parquet, e021_serve90_C.parquet
"""
import sys, json, time, argparse, gc
import importlib.util
from datetime import date
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.data import load_train, PROC, N_USERS
from src import rerank_v5 as R5, rerank_v6 as R6, rerank_v7 as R7, rerank_v8 as R8, rerank_v10 as R10, ranker as RK
from src.submission import write
from src.split import random_split

CACHE, SCORES, MODELS = PROC / "cache", PROC / "scores", PROC / "models"
OUT = ROOT / "experiments" / "e021"
log = R10.log
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
spec = importlib.util.spec_from_file_location("blend", ROOT / "tools" / "blend.py")
BL = importlib.util.module_from_spec(spec); spec.loader.exec_module(BL)
LOCAL = CACHE / "e015_local_trall_evall"
FULL, BASE_FULL = CACHE / "e015_full", CACHE / "e009_full"
SEEDS = (201, 202)
MODEL = "e018_C"
N_SUB = 0


def mask_of(ms):
    return R5.row_mask(ms.src, "e015", False)


def users_all():
    return np.arange(N_SUB) if N_SUB else np.arange(N_USERS)


def serve_store(seed):
    path, base = R10.serve_paths(seed)
    assert (path / "COMPLETE").exists(), f"{path.name} missing: run `build` first"
    return R6.MergedStore(path, base)


def diff(a, b):
    return BL.diff_per_user(a, b)


# ---------------------------------------------------------------- build
def cmd_build(a):
    train = load_train()
    for s in a.seeds:
        t = time.time()
        ms, removed = R10.build_serve(train, s, e5.ials_factors, LOCAL)
        mk = mask_of(ms)
        log(f"serve s{s}: {len(ms.user_id):,} rows, removed {len(removed):,} pairs "
            f"(removed items among candidates {ms.label[mk].sum() / len(removed):.4f}, {mk.sum() / N_USERS:.0f} cands/user "
            f"before the seen filter) ({(time.time() - t) / 60:.1f} min)")


# ---------------------------------------------------------------- serve
def cmd_serve(a):
    t_all = time.time()
    train = load_train()
    feats = R6.feature_sets("e015", False)
    models = R8.load_models(MODELS, MODEL)
    assert len(models) == 3, f"{MODEL}: {len(models)} model files"
    log(f"E021 serve: {MODEL} ({len(models)} models, {models[0].num_trees()} trees each), {len(feats)} feats")
    users = users_all()
    dst = OUT if N_SUB else SCORES
    res, frames, single = dict(model=MODEL, seeds=list(SEEDS), n_users=int(len(users))), [], {}
    for s in SEEDS:
        t = time.time()
        ms = serve_store(s)
        mk = mask_of(ms); seen = R10.seen_mask(ms, train)
        # reference only: R@20 of the removed 10% before the seen filter. Leaky (those items were held-out positives
        # or training history of the C training splits), so it only shows the store/model pipeline works.
        S_all = R8.score_all(ms, mk, feats, users, models)
        lab = ms.label[np.concatenate([(lambda r: r[mk[r]])(ms.rows_of(users[c:c + 3000]))
                                       for c in range(0, len(users), 3000)])]
        assert len(lab) == len(S_all)
        p_all = R8.top20_of(S_all)
        _, removed = random_split(train, R10.RATIO, seed=s)
        gt = removed[removed.user_id.isin(users)].groupby("user_id")["item_id"].apply(list).to_dict()
        h, d = RK.hits(p_all, gt, users)
        keep = ~np.isin(R10.keys_of(S_all.user_id, S_all.item_id), R10.keys_of(train.user_id, train.item_id))
        S = S_all[keep].reset_index(drop=True)
        del S_all, p_all; gc.collect()
        single[s] = R8.top20_of(S)
        S.to_parquet(dst / f"e021_serve_s{s}.parquet", index=False)
        res[f"s{s}"] = dict(rows_scored=int(keep.size), rows_after_seen_filter=int(keep.sum()),
                            removed_rows_dropped=int((~keep).sum()), removed_pairs=int(sum(len(v) for v in gt.values())),
                            removed_in_candidates=float(lab.sum() / max(sum(len(v) for v in gt.values()), 1)),
                            leaky_ref_r20_removed=float(h.sum() / d.sum()), minutes=round((time.time() - t) / 60, 1))
        log(f"s{s}: {json.dumps(res[f's{s}'])}")
        frames.append(S)
        del ms, mk, seen; gc.collect()

    # file 1: per-(user, item) mean of the two raw scores
    A = R10.average(frames)
    del frames; gc.collect()
    p1 = R8.top20_of(A)
    in_both = _share_in_both(A, p1)
    A[["user_id", "item_id", "score"]].to_parquet(dst / "e021_serve90.parquet", index=False)

    # C reference (full store, train 100% features)
    C = pd.read_parquet(SCORES / f"{MODEL}.parquet")
    if N_SUB:
        C = C[C.user_id < N_SUB].reset_index(drop=True)
    pc = R8.top20_of(C)

    # file 2: tools/blend.py rank average of (file-1 scores + C scores)
    B = BL.blend([str(dst / "e021_serve90.parquet"), str(SCORES / f"{MODEL}.parquet")], "rank")
    if N_SUB:
        B = B[B.user_id < N_SUB].reset_index(drop=True)
    p2 = BL.top20_of(B)
    B.to_parquet(dst / "e021_serve90_C.parquet", index=False)

    rows = [dict(a="file1 serve90 (s201+s202 mean)", b="C", diff=diff(p1, pc)),
            dict(a="file2 serve90 + C rank", b="C", diff=diff(p2, pc)),
            dict(a="file2 serve90 + C rank", b="file1", diff=diff(p2, p1)),
            dict(a="s201 single", b="C", diff=diff(single[201], pc)),
            dict(a="s202 single", b="C", diff=diff(single[202], pc)),
            dict(a="s201 single", b="s202 single", diff=diff(single[201], single[202])),
            dict(a="file1", b="s201 single", diff=diff(p1, single[201]))]
    D = pd.DataFrame(rows); D["diff"] = D["diff"].round(3)
    D.to_csv(OUT / "diff.csv", index=False)
    log("items/user differing:\n" + D.to_string(index=False))
    res.update(top20_items_in_both_stores=in_both, diff={f"{r['a']} vs {r['b']}": r["diff"] for r in rows})

    if not N_SUB:
        f1 = ROOT / "submissions" / f"{date.today():%Y%m%d}_e021_serve90.csv"
        write(p1, f1, train, local_r20=float("nan"),
              note=f"E021 file 1: {MODEL} models on 90% serving stores s201+s202 (raw score mean), no OOF")
        f2 = ROOT / "submissions" / f"{date.today():%Y%m%d}_e021_serve90_C.csv"
        write(p2, f2, train, local_r20=float("nan"),
              note=f"E021 file 2: rank blend (tools/blend.py) e021_serve90 + {MODEL}, no OOF")
        res["files"] = [str(f1.relative_to(ROOT)), str(f2.relative_to(ROOT))]
        log(f"wrote {res['files']}")
    res["minutes"] = round((time.time() - t_all) / 60, 1)
    json.dump(res, open(OUT / "serve.json", "w"), indent=1, default=float)
    log(f"total {res['minutes']} min")


def _share_in_both(A, preds):
    """Share of the top-20 items that are candidates in both serving stores."""
    k = pd.DataFrame([(u, i) for u, l in preds.items() for i in l], columns=["user_id", "item_id"])
    m = k.merge(A[["user_id", "item_id", "n_stores"]], on=["user_id", "item_id"], how="left")
    return float((m.n_stores == 2).mean())


# ---------------------------------------------------------------- shift
def cmd_shift(a):
    t = time.time()
    train = load_train()
    feats = R6.feature_sets("e015", False)
    n = min(a.users, N_SUB) if N_SUB else a.users
    users = np.sort(np.random.default_rng(0).choice(users_all(), n, replace=False))
    p, b = R7.split_paths(101, 0.1)
    ref = R6.MergedStore(p, b); mk_ref = mask_of(ref)
    others = {"C_full": (R6.MergedStore(FULL, BASE_FULL), None)}
    for s in SEEDS:
        others[f"serve_s{s}"] = (serve_store(s), "seen")
    p, b = R7.split_paths(102, 0.1)
    others["train_r10s102"] = (R6.MergedStore(p, b), None)
    tabs = []
    for name, (ms, filt) in others.items():
        mk = mask_of(ms)
        if filt:
            mk = mk & ~R10.seen_mask(ms, train)
        st = R10.shift_stats(ref, ms, feats, users, mk_ref, mk)
        tabs.append(st.set_index("feature")[["mean_local", "mean_" + "full", "smd"]]
                    .rename(columns={"mean_local": "mean_ref", "mean_full": f"mean_{name}", "smd": f"smd_{name}"}))
        log(f"  {name}: mean |SMD| {st.smd.abs().mean():.4f}")
        del ms; gc.collect()
    T = pd.concat(tabs, axis=1)
    T = T.loc[:, ~T.columns.duplicated()].reset_index()
    T.to_csv(OUT / "shift_smd.csv", index=False)
    num = T[~T.feature.isin(RK.CAT_FEATS)]
    summ = []
    for name in others:
        v = num[f"smd_{name}"].abs()
        summ.append(dict(store=name, mean_abs_smd=v.mean(), median_abs_smd=v.median(), max_abs_smd=v.max(),
                         max_feature=num.feature.iloc[int(v.values.argmax())], n_abs_gt_0_1=int((v > 0.1).sum()),
                         n_abs_gt_0_05=int((v > 0.05).sum())))
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "shift_summary.csv", index=False)
    log(f"SMD vs 0.1-split training rows (seed 101), {n} users, {len(num)} numeric feats:\n" + S.to_string(index=False))
    top = num.reindex(num["smd_C_full"].abs().sort_values(ascending=False).index).head(15)
    log("top C_full shifts:\n" + top[["feature"] + [f"smd_{k}" for k in others]].round(3).to_string(index=False))
    log(f"shift {(time.time() - t) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "serve", "shift"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    global N_SUB, OUT
    N_SUB = a.n
    OUT = OUT / "smoke" if a.n else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    {"build": cmd_build, "serve": cmd_serve, "shift": cmd_shift}[a.cmd](a)


if __name__ == "__main__":
    main()
