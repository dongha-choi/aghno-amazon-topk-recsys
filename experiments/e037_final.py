"""E037 final: training stores = E026 six (r101-r104, s42, s7) + the nested 80% stores n101, n102 (E030: hist80 = a
further random 1/9 of each 0.1 split's fit, labels = train - hist80, E026 leak-fixed columns cache/e026_fix_n10x).
  lgb  -> scores/e037_lgb_final.parquet (E026 recipe: lambdarank, seeds 0 1 2, presample 300, rounds from the s101
          inner curve)
  nn   -> scores/e037_nn_final.parquet (E029 recipe: 5 nets, 6 epochs, neg 200, 10% inner-val users on r101 labels)
  submit -> z(LGB) + z(NN) blend, submissions/<date>_e037_<name>.csv
"""
import sys, json, time, argparse, gc
from datetime import date
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch

from src.data import load_train, PROC, N_USERS
from src.split import random_split, to_gt
from src import rerank_v5 as R5, rerank_v7 as R7, rerank_v8 as R8, rerank_v12 as R12, ranker as RK, nnrank as NN
from src.submission import write
import importlib.util
spec = importlib.util.spec_from_file_location("e029", ROOT / "experiments" / "e029_nn.py")
E29 = importlib.util.module_from_spec(spec); spec.loader.exec_module(E29)

CACHE, SC, MODELS = PROC / "cache", PROC / "scores", PROC / "models"
OUT = ROOT / "experiments" / "e037"
log = R8.log
FEATS = E29.FEATS
STORES = ["r101", "r102", "r103", "r104", "s42", "s7", "n101", "n102"]
NN.log = log


NOART = False   # artifact ablation switch (--no-artifact): no artifact columns, no artifact-only candidates


def set_noart():
    global NOART, FEATS
    keep = R5.feature_sets(True)[1]
    art = [f for f in R5.feature_sets(False)[1] if f not in keep]
    NOART = True; FEATS = [f for f in FEATS if f not in art]


def _mask(res):
    if NOART:
        ms, mk = res
        return ms, mk & R5.row_mask(ms.src, "e015", True)
    return res


CEASE = False
NBT = False   # E100
CE2 = False   # E101
E115F = False  # E115 neighbour-kernel columns (cache/e115_<store>, artifact)
E108F = False  # E108 bundle columns (cache/e108_<store>)
C3F = False  # E106: + cEASE variant ce3 columns (cache/e106_c3_<store>)
UR = False   # E104: + user-side ridge columns (cache/e104_ur_<store>)
CF2 = False   # E102
SIM = False   # E063/E064: + cache/e063_sim_<store> columns


def _sim(res, name):
    if SIM:
        d = CACHE / f"e063_sim_{name}"; assert (d / "COMPLETE").exists(), d
        res[0].extra.append(d)
    if CE2:
        d = CACHE / f"e101_ce_{name}"; assert (d / "COMPLETE").exists(), d
        res[0].extra.append(d)
    if CF2:
        d = CACHE / f"e102_cf_{name}"; assert (d / "COMPLETE").exists(), d
        res[0].extra.append(d)
    if C3F:
        d = CACHE / f"e106_c3_{name}"; assert (d / "COMPLETE").exists(), d
        res[0].extra.append(d)
    if E115F:
        d = CACHE / f"e115_{name}"; assert (d / "COMPLETE").exists(), d
        res[0].extra.append(d)
    if E108F:
        d = CACHE / f"e108_{name}"; assert (d / "COMPLETE").exists(), d
        res[0].extra.append(d)
    if UR:
        d = CACHE / f"e104_ur_{name}"; assert (d / "COMPLETE").exists(), d
        res[0].extra.append(d)
    if NBT:
        d = CACHE / f"e100_nbt_{name}"; assert (d / "COMPLETE").exists(), d
        res[0].extra.append(d)
    if CEASE:
        d = CACHE / f"e099_cease_{name}"; assert (d / "COMPLETE").exists(), d
        res[0].extra.append(d)
    return res


def open_full():
    return _mask(_sim(E29.open_split("full"), "full"))


def open_any(name):
    return _mask(_sim(_open_any(name), name))


def _open_any(name):
    if name.startswith("n1"):
        s = name[1:]; int(s[:3])                  # E095: "n101b" = E039 second nested store (suffix kept)
        ms = R12.ExtStore(CACHE / f"e030_n{s}", CACHE / f"e009_local_e030_n{s}", [CACHE / f"e026_fix_n{s}"])
        return ms, R5.row_mask(ms.src, "e015", False)
    if name.startswith("r2"):                     # E045: E021 serving stores reused as 0.1-split training stores
        s = int(name[1:])
        ms = R12.ExtStore(CACHE / f"e021_serve_s{s}", CACHE / f"e009_serve_s{s}", [CACHE / f"e026_fix_r{s}"])
        return ms, R5.row_mask(ms.src, "e015", False)
    return E29.open_split(name)


def cmd_lgb(a):
    t0 = time.time()
    train = load_train(); allu = np.arange(N_USERS); seeds = [int(x) for x in a.seeds.split(",")]
    ivu = R7.inner_val_users(allu, seeds); none = np.array([], np.int64)
    parts = []
    keep_full = ivu if a.rounds is None else none     # fixed rounds: no inner curve -> no full inner-val rows needed
    stores = a.stores.split(",") if a.stores else STORES
    for k, name in enumerate(stores):
        ms, mk = open_any(name)
        parts.append((ms, mk, allu, keep_full if k == 0 else none))
    # the fit uses ranker.train_rows (all positives + 100 random negatives per query) drawn from the presample, so any
    # presample >= 100 gives the same training distribution; 120 halves the memory of 300 (E038 OOM fix)
    D = R7.Data7(parts, FEATS, presample_neg=a.presample)
    log(f"training data: {len(D.y):,} rows, {int(D.y.sum()):,} positives")
    _, val101 = random_split(train, 0.1, seed=101)
    from src import rerank_v14 as R14
    trainer = R14.train if a.qweight else R8.train          # E038: per-query weight = #positives
    params = dict(num_leaves=a.leaves, min_data_in_leaf=a.min_leaf) if a.leaves else None   # E048: capacity
    models, R, curves = trainer(D, allu, to_gt(val101), seeds, "lambdarank", rounds=a.rounds, params=params)
    del D; gc.collect()
    if curves is not None:
        np.save(OUT / f"curves_final_lgb{'_qw' if a.qweight else ''}.npy", np.array(curves))
    m = np.mean(curves, 0) if curves is not None else np.full(R // RK.STEP, np.nan)
    full, mk = open_full()
    S = R8.score_all(full, mk, FEATS, allu, models)
    tag = a.out_tag or ("e038_lgb_final" if a.qweight else "e037_lgb_final")
    S.to_parquet(SC / f"{tag}.parquet", index=False)
    R8.save_models(models, MODELS, tag)
    base = R8.top20_of(pd.read_parquet(SC / "e026_final.parquet")); p = R8.top20_of(S)
    res = dict(rounds=int(R), curve_at_rounds=float(m[R // RK.STEP - 1]), curve_max=float(m.max()),
               diff_vs_e026=float(np.mean([20 - len(set(p[u]) & set(base[u])) for u in p])), minutes=round((time.time() - t0) / 60, 1))
    json.dump(res, open(OUT / f"summary_{tag}.json", "w"), indent=1); log(json.dumps(res))


def cmd_nn(a):
    t0 = time.time()
    train = load_train(); allu = np.arange(N_USERS)
    rng = np.random.default_rng(900)
    iv = np.sort(rng.choice(allu, int(len(allu) * 0.1), replace=False)); tt = np.setdiff1d(allu, iv)
    H = np.full((N_USERS, 1), NN.N_ITEMS, np.int64)
    parts = []
    stores = a.stores.split(",") if a.stores else STORES
    for k, name in enumerate(stores):
        ms, mk = open_any(name)
        U, I, Y, X = NN.load_rows(ms, mk, FEATS, tt, neg=200, seed=k + 100 * a.seed_offset)
        parts.append((U + k * N_USERS, I, Y, X.astype(np.float16)))
        log(f"  {name}: {len(Y):,} rows")
        if k == 0:
            Uiv, Iiv, _, Xiv = NN.load_rows(ms, mk, FEATS, iv)
        del ms; gc.collect()
    Utr = np.concatenate([p[0] for p in parts]); Itr = np.concatenate([p[1] for p in parts])
    Ytr = np.concatenate([p[2] for p in parts]); Xraw = np.concatenate([p[3] for p in parts]); del parts; gc.collect()
    prep = NN.Prep(Xraw[np.random.default_rng(0).choice(len(Xraw), 3_000_000, replace=False)].astype(np.float32))
    Xtr = np.concatenate([prep(Xraw[s:s + 2_000_000].astype(np.float32), np.float16) for s in range(0, len(Xraw), 2_000_000)])
    del Xraw; gc.collect(); Xiv = prep(Xiv)
    _, val101 = random_split(train, 0.1, seed=101); gt101 = to_gt(val101)
    nets, eps = [], []
    for k in range(5):
        net, ep, _ = NN.train(Xtr, Itr, Utr, Ytr, Xiv, Iiv, Uiv, gt101, iv, H, seed=k + a.seed_offset, epochs=6, d_emb=0)
        nets.append(net); eps.append(ep)
    ivr = float(NN.r20(Uiv, Iiv, np.mean([NN.score(n_, Xiv, Iiv, Uiv, H) for n_ in nets], 0), gt101, iv))
    del Xtr, Itr, Utr, Ytr; gc.collect()
    full, mk = open_full(); out = []
    for s in range(0, N_USERS, 3000):
        U, I, _, X = NN.load_rows(full, mk, FEATS, allu[s:s + 3000]); Xp = prep(X)
        out.append(pd.DataFrame({"user_id": U.astype(np.int32), "item_id": I.astype(np.int32),
                                 "score": np.mean([NN.score(n_, Xp, I, U, H) for n_ in nets], 0)}))
    S = pd.concat(out, ignore_index=True); S.to_parquet(SC / f"{a.out_tag or 'e037_nn_final'}.parquet", index=False)
    for k, n_ in enumerate(nets):
        torch.save(n_.state_dict(), MODELS / f"{a.out_tag or 'e037_nn_final'}_m{k}.pt")
    res = dict(best_epochs=eps, inner_val_ens=ivr, minutes=round((time.time() - t0) / 60, 1))
    json.dump(res, open(OUT / f"summary_{a.out_tag or 'final_nn'}.json", "w"), indent=1); log(json.dumps(res))


def zscore(S):
    g = S.groupby("user_id").score
    return ((S.score - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


def cmd_submit(a):
    train = load_train()
    lgbs = a.lgb_scores.split(",")          # E049: several LGB score files -> mean of their per-user z
    L = pd.read_parquet(SC / lgbs[0]).sort_values(["user_id", "item_id"], ignore_index=True)
    zl = zscore(L)
    for extra in lgbs[1:]:
        X = L[["user_id", "item_id"]].merge(pd.read_parquet(SC / extra), on=["user_id", "item_id"], how="left")
        assert X.score.notna().all() and len(X) == len(L)
        zl = zl + zscore(X)
    zl = zl / len(lgbs)
    zn = 0.0
    nns = a.nn_scores.split(",")             # E052: several NN score files -> mean of their per-user z
    for f in nns:
        N = L[["user_id", "item_id"]].merge(pd.read_parquet(SC / f), on=["user_id", "item_id"], how="left")
        assert N.score.notna().all() and len(N) == len(L)
        zn = zn + zscore(N) / len(nns)
    M = L[["user_id", "item_id"]].copy(); M["score"] = zl + a.w * zn
    if a.core15:   # E069: 15-core residual log-odds shift for items with train count <= 14 (see e069_core15.py)
        sys.path.insert(0, str(ROOT / "experiments")); from e069_core15 import ratio
        c = train.groupby("item_id").size().reindex(M.item_id).fillna(0).to_numpy().astype(int)
        shift = np.log(ratio(c, 0.2)) - (4 * np.log(ratio(c, 0.28)) + 2 * np.log(ratio(c, 0.36))) / 6
        M["score"] = M.score + a.core15 * shift / a.alpha
        log(f"core15: gamma {a.core15} alpha {a.alpha}: shifted rows {int((shift > 0).sum()):,}, max shift {shift.max():.3f}")
    preds = R8.top20_of(M)
    prev = pd.read_csv(ROOT / "submissions" / a.best_file)
    diff = float(np.mean([20 - len(set(map(int, x.split())) & set(preds[u])) for u, x in zip(prev.user_id, prev.item_id)]))
    f = ROOT / "submissions" / f"{date.today():%Y%m%d}_{a.name}.csv"
    write(preds, f, train, local_r20=a.local_r20, note=a.note)
    r = dict(file=str(f.relative_to(ROOT)), lgb=a.lgb_scores, nn=a.nn_scores, w=a.w, diff_vs_best=diff, best_file=a.best_file,
             core15=a.core15, alpha=a.alpha)
    json.dump(r, open(OUT / f"submit_{a.name}.json", "w"), indent=1); log(json.dumps(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lgb", "nn", "submit"])
    ap.add_argument("--lgb-scores", default="e037_lgb_final.parquet")
    ap.add_argument("--nn-scores", default="e037_nn_final.parquet")
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--name", default="lgb_nn")
    ap.add_argument("--best-file", default="20261124_e029_lgb_nn.csv")
    ap.add_argument("--local-r20", type=float, default=float("nan"))
    ap.add_argument("--note", default="")
    ap.add_argument("--core15", type=float, default=0.0, help="E069: gamma of the 15-core residual shift (0 = off)")
    ap.add_argument("--alpha", type=float, default=0.69, help="E069: blend score -> log-odds slope (V2 fit)")
    ap.add_argument("--qweight", action="store_true")
    ap.add_argument("--presample", type=int, default=300)
    ap.add_argument("--stores", default="", help="comma list (default: the 8 E037 stores)")
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--sim", action="store_true", help="E063: + similarity-distribution columns")
    ap.add_argument("--e115", action="store_true", help="E115: + neighbour-kernel columns (artifact)")
    ap.add_argument("--e108", action="store_true", help="E108: + second bundle columns")
    ap.add_argument("--c3", action="store_true", help="E106: + cEASE variant ce3 columns")
    ap.add_argument("--ur", action="store_true", help="E104: + user-side ridge columns")
    ap.add_argument("--cf2", action="store_true", help="E102: + re-tuned CF columns")
    ap.add_argument("--ce2", action="store_true", help="E101")
    ap.add_argument("--nbt", action="store_true", help="E100")
    ap.add_argument("--no-artifact", action="store_true", help="artifact ablation (lgb / nn)")
    ap.add_argument("--seed-offset", type=int, default=0, help="E052: NN seeds k + offset")
    ap.add_argument("--seeds", default="0,1,2", help="E053: LGB model seeds")
    ap.add_argument("--leaves", type=int, default=0, help="E048: num_leaves override (0 = ranker.PARAMS)")
    ap.add_argument("--min-leaf", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=None, help="fixed rounds (no inner curve); gate: <= 3 x eval-fold mean")
    a = ap.parse_args()
    global SIM, FEATS
    if a.sim:
        sys.path.insert(0, str(ROOT / "experiments"))
        from e063_simfeat import SIM_FEATS
        SIM = True; FEATS = FEATS + SIM_FEATS
    if a.nbt:
        sys.path.insert(0, str(ROOT / "experiments"))
        from e100_nbtime import NBT_FEATS
        global NBT
        NBT = True; FEATS = FEATS + NBT_FEATS
    if a.ce2:
        sys.path.insert(0, str(ROOT / "experiments"))
        from e101_feats import CE_FEATS
        global CE2
        CE2 = True; FEATS = FEATS + CE_FEATS
    if a.cf2:
        sys.path.insert(0, str(ROOT / "experiments"))
        from e102_feats import FEATS_CF
        global CF2
        CF2 = True; FEATS = FEATS + FEATS_CF
    if a.ur:
        sys.path.insert(0, str(ROOT / "experiments"))
        from e104_feats import UR_FEATS
        global UR
        UR = True; FEATS = FEATS + UR_FEATS
    if a.c3:
        sys.path.insert(0, str(ROOT / "experiments"))
        from e106_feats import C3_FEATS
        global C3F
        C3F = True; FEATS = FEATS + C3_FEATS
    if a.e108:
        sys.path.insert(0, str(ROOT / "experiments"))
        from e108_feats import E108_FEATS
        global E108F
        E108F = True; FEATS = FEATS + E108_FEATS
    if a.e115:
        sys.path.insert(0, str(ROOT / "experiments"))
        from e115_feats import E115_FEATS
        assert not a.no_artifact
        global E115F
        E115F = True; FEATS = FEATS + E115_FEATS
    if a.no_artifact and a.e108:
        FEATS = [f for f in FEATS if f not in ("s3_z", "s3_pct", "n3_z", "n3_max")]   # E108 artifact columns
    if a.no_artifact and a.ur:
        FEATS = [f for f in FEATS if f not in ("ur_z", "ur_pct")]   # E104 artifact columns
    if a.no_artifact and a.ce2:
        FEATS = [f for f in FEATS if f not in ("sc_z", "sc_pct")]   # E101 artifact-profile columns
    if a.no_artifact:
        assert not a.nbt; set_noart()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    {"lgb": cmd_lgb, "nn": cmd_nn, "submit": cmd_submit}[a.cmd](a)


if __name__ == "__main__":
    main()
