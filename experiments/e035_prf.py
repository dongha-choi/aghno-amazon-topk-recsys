"""E035: list-level 2-stage re-ranking (pseudo-relevance feedback) on the V2 evaluation.

Stage 1 = the E029 blend (z(LGB fix) + z(NN)) cross-fit scores of experiments/e030_eval.py: every user of split s has
a stage-1 score from models that never saw that user (A->B file scores half B, B->A scores half A).
T_u = the user's stage-1 top-K items. New columns for every active store row (u, i):
  s1_z, s1_rank           the stage-1 blend score (within-user z) and its rank
  prf_ials_mean/max       cosine(iALS item vectors of the split's fit) between i and T_u \\ {i}
  prf_bge_mean/max        cosine(bge item embeddings, item_meta only) between i and T_u \\ {i}
  prf_co_sum/max          ItemKNN cosine co-occurrence (split fit, shrink 100) between i and T_u \\ {i}
Leakage: T_u comes from cross-fit scores (no model saw u's labels); similarities use the split's fit / item_meta
only. Stage 2 (e030_eval.py lgb --prf) trains on half A with stage-1 features produced by models trained on half B,
i.e. standard cross-fitted stacking.
  feats --split 101|102  -> data/processed/cache/e035_prf_r<s>/*.npy (store row order)
"""
import sys, json, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
import importlib.util

from src.data import load_train, PROC, N_USERS, N_ITEMS
from src.split import random_split
from src import rerank_v5 as R5, rerank_v7 as R7, rerank_v12 as R12, cf

CACHE = PROC / "cache"
SC = PROC / "scores" / "e030"
log = R12.log
DEV = "cuda"
K = 20
PRF_FEATS = ["s1_z", "s1_rank", "prf_ials_mean", "prf_ials_max", "prf_bge_mean", "prf_bge_max", "prf_co_sum", "prf_co_max"]
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)


def zscore(u, s):
    S = pd.Series(s); g = S.groupby(u)
    return ((S - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy(np.float32)


def stage1(split):
    parts = []
    for k in ("AB", "BA"):
        L = pd.read_parquet(SC / f"lgb_fix_s{split}_r1_{k}.parquet")
        N = L[["user_id", "item_id"]].merge(pd.read_parquet(SC / f"nn_train_s{split}_r1_{k}.parquet"),
                                            on=["user_id", "item_id"], how="left")
        assert N.score.notna().all()
        u = L.user_id.to_numpy()
        L["s1"] = zscore(u, L.score.to_numpy()) + zscore(u, N.score.to_numpy())
        parts.append(L[["user_id", "item_id", "s1"]])
    S = pd.concat(parts, ignore_index=True)
    assert S.user_id.nunique() == N_USERS
    return S


def build_feats(S, hist, V, ms, od):
    """S: DataFrame(user_id, item_id, s1) covering every store row; hist: interactions for co-occurrence;
    V: iALS item factors of hist. Writes PRF_FEATS (store row order) to od."""
    t0 = time.time()
    S = S.copy()
    S["s1_z"] = zscore(S.user_id.to_numpy(), S.s1.to_numpy())
    S["s1_rank"] = S.groupby("user_id").s1.rank(ascending=False, method="first").astype(np.float32)
    top = S[S.s1_rank <= K].sort_values(["user_id", "s1_rank"])
    T = np.full((N_USERS, K), -1, np.int64)
    T[top.user_id.to_numpy(), (top.s1_rank.to_numpy() - 1).astype(int)] = top.item_id.to_numpy()
    assert (T >= 0).all()
    uu = np.asarray(ms.user_id).astype(np.int64); ii = np.asarray(ms.item_id).astype(np.int64)
    key = lambda u, i: u * N_ITEMS + i
    sk = key(S.user_id.to_numpy().astype(np.int64), S.item_id.to_numpy().astype(np.int64))
    o = np.argsort(sk); rk = key(uu, ii); pos = np.searchsorted(sk[o], rk); pos = np.minimum(pos, len(sk) - 1)
    hit = sk[o][pos] == rk
    out = {c: np.full(len(uu), np.nan, np.float32) for c in PRF_FEATS}
    out["s1_z"][hit] = S.s1_z.to_numpy()[o][pos[hit]]; out["s1_rank"][hit] = S.s1_rank.to_numpy()[o][pos[hit]]
    log(f"{od.name}: {len(uu):,} store rows, {hit.sum():,} with stage-1 scores")
    Vi = torch.tensor(V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9), dtype=torch.float32, device=DEV)
    B = np.load(PROC / "emb" / "bge.npy").astype(np.float32)
    Bi = torch.tensor(B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9), dtype=torch.float16, device=DEV)
    X = cf.to_csr(hist).astype(np.float32)
    Xd = torch.zeros((N_USERS, N_ITEMS), dtype=torch.float16, device=DEV)
    c = X.tocoo(); Xd[torch.tensor(c.row, device=DEV), torch.tensor(c.col, device=DEV)] = 1
    C = (Xd.T @ Xd).float(); del Xd; torch.cuda.empty_cache()
    pop = torch.diag(C).clone(); C.fill_diagonal_(0)
    C = C / (torch.sqrt(pop[:, None] * pop[None, :]) + 100.0)
    Tg = torch.tensor(T, device=DEV)
    rows = np.flatnonzero(hit)
    for st in range(0, len(rows), 40_000):
        r = rows[st:st + 40_000]
        u_t = torch.tensor(uu[r], device=DEV); i_t = torch.tensor(ii[r], device=DEV)
        Tr = Tg[u_t]
        self_m = Tr == i_t[:, None]
        valid = (~self_m).float(); nv = valid.sum(1).clamp(min=1)
        for name, M in (("ials", Vi), ("bge", Bi)):
            sim = (M[i_t][:, None, :] * M[Tr]).sum(-1).float()
            out[f"prf_{name}_mean"][r] = ((sim * valid).sum(1) / nv).cpu().numpy()
            out[f"prf_{name}_max"][r] = sim.masked_fill(self_m, -9).max(1).values.cpu().numpy()
        co = C[i_t[:, None], Tr].masked_fill(self_m, 0)
        out["prf_co_sum"][r] = co.sum(1).cpu().numpy(); out["prf_co_max"][r] = co.max(1).values.cpu().numpy()
    del C; torch.cuda.empty_cache()
    od.mkdir(parents=True, exist_ok=True)
    for k_, v in out.items():
        np.save(od / f"{k_}.npy", v)
    (od / "COMPLETE").write_text(f"{len(uu)} rows, K={K}\n")
    log(f"[{od.name}] written ({(time.time() - t0) / 60:.1f} min)")


def cmd_feats(a):
    s = a.split
    train = load_train()
    fit, _ = random_split(train, 0.1, seed=s)
    _, V = e5.ials_factors(f"r10seed{s}", fit)
    p, b = R7.split_paths(s, 0.1)
    build_feats(stage1(s), fit, V, R12.ExtStore(p, b, [CACHE / f"e026_fix_r{s}"]), CACHE / f"e035_prf_r{s}")


def zs_df(F):
    return zscore(F.user_id.to_numpy(), F.score.to_numpy())


def cmd_full_feats(a):
    """Serving: stage 1 = the E029 final blend on the full store (E026 final LGB z + E029 final NN z)."""
    train = load_train()
    L = pd.read_parquet(PROC / "scores" / "e026_final.parquet")
    N = L[["user_id", "item_id"]].merge(pd.read_parquet(PROC / "scores" / "e029_nn_final.parquet"),
                                        on=["user_id", "item_id"], how="left")
    assert N.score.notna().all()
    S = L[["user_id", "item_id"]].copy(); S["s1"] = zs_df(L) + zs_df(N)
    _, V = e5.ials_factors("full", train)
    ms = R12.ExtStore(CACHE / "e015_full", CACHE / "e009_full", [CACHE / "e026_fix_full"])
    build_feats(S, train, V, ms, CACHE / "e035_prf_full")


def cmd_final(a):
    """Stage-2 final: LightGBM trained on the r101 + r102 stores (every user has a cross-fit stage-1 score there),
    E018 C trainer (lambdarank, seeds 0 1 2, presample 300, rounds from the inner curve on r101 labels), full store
    scored with the serving stage-1 PRF columns."""
    from src import rerank_v5 as R5_, rerank_v8 as R8, ranker as RK
    from src.split import to_gt
    t0 = time.time()
    feats = R6_feats() + PRF_FEATS
    train = load_train()
    allu = np.arange(N_USERS); seeds = [0, 1, 2]
    ivu = R7.inner_val_users(allu, seeds)
    parts = []
    for k, s in enumerate((101, 102)):
        p, b = R7.split_paths(s, 0.1)
        ms = R12.ExtStore(p, b, [CACHE / f"e026_fix_r{s}", CACHE / f"e035_prf_r{s}"])
        parts.append((ms, R5_.row_mask(ms.src, "e015", False), allu, ivu if k == 0 else np.array([], np.int64)))
    D = R7.Data7(parts, feats, presample_neg=300)
    log(f"training data {len(D.y):,} rows, {int(D.y.sum()):,} positives")
    _, val101 = random_split(train, 0.1, seed=101)
    models, R, curves = R8.train(D, allu, to_gt(val101), seeds, "lambdarank")
    del D; gc.collect()
    m = np.mean(curves, 0)
    full = R12.ExtStore(CACHE / "e015_full", CACHE / "e009_full", [CACHE / "e026_fix_full", CACHE / "e035_prf_full"])
    S = R8.score_all(full, R5_.row_mask(full.src, "e015", False), feats, allu, models)
    S.to_parquet(PROC / "scores" / "e035_stage2_final.parquet", index=False)
    R8.save_models(models, PROC / "models", "e035_stage2_final")
    out = ROOT / "experiments" / "e035"
    np.save(out / "curves_final.npy", np.array(curves))
    g = np.mean([bb.feature_importance("gain") for bb in models], 0)
    imp = pd.DataFrame({"feature": feats, "gain": g}).sort_values("gain", ascending=False)
    imp["gain_share"] = imp.gain / imp.gain.sum(); imp.to_csv(out / "importance_final.csv", index=False)
    res = dict(rounds=int(R), curve_at_rounds=float(m[R // RK.STEP - 1]), curve_max=float(m.max()),
               minutes=round((time.time() - t0) / 60, 1), top_features=imp.feature.head(12).tolist())
    json.dump(res, open(out / "summary_final.json", "w"), indent=1)
    log(json.dumps(res))


def R6_feats():
    from src import rerank_v6 as R6
    return R6.feature_sets("e015", False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["feats", "full_feats", "final"])
    ap.add_argument("--split", type=int, default=101)
    a = ap.parse_args()
    {"feats": cmd_feats, "full_feats": cmd_full_feats, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
