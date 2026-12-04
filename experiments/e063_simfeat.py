"""E063: candidate-vs-history similarity DISTRIBUTION features + top audit fields as (non-linear) LGB features.

Existing: ials_isim_max/mean (iALS cosine), ui_title_max/mean (title TF-IDF), emb_*_knn20 (sum of top-20 sims),
emb_bge_meanc_cos (centroid). Missing (added here, per candidate row over the user's store history h):
  cf_cos_max / cf_cos_mean / cf_cos_top3 / cf_cos_nzf   item-item co-occurrence cosine (store hist, binary)   CF
  bge_max / bge_top3 / bge_mean                          bge-base item text embedding cosine                  Content
  clip_max / clip_top3 / clip_mean                       CLIP image embedding cosine                          Content
  maincat_cnt / dept_cnt                                 # history items with the same main_category / Department
                                                         (E043 audit: best linear d_ll / tail AUC fields)    Content
Leak: co-occurrence uses only the store's own history (= fit of its split; nested stores: their 80% hist);
embeddings/meta are item content. Labels / hold-out never enter.
Output: cache/e063_sim_<store>/<col>.npy (store row order), read through ExtStore extra dirs.
  build --stores r101 r102 n101 n102 [r103 r104 s42 s7 full n101b]
"""
import sys, json, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data import load_train, load_item_meta, PROC, N_USERS, N_ITEMS
from src.split import random_split
from src import rerank_v5 as R5, rerank_v7 as R7

CACHE = PROC / "cache"
SIM_FEATS = ["cf_cos_max", "cf_cos_mean", "cf_cos_top3", "cf_cos_nzf", "bge_max", "bge_top3", "bge_mean",
             "clip_max", "clip_top3", "clip_mean", "maincat_cnt", "dept_cnt"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def store_and_hist(name, train):
    if name.startswith("r1"):
        s = int(name[1:]); p, b = R7.split_paths(s, 0.1)
        return R5.MergedStore(p, b), random_split(train, 0.1, seed=s)[0]
    if name.startswith("n1"):
        import e030_eval as E
        s = int(name[1:4]); ver = name[4:]
        p, b, _ = E.nest_paths(s, ver)
        return R5.MergedStore(p, b), E.nest_split(s, ver)[1]
    if name in ("s42", "s7"):
        p = CACHE / ("e015_local_trall_evall" if name == "s42" else "e016_s7")
        b = CACHE / ("e009_local" if name == "s42" else "e009_local_s7")
        return R5.MergedStore(p, b), random_split(train, 0.2, seed=int(name[1:]))[0]
    if name == "full":
        return R5.MergedStore(CACHE / "e015_full", CACHE / "e009_full"), train
    raise ValueError(name)


def emb_sim(name):
    E = np.load(PROC / "emb" / f"{name}.npy").astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    return (E @ E.T).astype(np.float16)


def meta_codes():
    meta = load_item_meta(["item_id", "details", "main_category"]).sort_values("item_id").reset_index(drop=True)
    det = meta.details.apply(lambda s: json.loads(s) or {})
    out = {}
    for nm, s in (("maincat", meta.main_category.fillna("")), ("dept", det.apply(lambda d: d.get("Department", "")))):
        c, _ = pd.factorize(s.replace("", np.nan)); out[nm] = c
    return out


def build(name, train, SB, SC, codes):
    out_dir = CACHE / f"e063_sim_{name}"
    if (out_dir / "COMPLETE").exists():
        log(f"{name}: exists"); return
    out_dir.mkdir(parents=True, exist_ok=True); t = time.time()
    ms, hist = store_and_hist(name, train)
    X = sp.csr_matrix((np.ones(len(hist), np.float32), (hist.user_id.to_numpy(), hist.item_id.to_numpy())),
                      shape=(N_USERS, N_ITEMS))
    X.data[:] = 1.0
    deg = np.asarray(X.sum(0)).ravel()
    C = (X.T @ X).toarray().astype(np.float32)
    np.fill_diagonal(C, 0)
    nrm = np.sqrt(np.maximum(deg, 1))
    C = (C / nrm[:, None] / nrm[None, :]).astype(np.float16)
    log(f"{name}: co-occurrence ready ({time.time() - t:.0f}s), rows {len(ms.user_id):,}")
    uu = np.asarray(ms.user_id); ii = np.asarray(ms.item_id)
    order = np.argsort(uu, kind="stable"); us = uu[order]
    st = np.searchsorted(us, np.arange(N_USERS + 1))
    hp = X.indptr; hi = X.indices
    R = {c: np.full(len(uu), np.nan, np.float32) for c in SIM_FEATS}
    for u in range(N_USERS):
        r = order[st[u]:st[u + 1]]
        if len(r) == 0:
            continue
        h = hi[hp[u]:hp[u + 1]]
        c = ii[r]
        if len(h):
            for nm, S, cols in (("cf", C, ("cf_cos_max", "cf_cos_mean", "cf_cos_top3")),
                                ("bge", SB, ("bge_max", "bge_mean", "bge_top3")),
                                ("clip", SC, ("clip_max", "clip_mean", "clip_top3"))):
                M = S[np.ix_(c, h)].astype(np.float32)
                R[cols[0]][r] = M.max(1); R[cols[1]][r] = M.mean(1)
                k = min(3, M.shape[1])
                R[cols[2]][r] = -np.partition(-M, k - 1, axis=1)[:, :k].mean(1)
                if nm == "cf":
                    R["cf_cos_nzf"][r] = (M > 0).mean(1)
        for nm in ("maincat", "dept"):
            g = codes[nm]; gh = g[h]; gh = gh[gh >= 0]
            gc_ = g[c]
            cnt = np.zeros(len(c), np.float32)
            if len(gh):
                vals, n = np.unique(gh, return_counts=True)
                pos = np.searchsorted(vals, gc_); pos = np.clip(pos, 0, len(vals) - 1)
                cnt = np.where(vals[pos] == gc_, n[pos], 0).astype(np.float32)
            cnt[gc_ < 0] = np.nan
            R[f"{nm}_cnt"][r] = cnt
        if u % 6000 == 0:
            log(f"  {name}: user {u} ({time.time() - t:.0f}s)")
    for c, v in R.items():
        np.save(out_dir / f"{c}.npy", v)
    (out_dir / "COMPLETE").write_text(f"{len(uu)} rows\n")
    log(f"{name}: done ({(time.time() - t) / 60:.1f} min) " +
        json.dumps({c: round(float(np.nanmean(v)), 4) for c, v in R.items()}))
    del C, ms, R; gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--stores", nargs="+", default=["r101", "r102", "n101", "n102"])
    a = ap.parse_args()
    train = load_train()
    t = time.time(); SB = emb_sim("bge"); SC = emb_sim("clip"); codes = meta_codes()
    log(f"embedding sims ready ({time.time() - t:.0f}s)")
    for name in a.stores:
        build(name, train, SB, SC, codes)


if __name__ == "__main__":
    main()
