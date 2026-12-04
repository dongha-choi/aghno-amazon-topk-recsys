"""E101: tuned collective EASE (experiments/e101/best.json, tuned on r103 only) as candidate row features + candidate diagnostic.
  ce_raw ce_z ce_pct : own profile (CF + Content) ; sc_z sc_pct : profile + 0.1 * file neighbours (1/d, +-20) (artifact)
  ce_max ce_top2     : largest / second largest single-history-item contribution
Leak: gram, degrees and profiles use the store's OWN history only; tuning used r103's hold-out, which is never a V2 judge split.
(r103 is also a final-training store: 5 shared hyper-parameters, no fitted parameters.)
  python experiments/e101_feats.py [--cand] r101 n101 ...  -> cache/e101_ce_<store>/"""
import sys, json, time; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, pandas as pd, torch, scipy.sparse as sp
from src import cf
from src.data import PROC, N_USERS, N_ITEMS, load_train, load_item_meta
from src.artifact import file_user_order
from e063_simfeat import store_and_hist
from e099_cease import zp
from sklearn.feature_extraction.text import TfidfVectorizer
CACHE = PROC / "cache"; DEV = "cuda"
CE_FEATS = ["ce_raw", "ce_z", "ce_pct", "sc_z", "sc_pct", "ce_max", "ce_top2"]


class CE:
    def __init__(s):
        s.p = json.load(open(ROOT / "experiments" / "e101" / "best.json"))["p"]
        m = load_item_meta(["item_id", "store", "categories", "title"]).set_index("item_id").reindex(range(N_ITEMS))
        s.side = torch.zeros(N_ITEMS, N_ITEMS)
        for c, k in (("store", "store"), ("categories", "cat")):
            q = torch.tensor(pd.factorize(m[c].astype(str))[0]); s.side += (q[:, None] == q[None]) * float(s.p[k])
        T = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english").fit_transform(m.title.fillna("").astype(str))
        s.side += torch.tensor((T @ T.T).toarray().astype(np.float32)) * float(s.p["title"])
        for n, k in (("bge", "bge"), ("clip", "clip")):
            e = np.load(PROC / "emb" / f"{n}.npy").astype(np.float32); e -= e.mean(0); e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
            s.side += torch.tensor(e @ e.T) * float(s.p[k])
        o = file_user_order(); O = [k for k in range(-20, 21) if k]
        s.smooth = sp.csr_matrix((np.ones(N_USERS), (o, np.arange(N_USERS))), shape=(N_USERS, N_USERS)) @ \
            sp.diags([1.0 / abs(k) for k in O], O, shape=(N_USERS, N_USERS), format="csr") @ \
            sp.csr_matrix((np.ones(N_USERS), (np.arange(N_USERS), o)), shape=(N_USERS, N_USERS))

    def fit(s, hist):
        """returns X (csr), Xs (smoothed csr), B already scaled for raw binary profiles"""
        X = cf.to_csr(hist).astype(np.float32); X.data[:] = 1; p = s.p; assert p["a"] == 0
        n_i = torch.tensor(np.asarray(X.sum(0)).ravel(), dtype=torch.float32, device=DEV).clamp(min=1); di = (n_i / n_i.mean()).pow(-p["b"])
        G = torch.tensor((X.T @ X).toarray(), device=DEV); G *= di[:, None] * di[None]; dg = G.diagonal().clone(); G += s.side.to(DEV)
        G.diagonal().add_(p["lam"] + p["drop"] / (1 - p["drop"]) * dg)
        P = torch.cholesky_inverse(torch.linalg.cholesky(G)); del G
        B = -P / P.diagonal()[None]; B.diagonal().zero_(); del P; B *= di[:, None]; B /= di[None]
        return X, (X + p["beta"] * (s.smooth @ X)).astype(np.float32).tocsr(), B


def dense(M, us): return torch.tensor(M[us].toarray(), dtype=torch.float32, device=DEV)


def build(name, train, ce):
    d = CACHE / f"e101_ce_{name}"
    if (d / "COMPLETE").exists(): return
    d.mkdir(parents=True, exist_ok=True); t0 = time.time(); ms, hist = store_and_hist(name, train); X, Xs, B = ce.fit(hist)
    u, i = np.asarray(ms.user_id, np.int64), np.asarray(ms.item_id, np.int64); assert (np.diff(u) >= 0).all(); ub = np.searchsorted(u, np.arange(N_USERS + 1))
    O = {k: np.empty(len(u), np.float32) for k in ("raw", "s", "max", "top2")}
    for s0 in range(0, N_USERS, 500):
        us = np.arange(s0, min(s0 + 500, N_USERS)); a, b = ub[us[0]], ub[us[-1] + 1]; ui, ii = torch.as_tensor(u[a:b] - s0, device=DEV), torch.as_tensor(i[a:b], device=DEV)
        O["raw"][a:b] = (dense(X, us) @ B)[ui, ii].cpu().numpy(); O["s"][a:b] = (dense(Xs, us) @ B)[ui, ii].cpu().numpy()
        for x in us:
            c0, c1 = ub[x], ub[x + 1]
            if c0 == c1: continue
            h = torch.as_tensor(X.indices[X.indptr[x]:X.indptr[x + 1]].astype(np.int64), device=DEV); w = B[h][:, torch.as_tensor(i[c0:c1], device=DEV)]
            k = w.topk(min(2, len(h)), 0).values; O["max"][c0:c1] = k[0].cpu().numpy(); O["top2"][c0:c1] = k[-1].cpu().numpy()
    np.save(d / "ce_raw.npy", O["raw"]); np.save(d / "ce_max.npy", O["max"]); np.save(d / "ce_top2.npy", O["top2"])
    for k, q in (("raw", "ce"), ("s", "sc")):
        z, pc = zp(u, O[k]); np.save(d / f"{q}_z.npy", z); np.save(d / f"{q}_pct.npy", pc)
    (d / "COMPLETE").touch(); del B; torch.cuda.empty_cache(); print(name, f"{time.time() - t0:.0f}s", flush=True)


def cand(ce, train):
    import e030_eval as E
    from src.split import random_split
    fit, val = random_split(train, 0.1, seed=101); X, Xs, B = ce.fit(fit); ms, mk = E.store(101, False)
    ck = np.sort(np.asarray(ms.user_id[mk], np.int64) * N_ITEMS + np.asarray(ms.item_id[mk])); vk = val.user_id.to_numpy(np.int64) * N_ITEMS + val.item_id.to_numpy()
    for nm, M in (("own", X), ("smooth", Xs)):
        T = np.concatenate([(dense(M, np.arange(s, min(s + 1000, N_USERS))) @ B).masked_fill(dense(X, np.arange(s, min(s + 1000, N_USERS))) > 0, -1e9).topk(200).indices.cpu().numpy() for s in range(0, N_USERS, 1000)])
        for n in (20, 50, 100, 200):
            k = (np.arange(N_USERS)[:, None] * N_ITEMS + T[:, :n]).ravel(); new = k[~np.isin(k, ck)]
            print(nm, n, f"recall {np.isin(k, vk).sum() / len(vk):.4f} new/user {len(new) / N_USERS:.1f} new hits {np.isin(new, vk).sum()} per1k {np.isin(new, vk).mean() * 1e3:.2f}", flush=True)


if __name__ == "__main__":
    tr = load_train(); ce = CE(); a = sys.argv[1:]
    if "--cand" in a: a.remove("--cand"); cand(ce, tr); torch.cuda.empty_cache()
    for s in a: build(s, tr, ce)
