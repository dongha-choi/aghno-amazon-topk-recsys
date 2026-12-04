"""E108: second bundle on top of E106 (ce3 = tuned cEASE + review/feature grams + time gram).  hyper-parameters fixed a priori (no tuning).
  s3_z s3_pct   ce3, profile + 0.1 * file neighbours (1/d, +-20)                       ARTIFACT
  n3_z n3_max   ce3, file-neighbour profile only (1/d, +-20) / largest contribution of a +-5 neighbour item   ARTIFACT
  rv_z          ce3 transposed (item -> history direction)                             CF + Content
  tw_z tw_sh    ce3, history item weighted exp(-|t_h - median t of candidate|/180d); share of raw   CF + Content
  rc_z          ce3, recency-weighted profile exp(-(t_last - t_h)/365d)                CF + Content
  rg_z          ce3, rating-weighted profile (rating - 3) / 2                          CF + Content
  ps_z          ce3, sum of positive contributions only                                CF + Content
  l0_z l1_z     ce3 with lambda 250 / 5000                                             CF + Content
  b5_z          ce3 with popularity exponent b 0.5                                     CF + Content
  eo_z          same gram without any item content (pure EASE, time gram)              CF
Leak: everything (grams, reviews, item median times, user times/ratings) from the store's OWN history only.
  python experiments/e108_feats.py r101 n101 ...  -> cache/e108_<store>/"""
import sys; from e102_lib import *; from e106_feats import C3, W, LAM, GAM
from src.rerank_v4 import review_sim
from e063_simfeat import store_and_hist
from e099_cease import zp
from src.artifact import file_user_order
CACHE = PROC / "cache"
E108_ART = ["s3_z", "s3_pct", "n3_z", "n3_max"]
E108_FEATS = E108_ART + ["rv_z", "tw_z", "tw_sh", "rc_z", "rg_z", "ps_z", "l0_z", "l1_z", "b5_z", "eo_z"]


def make_B(ce, X, TG, rev, lam=LAM, b=None, content=True):
    p = ce.p; b = p["b"] if b is None else b
    n_i = torch.tensor(np.asarray(X.sum(0)).ravel(), dtype=torch.float32, device=DEV).clamp(min=1); di = (n_i / n_i.mean()).pow(-b)
    G = torch.tensor((X.T @ X).toarray(), device=DEV) + GAM * TG.to(DEV); dg = G.diagonal().clone(); G *= di[:, None] * di[None]
    if content:
        G += ce.side.to(DEV); G += torch.tensor(rev, device=DEV) * W["rev"]
    G.diagonal().add_(lam + p["drop"] / (1 - p["drop"]) * dg)
    L = torch.linalg.cholesky(G); del G; P = torch.cholesky_inverse(L); del L
    B = -P / P.diagonal()[None]; B.diagonal().zero_(); del P; B *= di[:, None]; B /= di[None]; return B


def sparse_vals(hist, v):
    M = sp.csr_matrix((v.astype(np.float32), (hist.user_id.to_numpy(), hist.item_id.to_numpy())), shape=(N_USERS, N_ITEMS)); M.sort_indices(); return M


def build(name, train, ce):
    d = CACHE / f"e108_{name}"
    if (d / "COMPLETE").exists(): return
    d.mkdir(parents=True, exist_ok=True); t0 = time.time(); ms, hist = store_and_hist(name, train)
    assert not hist.duplicated(["user_id", "item_id"]).any()
    hist = hist.sort_values(["user_id", "item_id"], kind="stable").reset_index(drop=True)
    X = cf.to_csr(hist).astype(np.float32); X.data[:] = 1; X.sort_indices(); assert X.nnz == len(hist)
    u, i = np.asarray(ms.user_id, np.int64), np.asarray(ms.item_id, np.int64); assert (np.diff(u) >= 0).all(); ub = np.searchsorted(u, np.arange(N_USERS + 1))
    t = hist.timestamp.to_numpy() / 8.64e7; last = hist.groupby("user_id").timestamp.transform("max").to_numpy() / 8.64e7
    Xr = sparse_vals(hist, np.exp(-(last - t) / 365)); Xg = sparse_vals(hist, (hist.rating.to_numpy() - 3) / 2 + 1e-6); Xt = sparse_vals(hist, t + 1e-3)
    for M in (Xr, Xg, Xt): assert (M.indices == X.indices).all()
    mt = torch.tensor(hist.assign(t=t).groupby("item_id").t.median().reindex(range(N_ITEMS)).to_numpy(np.float32), device=DEV)   # nan = unseen item
    Xn = (ce.smooth @ X).astype(np.float32).tocsr(); Xs = (X + 0.1 * Xn).tocsr()
    rev = review_sim(hist); TG = ce.time_gram(hist).cpu(); B = make_B(ce, X, TG, rev)
    def score(M, B):
        out = np.empty(len(u), np.float32)
        for s0 in range(0, N_USERS, 500):
            us = np.arange(s0, min(s0 + 500, N_USERS)); a, b = ub[us[0]], ub[us[-1] + 1]
            out[a:b] = (torch.tensor(M[us].toarray(), dtype=torch.float32, device=DEV) @ B)[torch.as_tensor(u[a:b] - s0, device=DEV), torch.as_tensor(i[a:b], device=DEV)].cpu().numpy()
        return out
    def save(k, v, pct=False):
        assert np.isfinite(v).all(), k; z, pc = zp(u, v); assert np.isfinite(z).all(), k; np.save(d / f"{k}_z.npy", z)
        if pct: np.save(d / f"{k}_pct.npy", pc)
    raw = score(X, B); ref = np.load(CACHE / f"e106_c3_{name}" / "c3_raw.npy"); print(name, "corr with c3_raw", np.corrcoef(raw[::97], ref[::97])[0, 1], flush=True)
    save("s3", score(Xs, B), True); save("n3", score(Xn, B)); save("rc", score(Xr, B)); save("rg", score(Xg, B)); save("rv", score(X, B.T.contiguous()))
    o = file_user_order(); pos = np.empty(N_USERS, np.int64); pos[o] = np.arange(N_USERS)
    tw, sh, ps, nm = (np.zeros(len(u), np.float32) for _ in range(4))
    for x in range(N_USERS):
        c0, c1 = ub[x], ub[x + 1]
        if c0 == c1: continue
        ii = torch.as_tensor(i[c0:c1], device=DEV); h0, h1 = X.indptr[x], X.indptr[x + 1]
        if h0 < h1:
            w = B[torch.as_tensor(X.indices[h0:h1].astype(np.int64), device=DEV)][:, ii]; th = torch.as_tensor(Xt.data[h0:h1], device=DEV)
            k = torch.exp(-(th[:, None] - mt[ii][None]).abs() / 180).nan_to_num(1.0); a = (w * k).sum(0)
            tw[c0:c1] = a.cpu().numpy(); ps[c0:c1] = w.clamp(min=0).sum(0).cpu().numpy(); sh[c0:c1] = ((w.abs() * k).sum(0) / (w.abs().sum(0) + 1e-9)).cpu().numpy()
        q = pos[x]; nb = [o[q + e] for e in range(-5, 6) if e and 0 <= q + e < N_USERS]
        hn = np.unique(np.concatenate([X.indices[X.indptr[y]:X.indptr[y + 1]] for y in nb])).astype(np.int64)
        if len(hn): nm[c0:c1] = B[torch.as_tensor(hn, device=DEV)][:, ii].max(0).values.cpu().numpy()
    save("tw", tw); save("ps", ps); np.save(d / "tw_sh.npy", sh); np.save(d / "n3_max.npy", nm); del B; torch.cuda.empty_cache()
    for k, kw in (("l0", dict(lam=250.0)), ("l1", dict(lam=5000.0)), ("b5", dict(b=0.5)), ("eo", dict(content=False))):
        B = make_B(ce, X, TG, rev, **kw); save(k, score(X, B)); del B; torch.cuda.empty_cache()
    for f in E108_FEATS: assert np.isfinite(np.load(d / f"{f}.npy")).all(), f
    (d / "COMPLETE").touch(); print(name, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    tr = load_train(); ce = C3()
    for s in sys.argv[1:]: build(s, tr, ce)
