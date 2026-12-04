"""E106: cEASE variant ce3 = tuned cEASE (E101) + review TF-IDF gram (20) + item features TF-IDF gram (2), lambda 1000, and the
co-occurrence gram weighted by time proximity 1 + exp(-|dt|/120 days) (hyper-parameters from r103 only, E103/E105).
  c3_raw c3_z c3_pct c3_max c3_top2 : own profile (CF + Content). No artifact.
Leak: grams, reviews, timestamps of the store's OWN history only.   python experiments/e106_feats.py r101 n101 ..."""
import sys; from e102_lib import *; from e101_feats import CE
from src.rerank_v4 import review_sim
from e063_simfeat import store_and_hist
from e099_cease import zp
CACHE = PROC / "cache"; C3_FEATS = ["c3_raw", "c3_z", "c3_pct", "c3_max", "c3_top2"]
W = dict(rev=20.0, feat=2.0); LAM = 1000.0; TAU = 120.0; GAM = 1.0


class C3(CE):
    def __init__(s):
        super().__init__(); m = load_item_meta(["item_id", "features"]).set_index("item_id").reindex(range(N_ITEMS))
        T = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.3, sublinear_tf=True, stop_words="english", max_features=150000).fit_transform(m.features.fillna("").astype(str)).astype(np.float32).tocsr()
        s.side = s.side + W["feat"] * torch.tensor((T @ T.T).toarray().astype(np.float32))

    def time_gram(s, hist):
        o = np.lexsort((hist.item_id.to_numpy(), hist.user_id.to_numpy())); u = hist.user_id.to_numpy()[o]; i = torch.as_tensor(hist.item_id.to_numpy()[o].astype(np.int64), device=DEV); t = torch.as_tensor(hist.timestamp.to_numpy()[o] / 8.64e7, dtype=torch.float32, device=DEV)
        st = np.flatnonzero(np.r_[True, u[1:] != u[:-1]]); ln = np.diff(np.r_[st, len(u)]); G = torch.zeros(N_ITEMS, N_ITEMS, device=DEV)
        for s0 in range(0, len(st), 400):
            pa, pb = [], []
            for a, n in zip(st[s0:s0 + 400], ln[s0:s0 + 400]): r = np.arange(a, a + n); pa.append(np.repeat(r, n)); pb.append(np.tile(r, n))
            pa, pb = (torch.as_tensor(np.concatenate(x), device=DEV) for x in (pa, pb)); G.index_put_((i[pa], i[pb]), torch.exp(-(t[pa] - t[pb]).abs() / TAU), accumulate=True)
        return G

    def fit3(s, hist, rev):
        X = cf.to_csr(hist).astype(np.float32); X.data[:] = 1; p = s.p
        n_i = torch.tensor(np.asarray(X.sum(0)).ravel(), dtype=torch.float32, device=DEV).clamp(min=1); di = (n_i / n_i.mean()).pow(-p["b"])
        G = torch.tensor((X.T @ X).toarray(), device=DEV) + GAM * s.time_gram(hist); dg = G.diagonal().clone(); G *= di[:, None] * di[None]; G += s.side.to(DEV); G += torch.tensor(rev, device=DEV) * W["rev"]
        G.diagonal().add_(LAM + p["drop"] / (1 - p["drop"]) * dg)
        P = torch.cholesky_inverse(torch.linalg.cholesky(G)); del G; B = -P / P.diagonal()[None]; B.diagonal().zero_(); del P; B *= di[:, None]; B /= di[None]; return X, B


def build(name, train, ce):
    d = CACHE / f"e106_c3_{name}"
    if (d / "COMPLETE").exists(): return
    d.mkdir(parents=True, exist_ok=True); t0 = time.time(); ms, hist = store_and_hist(name, train); rev = review_sim(hist); X, B = ce.fit3(hist, rev); del rev
    u, i = np.asarray(ms.user_id, np.int64), np.asarray(ms.item_id, np.int64); assert (np.diff(u) >= 0).all(); ub = np.searchsorted(u, np.arange(N_USERS + 1)); O = {k: np.empty(len(u), np.float32) for k in ("raw", "max", "top2")}
    for s0 in range(0, N_USERS, 500):
        us = np.arange(s0, min(s0 + 500, N_USERS)); a, b = ub[us[0]], ub[us[-1] + 1]; O["raw"][a:b] = (torch.tensor(X[us].toarray(), dtype=torch.float32, device=DEV) @ B)[torch.as_tensor(u[a:b] - s0, device=DEV), torch.as_tensor(i[a:b], device=DEV)].cpu().numpy()
        for x in us:
            c0, c1 = ub[x], ub[x + 1]
            if c0 == c1 or X.indptr[x] == X.indptr[x + 1]: continue
            h = torch.as_tensor(X.indices[X.indptr[x]:X.indptr[x + 1]].astype(np.int64), device=DEV); w = B[h][:, torch.as_tensor(i[c0:c1], device=DEV)]
            k = w.topk(min(2, len(h)), 0).values; O["max"][c0:c1] = k[0].cpu().numpy(); O["top2"][c0:c1] = k[-1].cpu().numpy()
    z, pc = zp(u, O["raw"]); np.save(d / "c3_raw.npy", O["raw"]); np.save(d / "c3_max.npy", O["max"]); np.save(d / "c3_top2.npy", O["top2"]); np.save(d / "c3_z.npy", z); np.save(d / "c3_pct.npy", pc)
    for f in C3_FEATS: assert np.isfinite(np.load(d / f"{f}.npy")).all()
    (d / "COMPLETE").touch(); del B; torch.cuda.empty_cache(); print(name, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    tr = load_train(); ce = C3()
    for s in sys.argv[1:]: build(s, tr, ce)
