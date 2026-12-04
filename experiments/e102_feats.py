"""E102: re-tuned CF (content-prior iALS, generalised ItemKNN/RP3, content UserKNN; tuned on r103 only) as candidate row features.
  ic_z ic_pct            iALS with content prior + frequency-scaled reg (mean of 2 seeds)      CF + Content
  ic_smax ic_smean       cosine of its item vectors: candidate vs the user's history            CF + Content
  kn_z kn_pct kn_max     generalised ItemKNN + content similarity (sum / max contribution)      CF + Content
Artifact: none used. Leak: every matrix uses the store's OWN history only; item content is static; tuning never read r101/r102.
  python experiments/e102_feats.py r101 n101 ...   -> cache/e102_cf_<store>/"""
import sys; from e102_lib import *
from e063_simfeat import store_and_hist
from e099_cease import zp
CACHE = PROC / "cache"
FEATS_CF = ["ic_z", "ic_pct", "ic_smax", "ic_smean", "kn_z", "kn_pct", "kn_max"]   # un_* (UserKNN) failed the r103 blend rule
P = lambda f: json.load(open(ROOT / "experiments" / "e102" / f"best_{f}.json"))["p"]


def build(name, train, C):
    d = CACHE / f"e102_cf_{name}"
    if (d / "COMPLETE").exists(): return
    d.mkdir(parents=True, exist_ok=True); t0 = time.time(); ms, hist = store_and_hist(name, train)
    X = cf.to_csr(hist).astype(np.float32); X.data[:] = 1; X.sort_indices()
    u, i = np.asarray(ms.user_id, np.int64), np.asarray(ms.item_id, np.int64); assert (np.diff(u) >= 0).all(); ub = np.searchsorted(u, np.arange(N_USERS + 1))
    def rows(gen, out):
        for us, S in gen:
            a, b = ub[us[0]], ub[us[-1] + 1]; out[a:b] = S[torch.as_tensor(u[a:b] - us[0], device=DEV), torch.as_tensor(i[a:b], device=DEV)].float().cpu().numpy()
        return out
    def save(k, x): z, pc = zp(u, x); np.save(d / f"{k}_z.npy", z); np.save(d / f"{k}_pct.npy", pc)
    def perhist(W, cos):
        mx, mn = np.zeros(len(u), np.float32), np.zeros(len(u), np.float32)
        for x in range(N_USERS):
            c0, c1 = ub[x], ub[x + 1]
            if c0 == c1 or X.indptr[x] == X.indptr[x + 1]: continue
            h = torch.as_tensor(X.indices[X.indptr[x]:X.indptr[x + 1]].astype(np.int64), device=DEV); c = torch.as_tensor(i[c0:c1], device=DEV)
            w = (W[h] @ W[c].T) if cos else W[h][:, c]
            mx[c0:c1] = w.max(0).values.cpu().numpy(); mn[c0:c1] = w.mean(0).cpu().numpy()
        return mx, mn
    # iALS
    p = P("ials2"); F = C.feats(dict(bge=p["wb"], clip=p["wc"], store=p["ws"], cat=p["wk"], title=p["wt"])); acc = np.zeros(len(u), np.float32)
    for sd in (0, 1):
        U, V = ials(X, p, F, seed=sd)
        acc += rows(((np.arange(q, min(q + 1000, N_USERS)), U[q:q + 1000] @ V.T) for q in range(0, N_USERS, 1000)), np.empty(len(u), np.float32))
        if sd == 0: Vn = V / (V.norm(dim=1, keepdim=True) + 1e-9)
        del U, V
    del F; save("ic", acc); mx, mn = perhist(Vn, True); np.save(d / "ic_smax.npy", mx); np.save(d / "ic_smean.npy", mn); del Vn; torch.cuda.empty_cache()
    # ItemKNN
    B = knn_B(X, P("knn"), C.gram); o = rows(((np.arange(q, min(q + 1000, N_USERS)), torch.tensor(X[q:q + 1000].toarray(), device=DEV) @ B) for q in range(0, N_USERS, 1000)), np.empty(len(u), np.float32))
    save("kn", o); mx, _ = perhist(B, False); np.save(d / "kn_max.npy", mx); del B; torch.cuda.empty_cache()
    for f in FEATS_CF: assert np.isfinite(np.load(d / f"{f}.npy")).all(), f
    (d / "COMPLETE").touch(); print(name, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    tr = load_train(); C = Content()
    for s in sys.argv[1:]: build(s, tr, C)
