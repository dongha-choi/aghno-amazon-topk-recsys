"""E115: tuned file-neighbour kernel (K 50, d^-0.5; r103 only) and its combination with own-profile ce3.  ALL columns use the ARTIFACT.
  k5_z k5_pct : N = sum_v d^-p x_v ; cb_z cb_pct : z(ce3) + w z(N) (z over the full non-history catalogue)
Leak: store's OWN history only.   python experiments/e115_feats.py r101 n101 ... -> cache/e115_<store>/"""
import sys; from e115_tune import *; from e063_simfeat import store_and_hist; from e099_cease import zp
CACHE = PROC / "cache"; E115_FEATS = ["k5_z", "k5_pct", "cb_z", "cb_pct"]
def build(name, train, c3, S, p):
    d = CACHE / f"e115_{name}"
    if (d / "COMPLETE").exists(): return
    d.mkdir(parents=True, exist_ok=True); t0 = time.time(); ms, hist = store_and_hist(name, train); X = cf.to_csr(hist).astype(np.float32); X.data[:] = 1; X.sort_indices()
    u, i = np.asarray(ms.user_id, np.int64), np.asarray(ms.item_id, np.int64); assert (np.diff(u) >= 0).all(); ub = np.searchsorted(u, np.arange(N_USERS + 1))
    B = make_B(c3, X, c3.time_gram(hist).cpu(), review_sim(hist)); torch.cuda.empty_cache(); N = (S @ X).astype(np.float32).tocsr(); O = {k: np.empty(len(u), np.float32) for k in ("k5", "cb")}
    for s0 in range(0, N_USERS, 1000):
        us = np.arange(s0, min(s0 + 1000, N_USERS)); a, b = ub[us[0]], ub[us[-1] + 1]; x = torch.tensor(X[us].toarray(), device=DEV); n = zt(torch.tensor(N[us].toarray(), device=DEV), x); c = zt(x @ B, x) + p["w"] * n
        ix = (torch.as_tensor(u[a:b] - s0, device=DEV), torch.as_tensor(i[a:b], device=DEV)); O["k5"][a:b] = n[ix].cpu().numpy(); O["cb"][a:b] = c[ix].cpu().numpy()
    del B; torch.cuda.empty_cache()
    for k, v in O.items():
        assert np.isfinite(v).all(); z, pc = zp(u, v); assert np.isfinite(z).all(); np.save(d / f"{k}_z.npy", z); np.save(d / f"{k}_pct.npy", pc)
    (d / "COMPLETE").touch(); print(name, f"{time.time() - t0:.0f}s", flush=True)
if __name__ == "__main__":
    p = json.load(open(ROOT / "experiments/e115_best.json")); S = kernel(p["K"], p["p"]); tr = load_train(); c3 = C3()
    for s in sys.argv[1:]: build(s, tr, c3, S, p)
