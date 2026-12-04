"""E122: ce4 = ce3 + CLIP ViT-L/14 gram (3.0), lambda 1400 (r103 tuned, E117). c4_z c4_pct c4_max. CF + Content, no artifact; store's own history only."""
import sys; from e106_feats import *; import e106_feats as E6
def main():
    ce = C3(); e = np.load(PROC / "emb" / "clipl.npy").astype(np.float32); e -= e.mean(0); e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9; ce.side = ce.side + 3.0 * torch.tensor(e @ e.T); E6.LAM = 1400.0; tr = load_train()
    for n in sys.argv[1:]:
        d = CACHE / f"e122_{n}"; d.mkdir(parents=True, exist_ok=True); ms, hist = store_and_hist(n, tr); X, B = ce.fit3(hist, review_sim(hist)); u, i = np.asarray(ms.user_id, np.int64), np.asarray(ms.item_id, np.int64); ub = np.searchsorted(u, np.arange(N_USERS + 1)); raw, mx = np.zeros(len(u), np.float32), np.zeros(len(u), np.float32)
        for x in range(N_USERS):
            c0, c1 = ub[x], ub[x + 1]
            if c0 == c1 or X.indptr[x] == X.indptr[x + 1]: continue
            w = B[torch.as_tensor(X.indices[X.indptr[x]:X.indptr[x + 1]].astype(np.int64), device=DEV)][:, torch.as_tensor(i[c0:c1], device=DEV)]; raw[c0:c1] = w.sum(0).cpu().numpy(); mx[c0:c1] = w.max(0).values.cpu().numpy()
        z, pc = zp(u, raw); np.save(d / "c4_z.npy", z); np.save(d / "c4_pct.npy", pc); np.save(d / "c4_max.npy", mx); (d / "COMPLETE").touch(); del B; torch.cuda.empty_cache(); print(n, "done", flush=True)
main()
