"""E104 (r103 only): (a) neighbour-transition ridge  (b) user-side ridge with content + file-distance kernels."""
import sys; from e102_lib import *; from e101_feats import CE
mode = sys.argv[1]; ev = Eval(103); X = ev.X.astype(np.float32); ce = CE(); Xc, Xs, B = ce.fit(ev.fit)
ev.B = None
def recB(gen): return ev.rec(gen)
# base = smoothed cEASE (0.0656): blend helper keeps base scores via Xs @ B
Bc = B.cpu(); del B; torch.cuda.empty_cache()
def z(t, x): n = (~x).sum(1, keepdim=True); t = t.masked_fill(x, 0); mu = t.sum(1, keepdim=True) / n; sd = ((t - mu) ** 2 * ~x).sum(1, keepdim=True).div(n).sqrt(); return (t - mu) / (sd + 1e-9)
def evalf(score, ws=(0.1, 0.2, 0.5)):
    """score(us) -> dense; returns alone and blend with smoothed cEASE"""
    Bg = Bc.to(DEV); h = 0; hb = np.zeros(len(ws)); h0 = 0
    for q in range(0, N_USERS, 1000):
        us = np.arange(q, min(q + 1000, N_USERS)); x = torch.tensor(X[us].toarray(), device=DEV) > 0; v = torch.tensor(ev.V[us].toarray(), device=DEV)
        b = torch.tensor(Xs[us].toarray(), dtype=torch.float32, device=DEV) @ Bg; o = score(us)
        h += v.gather(1, o.masked_fill(x, -1e9).topk(20).indices).sum().item(); h0 += v.gather(1, b.masked_fill(x, -1e9).topk(20).indices).sum().item()
        zb, zo = z(b, x), z(o, x)
        for k, w in enumerate(ws): hb[k] += v.gather(1, (zb + w * zo).masked_fill(x, -1e9).topk(20).indices).sum().item()
    del Bg; torch.cuda.empty_cache(); return h / ev.nv, h0 / ev.nv, (hb / ev.nv).round(5)
order_ = ce.smooth  # sparse S (row user, col neighbour) with 1/d weights, +-20
t0 = time.time()
if mode == "a":
    def smooth(W): 
        from src.artifact import file_user_order
        o = file_user_order(); O = [k for k in range(-W, W + 1) if k]
        pm = sp.csr_matrix((np.ones(N_USERS), (o, np.arange(N_USERS))), shape=(N_USERS, N_USERS))
        return (pm @ sp.diags([1.0 / abs(k) for k in O], O, shape=(N_USERS, N_USERS), format="csr") @ pm.T).tocsr()
    for W in (5, 20):
        N = (smooth(W) @ X).astype(np.float32).tocsr()
        Nd = N.copy(); S_N = torch.tensor((N.T @ N).toarray(), device="cpu").float(); NX = torch.tensor((N.T @ X).toarray(), device="cpu").float()
        for lam in (30.0, 300.0, 3000.0):
            for res in (0, 1):
                G = S_N.to(DEV); G.diagonal().add_(lam); R = NX.to(DEV)
                if res:   # target = residual of the cEASE own score
                    R = NX.to(DEV) - torch.tensor((N.T @ X).toarray(), device=DEV).float() @ Bc.to(DEV)
                L = torch.linalg.cholesky(G); del G; B2 = torch.cholesky_solve(R, L); del R, L
                a, b0, bl = evalf(lambda us: torch.tensor(N[us].toarray(), device=DEV) @ B2); print(f"W{W} lam{lam:.0f} res{res} alone {a:.5f} base {b0:.5f} blend {bl} {time.time() - t0:.0f}s", flush=True)
                del B2; torch.cuda.empty_cache()
else:
    C = Content(); ni = np.maximum(np.asarray(X.sum(0)).ravel(), 1)
    E = user_profile(X, C, dict(bge=1.0, clip=0.7))
    o = ce.smooth
    def solve(p):
        Xw = (X @ sp.diags(np.sqrt((ni / ni.mean()) ** -p["b"]))).astype(np.float32).tocsr()
        K = torch.zeros(N_USERS, N_USERS, device=DEV); Xt = torch.sparse_csr_tensor(torch.tensor(Xw.indptr), torch.tensor(Xw.indices.astype(np.int32)), torch.tensor(Xw.data), size=Xw.shape).to(DEV)
        for q in range(0, N_USERS, 1000):
            us = np.arange(q, min(q + 1000, N_USERS)); r = torch.sparse.mm(Xt, torch.tensor(Xw[us].toarray(), device=DEV).T).T
            if p["wc"]: r += p["wc"] * (E[us] @ E.T)
            if p["g"]:
                r += p["g"] * torch.tensor(o[us].toarray(), dtype=torch.float32, device=DEV)
            K[q:q + 1000] = r
        A = torch.empty(N_USERS, N_ITEMS, device="cpu"); K.diagonal().add_(p["lam"])
        for q in range(0, N_ITEMS, 2500):                        # CG on (K+lam) A = X
            Y = torch.tensor(X[:, q:q + 2500].toarray(), device=DEV); x = torch.zeros_like(Y); r = Y.clone(); d = r.clone(); rs = (r * r).sum(0)
            for _ in range(40):
                Kd = K @ d; al = rs / ((d * Kd).sum(0) + 1e-12); x += al * d; r -= al * Kd; rn = (r * r).sum(0); d = r + (rn / (rs + 1e-12)) * d; rs = rn
            A[:, q:q + 2500] = x.cpu(); del Y, x, r, d
        del K; torch.cuda.empty_cache(); return A
    # zero-diagonal ridge: LOO score of an unseen item = -A_ui / P_uu -> per-user scale only, so rank by -A
    for p in [dict(b=0.3, wc=0.0, g=0.0, lam=10.0), dict(b=0.3, wc=0.0, g=0.0, lam=50.0), dict(b=0.3, wc=5.0, g=0.0, lam=50.0), dict(b=0.3, wc=5.0, g=5.0, lam=50.0), dict(b=0.6, wc=5.0, g=5.0, lam=50.0), dict(b=0.3, wc=20.0, g=5.0, lam=50.0), dict(b=0.3, wc=5.0, g=20.0, lam=50.0), dict(b=0.3, wc=5.0, g=5.0, lam=200.0)]:
        try:
            A = solve(p); a, b0, bl = evalf(lambda us: -A[us].to(DEV)); print(p, f"alone {a:.5f} base {b0:.5f} blend {bl} {time.time() - t0:.0f}s", flush=True); del A
        except Exception as e: print(p, "fail", str(e)[:100], flush=True); torch.cuda.empty_cache()
