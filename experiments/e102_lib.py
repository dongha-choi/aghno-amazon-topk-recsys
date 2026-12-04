"""E102: re-tuned CF families with content (GPU). tuning target: r103 full-catalogue R@20 (r101/r102 never read here)."""
import sys, json, time; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, pandas as pd, torch, scipy.sparse as sp
from src import cf
from src.data import PROC, N_USERS, N_ITEMS, load_train, load_item_meta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
DEV = "cuda"


class Content:
    """item content only (no interactions)"""
    def __init__(s):
        s.E = {}
        for n in ("bge", "clip"):
            e = np.load(PROC / "emb" / f"{n}.npy").astype(np.float32); e -= e.mean(0); s.E[n] = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
        m = load_item_meta(["item_id", "store", "categories", "title"]).set_index("item_id").reindex(range(N_ITEMS))
        s.T = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english").fit_transform(m.title.fillna("").astype(str)).astype(np.float32).tocsr()
        s.L = {k: pd.factorize(m[c].map(str))[0] for c, k in (("store", "store"), ("categories", "cat"))}

    def gram(s, k):
        if k == "title": return torch.tensor((s.T @ s.T.T).toarray(), device=DEV)
        if k in s.E: e = torch.tensor(s.E[k], device=DEV); return e @ e.T
        q = torch.tensor(s.L[k], device=DEV); return (q[:, None] == q[None]).float()

    def feats(s, w):
        """dense feature matrix F (n_items x d): whitened-scale concat for iALS priors; w = weights per block"""
        out = []
        for n in ("bge", "clip"):
            U, S, _ = np.linalg.svd(s.E[n], full_matrices=False); out.append(w[n] * (U[:, :160] * S[:160]))
        for k in ("store", "cat"):
            M = sp.csr_matrix((np.ones(N_ITEMS, np.float32), (np.arange(N_ITEMS), s.L[k])))
            keep = np.asarray(M.sum(0)).ravel() >= (4 if k == "store" else 2); M = M[:, keep]
            if M.shape[1] > 1200: M = M[:, np.argsort(-np.asarray(M.sum(0)).ravel())[:1200]]
            out.append(w[k] * M.toarray())
        out.append(w["title"] * TruncatedSVD(200, random_state=0).fit_transform(s.T))
        F = np.concatenate(out + [np.ones((N_ITEMS, 1), np.float32)], 1).astype(np.float32)
        return torch.tensor(F, device=DEV)


def gram_w(X, a, b=0.0):
    nu = np.maximum(np.asarray(X.sum(1)).ravel(), 1); ni = np.maximum(np.asarray(X.sum(0)).ravel(), 1)
    Y = (sp.diags(np.sqrt((nu / nu.mean()) ** -a)) @ X).astype(np.float32)
    return torch.tensor((Y.T @ Y).toarray(), device=DEV), torch.tensor(ni, dtype=torch.float32, device=DEV), torch.tensor(nu, dtype=torch.float32, device=DEV)


def knn_B(X, p, side):
    """S_ij = (C_ij + sum w_k gram_k)^pw / ((n_i+sh)^pi (n_j+sh)^pj); RP3beta(alpha,beta) = a:alpha pi:alpha pj:beta"""
    G, ni, _ = gram_w(X, p["a"])
    for k in ("title", "bge", "clip", "store", "cat"):
        if p[k]: G += side(k).clamp(min=0).pow(p["cp"]) * p[k]
    G.diagonal().zero_()
    if p["pw"] != 1: G = G.pow(p["pw"])
    G /= (ni + p["sh"]).pow(p["pi"])[:, None]; G /= (ni + p["sh"]).pow(p["pj"])[None]
    return G


def ials(X, p, F=None, iters=12, seed=0, pre=None):
    """iALS (unobserved weight p.a0) with Rendle-2021 frequency-scaled reg lam*(n + a0*N)^nu, optional item prior V ~ F W."""
    f = int(p["f"]); g = torch.Generator(DEV).manual_seed(seed)
    U = torch.randn(N_USERS, f, device=DEV, generator=g) * 0.1 / f ** .5; V = torch.randn(N_ITEMS, f, device=DEV, generator=g) * 0.1 / f ** .5
    X = X.tocsr(); XT = X.T.tocsr(); a0 = p["a0"]; FP = None; W0 = None
    if F is not None and p["pr"]:
        A = F.T @ F; A.diagonal().add_(p["ridge"]); FP = torch.linalg.cholesky(A)
    def solve(M, Y, n_other, prior=None):
        n = torch.tensor(np.diff(M.indptr), dtype=torch.float32, device=DEV); e = n + a0 * n_other; lam = p["lam"] * (e / e.mean()).pow(p["nu"])
        YY = a0 * (Y.T @ Y); Z = torch.empty(M.shape[0], f, device=DEV); order = np.argsort(np.diff(M.indptr)); bs = max(32, int(256 * (512 / f) ** 2 / 2)); bs = min(bs, 1024)
        ind = torch.tensor(M.indices.astype(np.int64), device=DEV)
        for s in range(0, len(order), bs):
            r = order[s:s + bs]; L = np.diff(M.indptr)[r]; mx = max(int(L.max()), 1)
            if mx * len(r) * f > 3e8:
                parts = np.array_split(r, int(np.ceil(mx * len(r) * f / 3e8)))
            else: parts = [r]
            for q in parts:
                if len(q) == 0: continue
                l = torch.tensor(np.diff(M.indptr)[q], device=DEV); m = max(int(l.max()), 1); st = torch.tensor(M.indptr[q].astype(np.int64), device=DEV)
                o = torch.arange(m, device=DEV)[None]; mask = o < l[:, None]; idx = ind[(st[:, None] + o).clamp(max=len(ind) - 1)]
                T = Y[idx] * mask[..., None]; A = torch.baddbmm(YY[None].expand(len(q), f, f), T.transpose(1, 2), T)
                b = T.sum(1); lq = lam[torch.as_tensor(q, device=DEV)]; A.diagonal(dim1=1, dim2=2).add_(lq[:, None])
                if prior is not None: b = b + lq[:, None] * prior[torch.as_tensor(q, device=DEV)]
                Z[torch.as_tensor(q, device=DEV)] = torch.cholesky_solve(b[..., None], torch.linalg.cholesky(A))[..., 0]; del T, A
        return Z
    for it in range(iters):
        U = solve(X, V, N_ITEMS)
        pr = None
        if FP is not None and it >= 1: pr = p["pr"] * (F @ torch.cholesky_solve(F.T @ V, FP))
        V = solve(XT, U, N_USERS, pr)
        if FP is not None and it == iters - 1: break
    U = solve(X, V, N_ITEMS)
    return U, V


def uknn_scores(X, p, E=None, batch=1000):
    """yields (users, dense scores). sim(u,v) = (x_u D x_v + w <prof_u, prof_v>) / ((n_u+sh)^pu (n_v+sh)^pv); top-K, power pw."""
    ni = np.maximum(np.asarray(X.sum(0)).ravel(), 1); nu = np.maximum(np.asarray(X.sum(1)).ravel(), 1)
    Xw = (X @ sp.diags((ni / ni.mean()) ** -p["b"])).astype(np.float32).tocsr(); XT = torch.sparse_csr_tensor(torch.tensor(X.indptr), torch.tensor(X.indices.astype(np.int32)), torch.tensor(X.data.astype(np.float32)), size=X.shape).to(DEV)
    n = torch.tensor(nu, dtype=torch.float32, device=DEV); iw = torch.tensor(ni, dtype=torch.float32, device=DEV).pow(-p["bj"])
    Xs = torch.sparse_csr_tensor(torch.tensor(X.indptr), torch.tensor(X.indices.astype(np.int32)), torch.tensor(X.data.astype(np.float32)), size=X.shape).to(DEV)
    Xt = X.T.tocsr(); Xt = torch.sparse_csr_tensor(torch.tensor(Xt.indptr), torch.tensor(Xt.indices.astype(np.int32)), torch.tensor(Xt.data.astype(np.float32)), size=Xt.shape).to(DEV)
    for s in range(0, N_USERS, batch):
        us = np.arange(s, min(s + batch, N_USERS)); x = torch.tensor(Xw[us].toarray(), device=DEV)
        S = torch.sparse.mm(Xs, x.T)                      # n_users x batch
        if E is not None and p["wc"]: S += p["wc"] * (E @ E[us].T).clamp(min=0)
        S[torch.as_tensor(us, device=DEV), torch.arange(len(us), device=DEV)] = 0
        S /= (n + p["sh"]).pow(p["pv"])[:, None]; S /= (n[us] + p["sh"]).pow(p["pu"])[None]
        v, j = S.topk(int(p["K"]), 0); S2 = torch.zeros_like(S).scatter_(0, j, v.pow(p["pw"]))
        yield us, torch.sparse.mm(Xt, S2).T * iw[None]


def user_profile(X, C, w):
    """content profile per user: normalised mean of weighted content vectors (bge, clip, store one-hot svd)"""
    out = []
    for n in ("bge", "clip"):
        e = (X @ C.E[n]); out.append(w[n] * e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9))
    return torch.tensor(np.concatenate(out, 1).astype(np.float32), device=DEV)


class Eval:
    """split: 103 for tuning. base = cEASE scores of the same fit -> blend gain of new score (z) as a novelty measure"""
    def __init__(s, seed=103):
        from src.split import random_split
        tr = load_train(); s.fit, s.val = random_split(tr, 0.1, seed=seed); s.X = cf.to_csr(s.fit); s.X.data[:] = 1
        s.V = cf.to_csr(s.val); s.V.data[:] = 1; s.nv = float(np.minimum(np.asarray(s.V.sum(1)).ravel(), 20).sum()); s.hb = None

    def base(s, B): s.B = B.cpu()

    def rec(s, gen, blend=(0.2, 0.5)):
        """R@20 of scores from gen; with base: R@20 of base_z + w*z for w in blend (z over non-history items)"""
        h = 0; hb = np.zeros(len(blend)); h0 = 0
        B = s.B.to(DEV) if s.hb is not None or hasattr(s, "B") else None
        for us, o in gen:
            x = torch.tensor(s.X[us].toarray(), device=DEV) > 0; v = torch.tensor(s.V[us].toarray(), device=DEV)
            o = o.masked_fill(x, -1e9); h += v.gather(1, o.topk(20).indices).sum().item()
            if B is not None:
                q = torch.tensor(s.X[us].toarray(), device=DEV) @ B
                def z(t): mk = ~x; n = mk.sum(1, keepdim=True); t = t.masked_fill(x, 0); mu = t.sum(1, keepdim=True) / n; sd = ((t - mu) ** 2 * mk).sum(1, keepdim=True).div(n).sqrt(); return (t - mu) / (sd + 1e-9)
                zb, zo = z(q), z(o)
                for k, w in enumerate(blend): hb[k] += v.gather(1, (zb + w * zo).masked_fill(x, -1e9).topk(20).indices).sum().item()
        return h / s.nv, (hb / s.nv)

    def gen_B(s, B):
        for q in range(0, N_USERS, 1000):
            us = np.arange(q, min(q + 1000, N_USERS)); yield us, torch.tensor(s.X[us].toarray(), device=DEV) @ B

    def gen_UV(s, U, V):
        for q in range(0, N_USERS, 1000):
            us = np.arange(q, min(q + 1000, N_USERS)); yield us, U[us] @ V.T
