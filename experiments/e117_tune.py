"""E117 (r103 only): replace / add stronger embedding grams in tuned ce3. gate: ce3 own 0.06608 x 1.03 = 0.0681"""
import sys; from e102_lib import *; from e106_feats import C3, W, LAM, GAM; from src.rerank_v4 import review_sim
ev = Eval(103); X = ev.X.astype(np.float32).tocsr(); c3 = C3(); p = c3.p; rev = torch.tensor(review_sim(ev.fit)).half(); TG = c3.time_gram(ev.fit).cpu(); base = c3.side.clone(); del c3; torch.cuda.empty_cache()
C0 = torch.tensor((X.T @ X).toarray()) + GAM * TG; del TG; ni = torch.tensor(np.asarray(X.sum(0)).ravel(), dtype=torch.float32, device=DEV).clamp(min=1); di = (ni / ni.mean()).pow(-p["b"])
def gr(n): e = np.load(PROC / "emb" / f"{n}.npy").astype(np.float32); e -= e.mean(0); e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9; return torch.tensor(e, device=DEV)
names = sys.argv[1:]; E_ = {n: gr(n) for n in names + ["bge", "clip"]}
def score(w, lam=LAM):
    G = C0.to(DEV); dg = G.diagonal().clone(); G *= di[:, None] * di[None]; G += base.to(DEV); G += rev.to(DEV).float() * W["rev"]
    for n, v in w.items():
        if v: G.addmm_(E_[n], E_[n].T, alpha=v)
    G.diagonal().add_(lam + p["drop"] / (1 - p["drop"]) * dg); L = torch.linalg.cholesky(G); del G; P = torch.cholesky_inverse(L); del L; B = -P / P.diagonal()[None]; B.diagonal().zero_(); del P; B *= di[:, None]; B /= di[None]; r = 0
    for s0 in range(0, N_USERS, 1000):
        us = np.arange(s0, min(s0 + 1000, N_USERS)); x = torch.tensor(X[us].toarray(), device=DEV); r += torch.tensor(ev.V[us].toarray(), device=DEV).gather(1, (x @ B).masked_fill(x > 0, -1e9).topk(20).indices).sum().item()
    del B; torch.cuda.empty_cache(); return r / ev.nv
best = score({}); print("ce3", round(best, 5), flush=True); w = {}; lam = LAM
for rnd in (0, 1):
    for n in names + ["bge", "clip"]:
        for v in ((3.0, 8.0, 20.0) if rnd == 0 else (w.get(n, 0) * 0.5, w.get(n, 0) * 2)) if n in names else (-float(p[n]) * 0.99,):
            if n in names and not v: continue
            c = {**w, n: v}; r = score(c, lam); print(c, lam, round(r, 5), "*" if r > best else "", flush=True)
            if r > best: best, w = r, c
    for l in (lam * 0.7, lam * 1.4):
        r = score(w, l); print("lam", l, round(r, 5), "*" if r > best else "", flush=True)
        if r > best: best, lam = r, l
print("BEST", best, w, lam, "gain", best / 0.06608 - 1); json.dump(dict(w=w, lam=lam, r103=best, names=names), open(ROOT / "experiments/e117_best.json", "w"))
