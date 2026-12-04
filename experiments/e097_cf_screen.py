"""E097 screen (no submission): CF families never tried here -> do their scores add to the current V2 blend?
  ease   control (EASE is already a feature)
  cease  collective EASE: G = X'X + a * Fbge Fbge' + b * store/cat one-hot gram (Content + CF)
  vae    MultVAE (hidden 600, latent 200, partial regularisation), mean of 3 seeds (CF, neural)
Fit on the split's fit only (no hold-out); artifact not used. Judgement: base + g*z(score), g picked on the opposite fold.
PRE-REGISTERED: a model continues only if cross-fit delta (mean of the 2 folds) >= +0.0003 in BOTH splits and pooled >= +0.0006
(pooled = the E030 pass bar); otherwise closed. Hyper-parameters below are fixed up front; VAE epochs are selected on a 5%
user holdout of fit, not on val; cease weights a,b fixed, no search.
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
import v2_judge as VJ, e030_eval as E
from src import cf, ranker as RK
from src.data import PROC, N_USERS, N_ITEMS
import src.data as SD
DEV = "cuda"; G = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def zs(x, u):
    S = pd.DataFrame({"u": u, "s": x}); g = S.groupby("u").s
    return ((S.s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


def meta_gram():
    m = SD.load_item_meta() if hasattr(SD, "load_item_meta") else SD.load_meta()
    m = m.set_index("item_id").reindex(range(N_ITEMS))
    out = torch.zeros(N_ITEMS, N_ITEMS, device=DEV)
    for c in ("store", "main_category"):
        if c in m:
            k = torch.tensor(pd.factorize(m[c].astype(str))[0], device=DEV)
            out += (k[:, None] == k[None, :]).float() * (1.0 if c == "store" else 0.0)
    return out


def ease_scores(X, extra=None, lam=500.0):
    A = torch.tensor(X.toarray(), dtype=torch.float32, device=DEV)
    g = A.T @ A
    if extra is not None: g = g + extra
    g.diagonal().add_(lam)
    P = torch.cholesky_inverse(torch.linalg.cholesky(g)); del g
    B = -P / P.diagonal()[None, :]; B.diagonal().zero_(); del P
    return lambda us: A[torch.as_tensor(us, device=DEV)] @ B


class VAE(nn.Module):
    def __init__(s, n, h=600, z=200):
        super().__init__(); s.e1 = nn.Linear(n, h); s.mu = nn.Linear(h, z); s.lv = nn.Linear(h, z); s.d1 = nn.Linear(z, h); s.d2 = nn.Linear(h, n)
    def forward(s, x):
        h = torch.tanh(s.e1(Fn.dropout(Fn.normalize(x), 0.5, s.training))); mu, lv = s.mu(h), s.lv(h)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if s.training else mu
        return s.d2(torch.tanh(s.d1(z))), mu, lv


def vae_scores(X, seeds=(0, 1, 2), epochs=60):
    A = X.tocsr(); nets = []
    rng = np.random.default_rng(1); iv = rng.choice(N_USERS, N_USERS // 20, replace=False); tr = np.setdiff1d(np.arange(N_USERS), iv)
    for sd in seeds:
        torch.manual_seed(sd); r = np.random.default_rng(sd)
        net = VAE(N_ITEMS).to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3); best = (-1, None); step = 0; bad = 0
        # inner holdout: 20% of the inner users' fit items hidden
        Aiv = A[iv].toarray(); hid = (np.random.default_rng(2).random(Aiv.shape) < 0.2) & (Aiv > 0); Xin = torch.tensor(Aiv * ~hid, dtype=torch.float32)
        for ep in range(epochs):
            net.train(); p = r.permutation(tr)
            for s0 in range(0, len(p), 500):
                x = torch.tensor(A[p[s0:s0 + 500]].toarray(), dtype=torch.float32, device=DEV)
                o, mu, lv = net(x); step += 1; beta = min(0.2, 0.2 * step / 3000)
                loss = -(Fn.log_softmax(o, 1) * x).sum(1).mean() + beta * (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean())
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval(); hit = 0
            with torch.no_grad():
                for s0 in range(0, len(iv), 500):
                    x = Xin[s0:s0 + 500].to(DEV); o = net(x)[0].masked_fill(x > 0, -1e9).topk(20).indices.cpu().numpy()
                    hit += np.take_along_axis(hid[s0:s0 + 500], o, 1).sum()
            rr = hit / hid.sum()
            if rr > best[0]: best = (rr, {k: v.clone() for k, v in net.state_dict().items()}, ep + 1); bad = 0
            else:
                bad += 1
                if bad >= 8: break
        net.load_state_dict(best[1]); net.eval(); nets.append(net); print(f"  vae seed {sd}: inner R@20 {best[0]:.4f} ep {best[2]}", flush=True)
    def f(us):
        x = torch.tensor(A[us].toarray(), dtype=torch.float32, device=DEV)
        with torch.no_grad(): return sum(Fn.log_softmax(n(x)[0], 1) for n in nets)
    return f


def main():
    res = {}
    bg = np.load(PROC / "emb" / "bge.npy").astype(np.float32); bg = bg - bg.mean(0); bg /= np.linalg.norm(bg, axis=1, keepdims=True) + 1e-9
    for s in (101, 102):
        fit, gt = E.gt_of(s); X = cf.to_csr(fit); res[s] = {}
        Fb = torch.tensor(bg, device=DEV)
        for name in ("ease", "cease", "vae"):
            if name == "ease": f = ease_scores(X)
            elif name == "cease":
                K = (Fb @ Fb.T) * 20.0; K += meta_gram() * 5.0
                f = ease_scores(X, K); del K
            else: f = vae_scores(X)
            hits = {}; alone = [0, 0]
            for fold, (tr, ev) in E.fold_users().items():
                k = fold.replace("->", "")
                keys = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s{s}_r1_{k}.parquet", columns=["user_id", "item_id"])
                u, i = keys.user_id.to_numpy(), keys.item_id.to_numpy()
                base = VJ.comp(keys, "lgb_fix_pnqw", s, k, [1, 2]) + VJ.comp(keys, "dine070sim_nb3", s, k, [1, 2])
                t = np.empty(len(u), np.float32); uu = np.unique(u)
                for s0 in range(0, len(uu), 1000):
                    us = uu[s0:s0 + 1000]; M = f(us)
                    a, b = np.searchsorted(u, us[0]), np.searchsorted(u, us[-1], "right")
                    t[a:b] = M[torch.as_tensor(np.searchsorted(us, u[a:b]), device=DEV), torch.as_tensor(i[a:b].astype(np.int64), device=DEV)].cpu().numpy()
                t = zs(t, u)
                h, d = RK.hits(RK.top20(u, i, t), gt, ev); alone[0] += h.sum(); alone[1] += d.sum()
                for g in G:
                    h, d = RK.hits(RK.top20(u, i, base + g * t), gt, ev); hits[(k, g)] = (int(h.sum()), int(d.sum()))
            r = dict(alone_in_candidates=float(alone[0] / alone[1]))
            for a, o in (("AB", "BA"), ("BA", "AB")):
                g = max(G, key=lambda g: hits[(o, g)][0])
                r[a] = dict(g=g, delta=(hits[(a, g)][0] - hits[(a, 0.0)][0]) / hits[(a, 0.0)][1])
            r["cross_fit_delta"] = sum(r[a]["delta"] for a in ("AB", "BA")) / 2
            r["curve_both"] = {g: round((hits[("AB", g)][0] + hits[("BA", g)][0] - hits[("AB", 0.0)][0] - hits[("BA", 0.0)][0]) / (hits[("AB", 0.0)][1] + hits[("BA", 0.0)][1]), 5) for g in G}
            res[s][name] = r; print(s, name, json.dumps(r), flush=True); del f; torch.cuda.empty_cache()
            json.dump(res, open(ROOT / "experiments" / "e097" / "screen.json", "w"), indent=1)


main()
