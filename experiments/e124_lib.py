"""E124: input-layer architectures of the E110-column MLP, screened on r103 only (cross-fit halves, E030 nn data).
 args: rep variants   variants: base ple dcn res distil (distil = in-fold teacher of the base nets)"""
import sys, time, gc; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import numpy as np, torch, torch.nn as nn, pandas as pd, e030_eval as E
from src import nnrank as NN, ranker as RK, rerank_v8 as R8
from e063_simfeat import SIM_FEATS; from e101_feats import CE_FEATS; from e102_feats import FEATS_CF; from e104_feats import UR_FEATS; from e106_feats import C3_FEATS; from e108_feats import E108_FEATS
DEV = "cuda"; log = E.log

class PLE(nn.Module):
    """per-feature piecewise-linear embedding of the quantile (rank-gauss -> u in [0,1], K uniform bins)"""
    def __init__(s, n, K=16, d=8):
        super().__init__(); s.K = K; s.W = nn.Parameter(torch.randn(n, K, d) * (1.0 / K ** .5) * .5); s.b = nn.Parameter(torch.zeros(n, d)); s.register_buffer("e", torch.arange(K).float(), persistent=False)
    def forward(s, x):
        u = 0.5 * (1 + torch.erf(x / 1.41421356)); p = (u[..., None] * s.K - s.e).clamp(0, 1)
        return (torch.einsum("rfk,fkd->rfd", p, s.W) + s.b).flatten(1)

class Res(nn.Module):
    def __init__(s, h, drop): super().__init__(); s.n = nn.LayerNorm(h); s.a = nn.Linear(h, h); s.c = nn.Linear(h, h); s.d = nn.Dropout(drop)
    def forward(s, x): return x + s.d(s.c(s.d(nn.functional.gelu(s.a(s.n(x))))))

class Net(nn.Module):
    def __init__(s, n, v, h=512, drop=.2):
        super().__init__(); s.v = v; m = n; h = 1024 if v == "big" else h
        if v.startswith("ple"): s.p = PLE(n, d=int(v[3:] or 8)); m = n + n * s.p.W.shape[2]
        if v == "dcn": s.U = nn.ModuleList(nn.Linear(n, 64, bias=False) for _ in range(2)); s.V = nn.ModuleList(nn.Linear(64, n) for _ in range(2)); m = 2 * n
        s.f = nn.Sequential(nn.Linear(m, h), nn.GELU(), nn.Dropout(drop))
        s.r = nn.Sequential(Res(h, drop), Res(h, drop)) if v == "res" else nn.Identity()
        s.m = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, h // 2), nn.GELU(), nn.Dropout(drop), nn.Linear(h // 2, 1))
    def forward(s, x):
        if s.v.startswith("ple"): x = torch.cat([x, s.p(x)], 1)
        elif s.v == "dcn":
            c = x
            for U, V in zip(s.U, s.V): c = x * V(U(c)) + c
            x = torch.cat([x, c], 1)
        return s.m(s.r(s.f(x))).squeeze(1)

def score(net, X):
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): return torch.cat([net(torch.from_numpy(X[s:s + 200000]).to(DEV).float()).float() for s in range(0, len(X), 200000)]).cpu().numpy()

def train(v, Xg, Yg, Utr, Xiv, Iiv, Uiv, gt, iv, seed, epochs=10, upb=128, lr=1e-3, Tg=None, lam=1.0, tau=1.0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Net(Xg.shape[1], v).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5); st, en = NN._groups(Utr); nb = int(np.ceil(len(st) / upb))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * nb, pct_start=.1); best, bs, be = -1, None, 0; cur = []
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(st))
        for b in range(nb):
            gi = perm[b * upb:(b + 1) * upb]; idx = torch.from_numpy(np.concatenate([np.arange(st[g], en[g]) for g in gi])).to(DEV); seg = torch.from_numpy(np.repeat(np.arange(len(gi)), en[gi] - st[gi])).to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16): s = net(Xg[idx].float())
            s = s.float(); loss = NN.listwise_loss(s, Yg[idx], seg, len(gi))
            if Tg is not None:
                t = Tg[idx]; q = torch.exp(t - torch.full((len(gi),), -1e30, device=DEV).scatter_reduce(0, seg, t, "amax")[seg]); q = q / torch.zeros(len(gi), device=DEV).index_add_(0, seg, q)[seg]
                mx = torch.full((len(gi),), -1e30, device=DEV).scatter_reduce(0, seg, s, "amax"); lse = torch.log(torch.zeros(len(gi), device=DEV).index_add_(0, seg, torch.exp(s - mx[seg]))) + mx
                loss = loss + lam * -(q * (s - lse[seg])).sum() / len(gi)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        r = NN.r20(Uiv, Iiv, score(net, Xiv), gt, iv); cur.append(r)
        if r > best: best, be, bs = r, ep + 1, {k: x.detach().clone() for k, x in net.state_dict().items()}
    net.load_state_dict(bs); return net, be

def main():
    rep = int(sys.argv[1]); vs = sys.argv[2].split(","); n_nets = int(sys.argv[3]) if len(sys.argv) > 3 else 5; SP = 103
    E.SIM = E.CE2 = E.CF2 = E.UR = E.C3F = E.E108F = True; FE = E.FEATS + SIM_FEATS + CE_FEATS + FEATS_CF + UR_FEATS + C3_FEATS + E108_FEATS
    _, gt = E.gt_of(SP); ms, mk = E.store(SP, False); H = {v: [0, 0, []] for v in vs}
    for fold, (tr, ev) in E.fold_users().items():
        rng = np.random.default_rng(500 + rep); iv = np.sort(rng.choice(tr, int(len(tr) * .1), replace=False)); tt = np.setdiff1d(tr, iv)
        U, I, Y, X = NN.load_rows(ms, mk, FE, tt, neg=300, seed=rep + 6); prep = NN.Prep(X, seed=rep); X = prep(X, np.float16); Uiv, Iiv, _, Xiv = NN.load_rows(ms, mk, FE, iv); Xiv = prep(Xiv, np.float16)
        parts = [NN.load_rows(ms, mk, FE, ev[s:s + 3000]) for s in range(0, len(ev), 3000)]; parts = [(u, i, prep(x, np.float16)) for u, i, _, x in parts]; gc.collect()
        Xg, Yg = torch.from_numpy(X).to(DEV), torch.from_numpy(Y).to(DEV); del X; gc.collect(); log(f"rep {rep} {fold} rows {len(Y):,} feats {Xg.shape[1]}")
        uu = np.concatenate([p[0] for p in parts]); ii = np.concatenate([p[1] for p in parts]); Tb = None
        for v in vs:
            t = time.time(); nets = [train(v if v != "distil" else "base", Xg, Yg, U, Xiv, Iiv, Uiv, gt, iv, rep * 100 + k, Tg=Tb if v == "distil" else None) for k in range(n_nets)]
            if v == "base" and "distil" in vs:
                with torch.no_grad(): Tb = torch.cat([sum(n(Xg[s:s + 200000].float()) for n, _ in nets) / len(nets) for s in range(0, len(Xg), 200000)]).float()
            ss = [np.concatenate([score(n, p[2]) for p in parts]) for n, _ in nets]; h, d = RK.hits(RK.top20(uu, ii, np.mean(ss, 0)), gt, ev)
            sg = []
            for x in ss[:2]: hh, dd = RK.hits(RK.top20(uu, ii, x), gt, ev); sg.append(hh.sum() / dd.sum())
            H[v][0] += h.sum(); H[v][1] += d.sum(); H[v][2].append(h.sum() / d.sum())
            pd.DataFrame({"user_id": uu.astype(np.int32), "item_id": ii.astype(np.int32), "score": np.mean(ss, 0)}).to_parquet(E.SC / f"e124_{v}_s{SP}_r{rep}_{fold.replace('->', '')}.parquet", index=False)
            log(f"rep {rep} {fold} {v:7s} ens {h.sum() / d.sum():.5f} single {np.mean(sg):.5f} ep {[e for _, e in nets]} {time.time() - t:.0f}s"); del nets; torch.cuda.empty_cache()
        del Xg, Yg, parts, Tb; gc.collect(); torch.cuda.empty_cache()
    for v in vs: log(f"TOTAL rep {rep} {v:7s} {H[v][0] / H[v][1]:.5f} d {H[v][0] / H[v][1] - H[vs[0]][0] / H[vs[0]][1]:+.5f} folds {[round(float(a - b), 5) for a, b in zip(H[v][2], H[vs[0]][2])]}")
