"""E112 (r103 only): discriminative residual on top of tuned cEASE ce3. score = s * x B0 + (x P) Q' + b.
Denoising: 20% of each history is hidden and predicted with a full softmax. B0 is cross-fitted over two user halves so that a
training user's own row never shaped the B0 used for it; evaluation uses the full-history B0.  CF + Content, no artifact."""
import sys; from e102_lib import *; from e106_feats import C3, W, LAM, GAM; from src.rerank_v4 import review_sim
from e108_feats import make_B
ev = Eval(103); X = ev.X; ce = C3(); rev = review_sim(ev.fit)
def B_of(users): h = ev.fit[np.isin(ev.fit.user_id.to_numpy(), users)]; M = cf.to_csr(h).astype(np.float32); M.data[:] = 1; return make_B(ce, M, ce.time_gram(h).cpu(), rev).half()
rng = np.random.default_rng(0); pu = rng.permutation(N_USERS); HA = np.zeros(N_USERS, bool); HA[pu[:N_USERS // 2]] = True
BB = {True: B_of(np.flatnonzero(~HA)), False: B_of(np.flatnonzero(HA))}; torch.cuda.empty_cache()   # key = half of the TRAIN user
Bf = B_of(np.arange(N_USERS)); ce.side = None; torch.cuda.empty_cache(); V = ev.V
def evalr(net, alpha=1.0):
    r = r0 = 0
    with torch.no_grad():
        for s0 in range(0, N_USERS, 1000):
            us = np.arange(s0, min(s0 + 1000, N_USERS)); x = torch.tensor(X[us].toarray(), dtype=torch.float32, device=DEV); v = torch.tensor(V[us].toarray(), device=DEV)
            b = (x @ Bf.float()); q = net(x, b) if net else b
            r += v.gather(1, q.masked_fill(x > 0, -1e9).topk(20).indices).sum().item()
    return r / ev.nv
class Net(torch.nn.Module):
    def __init__(s, d, hid):
        super().__init__(); s.P = torch.nn.Parameter(torch.randn(N_ITEMS, d, device=DEV) * 0.02); s.Q = torch.nn.Parameter(torch.zeros(N_ITEMS, d, device=DEV)); s.b = torch.nn.Parameter(torch.zeros(N_ITEMS, device=DEV)); s.s = torch.nn.Parameter(torch.tensor(S0, device=DEV)); s.hid = hid; s.dr = torch.nn.Dropout(0.3)
    def forward(s, x, b):
        h = (x / x.norm(dim=1, keepdim=True).clamp(min=1)) @ s.P; h = torch.tanh(h * 5) if s.hid else h; return s.s * b + s.dr(h) @ s.Q.T
def s_loss(v):
    r = np.random.default_rng(1); tot = n = 0
    with torch.no_grad():
        for hf in (True, False):
            us = np.flatnonzero(HA == hf)[:4096]; B0 = BB[hf].float()
            for s0 in range(0, len(us), 512):
                x = torch.tensor(X[us[s0:s0 + 512]].toarray(), dtype=torch.float32, device=DEV); torch.manual_seed(s0); m = (torch.rand_like(x) < 0.2) & (x > 0); xi = x.masked_fill(m, 0.0)
                tot += (-(torch.log_softmax((v * (xi @ B0)).masked_fill(xi > 0, -1e4), 1) * m).sum() / m.sum()).item(); n += 1
            del B0
    return tot / n
SL = {v: s_loss(v) for v in (8., 15., 30., 60., 100., 160., 250., 400.)}; S0 = min(SL, key=SL.get); print({k: round(x, 4) for k, x in SL.items()}, "S0", S0, flush=True)
print("B0 full", round(evalr(None), 5), flush=True)
for d, hid, lr, wd in ((256, False, 3e-4, 1e-2), (256, True, 1e-3, 1e-2), (64, True, 1e-3, 1e-1)):
    torch.manual_seed(0); net = Net(d, hid); opt = torch.optim.AdamW([{"params": [net.P, net.Q], "weight_decay": wd}, {"params": [net.s], "weight_decay": 0.0, "lr": 0.3}], lr=lr); t0 = time.time()
    for ep in range(16):
        tot = n = 0; net.train()
        for hf in (True, False):
            us_all = rng.permutation(np.flatnonzero(HA == hf)); B0 = BB[hf].float()
            for s0 in range(0, len(us_all), 512):
                x = torch.tensor(X[us_all[s0:s0 + 512]].toarray(), dtype=torch.float32, device=DEV); m = (torch.rand_like(x) < 0.2) & (x > 0); xi = x.masked_fill(m, 0.0)
                q = net(xi, xi @ B0).masked_fill(xi > 0, -1e4); loss = -(torch.log_softmax(q, 1) * m).sum() / m.sum().clamp(min=1); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); n += 1
            del B0
        if ep % 2 == 1: net.eval(); print(f"d{d} hid{int(hid)} lr{lr} wd{wd} ep{ep + 1} loss {tot / n:.4f} s {net.s.item():.2f} R@20 {evalr(net):.5f} {time.time() - t0:.0f}s", flush=True)
    del net, opt; torch.cuda.empty_cache()
