"""E105 (r103 only): tuned cEASE whose co-occurrence gram is weighted by event proximity (time) and rating agreement."""
import sys; from e102_lib import *; from e101_feats import CE
ev = Eval(103); X = ev.X; ce = CE(); p = dict(ce.p); f = ev.fit.copy(); t = (f.timestamp.to_numpy() / 8.64e7)           # days
o = np.lexsort((f.item_id.to_numpy(), f.user_id.to_numpy())); uu = f.user_id.to_numpy()[o]; ii = torch.tensor(f.item_id.to_numpy()[o].astype(np.int64)); tt = torch.tensor(t[o], dtype=torch.float32); rr = torch.tensor(f.rating.to_numpy()[o].astype(np.float32))
st = np.flatnonzero(np.r_[True, uu[1:] != uu[:-1]]); ln = np.diff(np.r_[st, len(uu)])
a, b = [], []                                                # ordered pairs (a<b positions) inside a user
rows = []
for s, n in zip(st, ln): rows.append((s, n))
# all within-user pairs, chunked into one sparse accumulation per config
def gram(w_fn):
    G = torch.zeros(N_ITEMS * N_ITEMS, device="cpu") if 0 else torch.zeros(N_ITEMS, N_ITEMS, device=DEV)
    for s0 in range(0, len(rows), 400):
        ss = rows[s0:s0 + 400]; pa, pb = [], []
        for s, n in ss: r = np.arange(s, s + n); pa.append(np.repeat(r, n)); pb.append(np.tile(r, n))
        pa, pb = np.concatenate(pa), np.concatenate(pb); pa, pb = torch.as_tensor(pa, device=DEV), torch.as_tensor(pb, device=DEV)
        w = w_fn((tt.to(DEV)[pa] - tt.to(DEV)[pb]).abs(), rr.to(DEV)[pa], rr.to(DEV)[pb])
        G.index_put_((ii.to(DEV)[pa], ii.to(DEV)[pb]), w, accumulate=True)
    return G.cpu()
ni = torch.tensor(np.asarray(X.sum(0)).ravel(), dtype=torch.float32, device=DEV).clamp(min=1); di = (ni / ni.mean()).pow(-p["b"])
side = ce.side
def score(Gc, lam=None):
    lam = lam or p["lam"]; G = Gc.to(DEV); G = G * di[:, None] * di[None]; dg = G.diagonal().clone(); G += side.to(DEV)
    G.diagonal().add_(lam + p["drop"] / (1 - p["drop"]) * dg); P = torch.cholesky_inverse(torch.linalg.cholesky(G)); del G
    B = -P / P.diagonal()[None]; B.diagonal().zero_(); del P; B *= di[:, None]; B /= di[None]; r = 0
    for us, q in ev.gen_B(B):
        x = torch.tensor(X[us].toarray(), device=DEV) > 0; r += torch.tensor(ev.V[us].toarray(), device=DEV).gather(1, q.masked_fill(x, -1e9).topk(20).indices).sum().item()
    del B; torch.cuda.empty_cache(); return r / ev.nv
one = gram(lambda d, r1, r2: torch.ones_like(d)); tm = gram(lambda d, r1, r2: torch.exp(-d / 30)); base = score(one); print("base", round(base, 5), "check", float(one.diagonal().sum()), flush=True); t0 = time.time(); best = base; cfg = None
for tau in (1.0, 7.0, 30.0, 120.0, 365.0):
    g = gram(lambda d, r1, r2: torch.exp(-d / tau))
    for gam in (1.0, 3.0):
        r = score(one + gam * g); print(f"tau{tau:.0f} gam{gam} {r:.5f} {'*' if r > best else ''} {time.time() - t0:.0f}s", flush=True)
        if r > best: best, cfg = r, ("time", tau, gam)
    # scaled version: keep total mass
    k = 1.0 / (1 + 1.0 * float((g.diagonal().sum() / one.diagonal().sum()))); r = score(one * 0.5 + g * 0.5 if tau >= 30 else one + 0.5 * g); print(f"tau{tau:.0f} mix {r:.5f}", flush=True)
    if r > best: best, cfg = r, ("mix", tau)
for nm, fn in (("rating_same", lambda d, a_, b_: 1 + 1.0 * (a_ == b_).float()), ("rating_pos", lambda d, a_, b_: ((a_ - 3) * (b_ - 3) / 4).clamp(min=-1) + 1.5), ("rating_prod", lambda d, a_, b_: (a_ * b_ / 20)), ("rating_4plus", lambda d, a_, b_: ((a_ >= 4) & (b_ >= 4)).float() * 1.0 + 0.3)):
    r = score(gram(fn)); print(nm, f"{r:.5f} {'*' if r > best else ''} {time.time() - t0:.0f}s", flush=True)
    if r > best: best, cfg = r, (nm,)
print("BEST", best, cfg, "base", base, "gain", best / base - 1)
