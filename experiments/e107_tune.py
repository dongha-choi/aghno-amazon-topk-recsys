"""E107 (r103 only): spectral low-pass filter on a content-augmented normalised item gram (GF-CF / Turbo-CF flavour)."""
import sys; from e102_lib import *; from e101_feats import CE
ev = Eval(103); X = ev.X; ce = CE(); C = Content(); n = torch.tensor(np.asarray(X.sum(0)).ravel(), dtype=torch.float32, device=DEV).clamp(min=1)
G0 = torch.tensor((X.T @ X).toarray().astype(np.float32), device=DEV)
def load(k): return torch.tensor(np.load(ROOT / "data/processed" / f"x.npy")) if 0 else C.gram(k)
Bc = CE().fit(ev.fit)[2].cpu(); Xs = CE().fit(ev.fit)[1]
p = json.load(open(ROOT / "experiments/e102/best_ials2.json"))["p"]; U, V = ials(X, p, C.feats(dict(bge=p["wb"], clip=p["wc"], store=p["ws"], cat=p["wk"], title=p["wt"])))
U, V = U.cpu(), V.cpu(); torch.cuda.empty_cache()
def z(t, x): m = (~x).sum(1, keepdim=True); t = t.masked_fill(x, 0); mu = t.sum(1, keepdim=True) / m; sd = ((t - mu) ** 2 * ~x).sum(1, keepdim=True).div(m).sqrt(); return (t - mu) / (sd + 1e-9)
def ev2(score, ws=(0.2, 0.5, 1.0)):
    Bg = Bc.to(DEV); Vg = V.to(DEV); h = 0; hb = np.zeros(len(ws)); h0 = 0
    for q in range(0, N_USERS, 1000):
        us = np.arange(q, min(q + 1000, N_USERS)); x = torch.tensor(X[us].toarray(), device=DEV) > 0; v = torch.tensor(ev.V[us].toarray(), device=DEV)
        b = z(torch.tensor(Xs[us].toarray(), dtype=torch.float32, device=DEV) @ Bg, x) + 0.5 * z(U[us].to(DEV) @ Vg.T, x)
        o = score(us); h += v.gather(1, o.masked_fill(x, -1e9).topk(20).indices).sum().item(); h0 += v.gather(1, b.masked_fill(x, -1e9).topk(20).indices).sum().item()
        zo = z(o, x)
        for k, w in enumerate(ws): hb[k] += v.gather(1, (b + w * zo).masked_fill(x, -1e9).topk(20).indices).sum().item()
    return h / ev.nv, h0 / ev.nv, (hb / ev.nv).round(5)
side = {k: C.gram(k).clamp(min=0).pow(2).cpu().half() for k in ("bge", "title")}
t0 = time.time(); best = {}
for wc in (0.0, 2.0, 5.0):
    S = G0.clone()
    for k in side: S += wc * side[k].to(DEV).float()
    d = S.diagonal().clone(); dd = (n + 10.0).pow(-0.5); S = S * dd[:, None] * dd[None]; S.diagonal().zero_(); S += torch.diag(dd * 0 + 0)
    ev_, Q = torch.linalg.eigh(S); ev_, Q = ev_.flip(0), Q.flip(1); Qk = Q[:, :1024]; lam_ = ev_[:1024].clamp(min=0); print("eig", wc, float(ev_[0]), float(ev_[1023]), f"{time.time() - t0:.0f}s", flush=True)
    for pw in (0.5, 1.0, 2.0):
        for mu in (0.0, 0.1, 1.0):
            h = lam_.pow(pw) + (mu if 0 else 0.0)
            # filter: Q h Q' (low pass) + mu * S (sharpened neighbour term)
            def score(us): x = torch.tensor(X[us].toarray(), device=DEV); return (x @ Qk * h) @ Qk.T + mu * (x @ S)
            r = ev2(score); print(f"wc{wc} pw{pw} mu{mu} alone {r[0]:.5f} base {r[1]:.5f} blend {r[2]}", flush=True)
            if r[0] > best.get("a", (0,))[0]: best["a"] = (r[0], (wc, pw, mu), r[1], r[2].tolist())
    del S, Q, Qk; torch.cuda.empty_cache()
print("BEST", best)
