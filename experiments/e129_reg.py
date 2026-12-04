"""E129: regularisation of the E127 S4-EMA DIN (final-regime evaluator, fold AB, 4 nets).  reference S4 EMA = 0.08416 (e127_AB.txt, same seeds).
 d35 = dropout 0.35 | aug = input dropout 0.1 + history / neighbour token dropout 0.2 | wd = AdamW weight decay 0.1 | lr5 = lr 5e-4"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import e127_sched as Q; from e127_sched import *
import torch.nn as nn
OD = D.DIN2
class Aug(OD):
    def __init__(s, n, *a, **k): super().__init__(n, *a, **k); s.f = nn.Sequential(nn.Dropout(.1), *s.f)
    def forward(s, x, PT, items, Hall, uq, NB=None): return super().forward(x, PT, items, Hall, uq, NB)
    def _att(s, Hu, *a, **k):
        if s.training:   # drop 20% of the tokens (kept as pad = -1), never the first one
            m = torch.rand(Hu.shape, device=Hu.device) < .2; m[:, 0] = False; Hu = torch.where(m, torch.full_like(Hu, -1), Hu)
            o = torch.argsort((Hu < 0).to(torch.int8), dim=1, stable=True); Hu = Hu.gather(1, o)
            if a and a[0] is not None: a = (a[0].gather(1, o),) + a[1:]
        return super()._att(Hu, *a, **k)
def main():
    fo, vs, nn_ = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]); S = setup(fo); ev = S["ev"]; z = np.load(f"experiments/e127_base_{fo}.npz"); bt = float(z["tot"])
    for v in vs:
        t = time.time(); D.DIN2 = {"aug": Aug, "d35": lambda *a, **k: OD(*a, **{**k, "drop": .35})}.get(v, OD); kw = {"wd": dict(wd=.1), "lr5": dict(lr=5e-4)}.get(v, {}); R = []
        for k in range(nn_):
            net, st, _ = train_din(S, k, 4, **kw); net.load_state_dict(st["ema"]); R.append({s: np.concatenate([D.score(net, S["T"], x, i + kk * N_ITEMS, u + kk * N_USERS, S["Hall"], NB=S["NB"]) for u, i, x in L]) for kk, s, L in S["EV"]}); log(f"  {v} {k} {time.time() - t:.0f}s")
        res, one = {}, 0
        for kk, s, L in S["EV"]:
            uu = np.concatenate([p[0] for p in L]); ii = np.concatenate([p[1] for p in L]); res[s] = RK.hits(RK.top20(uu, ii, np.mean([r[s] for r in R], 0)), S["gts"][s], ev); one += np.mean([RK.hits(RK.top20(uu, ii, r[s]), S["gts"][s], ev)[0].sum() for r in R])
        den = sum(d.sum() for _, d in res.values()); tot = sum(h.sum() for h, _ in res.values()) / den; log(f"RESULT {fo} {v} ens {tot:.5f} vs S6best {tot - bt:+.5f} single {one / den:.5f} splits {[round(float(h.sum() / d.sum()), 5) for h, d in res.values()]}")
main()
