"""E127: DIN2-nb3 (E110 columns) training schedule, final-regime evaluator (E125): train on half the users x 8 final stores, score the other
 half on r101..r104.  Variants: current (6-epoch OneCycle, inner-val best epoch) vs last / EMA weights of fully annealed schedules.
 Screening only (other stores' histories contain the eval users' hold-out items as item statistics).   args: AB|BA  schedules(e.g. 6,4,3)  n_nets [lr]"""
import sys, time, gc, importlib.util; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import e064_din as D
from e124_lib import *
from src.data import N_USERS, N_ITEMS, load_train
from src.split import random_split, to_gt
STORES = "r101,r102,r103,r104,s42,s7,n101,n102".split(",")

def setup(fo):
    global EV_T
    tr, ev = E.fold_users()["A->B" if fo == "AB" else "B->A"]; D.ARCH = "din2"; D.LCAP = 32
    E.SIM = E.CE2 = E.CF2 = E.UR = E.C3F = E.E108F = True; FE = E.FEATS + SIM_FEATS + CE_FEATS + FEATS_CF + UR_FEATS + C3_FEATS + E108_FEATS
    spec = importlib.util.spec_from_file_location("e037", "experiments/e037_final.py"); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
    F.SIM = F.CE2 = F.CF2 = F.UR = F.C3F = F.E108F = True
    trn = load_train(); tabs, H, tgs = [], [], []
    for k, n in enumerate(STORES):
        if n[0] == "r": h, tg = random_split(trn, .1, seed=int(n[1:]))[0], f"r10seed{n[1:]}"
        elif n[0] == "s": h, tg = random_split(trn, .2, seed=int(n[1:]))[0], f"seed{n[1:]}"
        else: h, tg = E.nest_split(int(n[1:4]), n[4:])[1], f"e030{n}"
        tabs.append(D.item_table(tg)); H.append(D.hist_matrix(h, k * N_ITEMS)); tgs.append(tg)
    T = torch.tensor(np.concatenate(tabs), device=DEV, dtype=torch.bfloat16); del tabs; nbs = [D.nb_all(h, 3, t) for h, t in zip(H, tgs)]
    NB = tuple(torch.tensor(np.concatenate([x[j] for x in nbs]), device=DEV) for j in (0, 1)); Hall = torch.tensor(np.concatenate(H), device=DEV)
    rng = np.random.default_rng(900); iv = np.sort(rng.choice(tr, int(len(tr) * .1), replace=False)); tt = np.setdiff1d(tr, iv); parts = []
    for k, n in enumerate(STORES):
        ms, mk = F.open_any(n); u, i, y, x = NN.load_rows(ms, mk, FE, tt, neg=200, seed=k); parts.append([u + k * N_USERS, i + k * N_ITEMS, y, x.astype(np.float16)]); del ms, x; gc.collect()
    U, I, Y = (np.concatenate([p[j] for p in parts]) for j in range(3)); X = np.empty((len(Y), parts[0][3].shape[1]), np.float16); q = 0
    for p in parts: X[q:q + len(p[3])] = p[3]; q += len(p[3]); p[3] = None
    del parts; prep = NN.Prep(X[np.random.default_rng(0).choice(len(X), 2_000_000, replace=False)].astype(np.float32)); Xg = torch.empty((len(X), X.shape[1] + len(prep.nan_cols)), dtype=torch.float16, device=DEV)
    for s in range(0, len(X), 1_000_000): Xg[s:s + 1_000_000] = torch.from_numpy(prep(X[s:s + 1_000_000].astype(np.float32), np.float16)).to(DEV)
    del X; gc.collect(); EV, gts = [], {}
    for k, s in enumerate((101, 102, 103, 104)):
        ms, mk = E.store(s, False); gts[s] = to_gt(random_split(trn, .1, seed=s)[1]); L = []
        for a in range(0, len(ev), 2000): u, i, _, x = NN.load_rows(ms, mk, FE, ev[a:a + 2000]); L.append((u, i, prep(x, np.float16))); del x
        EV.append((k, s, L))
        if s == 101: Uiv, Iiv, _, Xiv = NN.load_rows(ms, mk, FE, iv); Xiv = prep(Xiv, np.float16)
        del ms; gc.collect()
    log(f"rows {len(Y):,} feats {Xg.shape[1]} eval {sum(len(p[0]) for _, _, L in EV for p in L):,}")
    return dict(T=T, NB=NB, Hall=Hall, U=U, I=I, Y=Y, Xg=Xg, EV=EV, gts=gts, iv=iv, Uiv=Uiv, Iiv=Iiv, Xiv=Xiv, ev=ev)

def train_din(S, seed, epochs, lr=1e-3, upb=128, decay=.998, wd=1e-5, best_iv=False, hook=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = D.DIN2(S["Xg"].shape[1], D.BLOCKS, nb=3).to(DEV); U = S["U"]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd); st, en = NN._groups(U); nb = int(np.ceil(len(st) / upb))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * nb, pct_start=.1); ema = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
    Ig, Yg, Ug = (torch.from_numpy(S[k]).to(DEV) for k in ("I", "Y", "U")); out, best, be = {}, -1, 0
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(st))
        for b in range(nb):
            gi = perm[b * upb:(b + 1) * upb]; idx = torch.from_numpy(np.concatenate([np.arange(st[g], en[g]) for g in gi])).to(DEV); seg = torch.from_numpy(np.repeat(np.arange(len(gi)), en[gi] - st[gi])).to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16): s = net(S["Xg"][idx].float(), D.project(net, S["T"]), Ig[idx], S["Hall"], Ug[idx], S["NB"]).float()
            loss = NN.listwise_loss(s, Yg[idx], seg, len(gi)); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            with torch.no_grad():
                sd = net.state_dict(); torch._foreach_lerp_([ema[k] for k in sd], [sd[k].float() for k in sd], 1 - decay)
        if best_iv:
            r = NN.r20(S["Uiv"], S["Iiv"], D.score(net, S["T"], S["Xiv"], S["Iiv"], S["Uiv"], S["Hall"], NB=S["NB"]), S["gts"][101], S["iv"])
            if r > best: best, be, out["best"] = r, ep + 1, {k: v.detach().clone() for k, v in net.state_dict().items()}
    out["last"] = {k: v.detach().clone() for k, v in net.state_dict().items()}; out["ema"] = {k: v.to(out["last"][k].dtype) for k, v in ema.items()}; del Ig, Yg, Ug; torch.cuda.empty_cache()
    return net, out, be

def main():
    fo, sc, nn_ = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3]); lr = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3; S = setup(fo); base = None; ev = S["ev"]
    if lr != 1e-3: z = np.load(f"experiments/e127_base_{fo}.npz"); base = (float(z["tot"]), {s: (z[f"h{s}"], z[f"d{s}"]) for s in S["gts"]}, {s: z[f"h{s}"].sum() / z[f"d{s}"].sum() for s in S["gts"]})
    for ep in sc:
        t = time.time(); R = {}; bes = []
        for k in range(nn_):
            net, st, be = train_din(S, k, ep, lr=lr, best_iv=ep == 6); bes.append(be)
            for v, sd in st.items():
                net.load_state_dict(sd); R.setdefault(v, []).append({s: np.concatenate([D.score(net, S["T"], x, i + kk * N_ITEMS, u + kk * N_USERS, S["Hall"], NB=S["NB"]) for u, i, x in L]) for kk, s, L in S["EV"]})
            log(f"  S{ep} net {k} best ep {be} {time.time() - t:.0f}s")
        for v in [x for x in ("best", "last", "ema") if x in R]:
            res, one = {}, 0
            for kk, s, L in S["EV"]:
                uu = np.concatenate([p[0] for p in L]); ii = np.concatenate([p[1] for p in L]); mm = np.mean([r[s] for r in R[v]], 0); res[s] = RK.hits(RK.top20(uu, ii, mm), S["gts"][s], ev); one += np.mean([RK.hits(RK.top20(uu, ii, r[s]), S["gts"][s], ev)[0].sum() for r in R[v]])
            for kk, s, L in S['EV']:
                if s in (101, 102): pd.DataFrame({'user_id': np.concatenate([p[0] for p in L]).astype(np.int32), 'item_id': np.concatenate([p[1] for p in L]).astype(np.int32), 'score': np.mean([r[s] for r in R[v]], 0)}).to_parquet(E.SC / f'e127S{ep}{v}_s{s}_r1_{fo}.parquet', index=False)
            den = sum(d.sum() for _, d in res.values()); tot = sum(h.sum() for h, _ in res.values()) / den; rr = {s: h.sum() / d.sum() for s, (h, d) in res.items()}
            if base is None: base = (tot, res, rr); np.savez(f"experiments/e127_base_{fo}.npz", tot=tot, **{f"h{s}": res[s][0] for s in res}, **{f"d{s}": res[s][1] for s in res})
            dd = np.concatenate([res[s][0] - base[1][s][0] for s in res]).astype(float); log(f"RESULT {fo} lr{lr} S{ep} {v:5s} ens {tot:.5f} d {tot - base[0]:+.5f} se {dd.std() * len(dd) ** .5 / den:.5f} single {one / den:.5f} splits {[round(float(rr[s] - base[2][s]), 5) for s in rr]}")
if __name__ == "__main__": main()
