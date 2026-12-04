"""E125: final-regime evaluator for NN rankers: train on half A (or B) users x 8 final stores, score the other half on r101..r104
 (serving form); ~4x more positives and ~6x more training rows than V2.  Screening only: r102's history holds eval users' r101 hold-out
 items as item statistics (feature-only MLP, no ids), as in the final inner-val.   args: fold(AB|BA) variants n_nets"""
import sys, time, gc, importlib.util; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import numpy as np, torch, pandas as pd
sys.argv_bak = sys.argv[:]
import e124_lib as M
from e124_lib import *
from src.data import PROC, N_USERS, load_train
def main():
    fo, vs, nn_ = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]); tr, ev = E.fold_users()["A->B" if fo == "AB" else "B->A"]
    E.SIM = E.CE2 = E.CF2 = E.UR = E.C3F = E.E108F = True; FE = E.FEATS + SIM_FEATS + CE_FEATS + FEATS_CF + UR_FEATS + C3_FEATS + E108_FEATS
    from src.split import random_split, to_gt
    spec = importlib.util.spec_from_file_location("e037", "experiments/e037_final.py"); F37 = importlib.util.module_from_spec(spec); spec.loader.exec_module(F37)
    F37.SIM = F37.CE2 = F37.CF2 = F37.UR = F37.C3F = F37.E108F = True
    rng = np.random.default_rng(900); iv = np.sort(rng.choice(tr, int(len(tr) * .1), replace=False)); tt = np.setdiff1d(tr, iv); parts = []
    for k, n in enumerate("r101,r102,r103,r104,s42,s7,n101,n102".split(",")):
        ms, mk = F37.open_any(n); U, I, Y, X = NN.load_rows(ms, mk, FE, tt, neg=200, seed=k); parts.append([U + k * N_USERS, Y, X.astype(np.float16)]); log(f"{n} {len(Y):,}"); del ms, X, I; gc.collect()
    U = np.concatenate([p[0] for p in parts]); Y = np.concatenate([p[1] for p in parts]); nF = parts[0][2].shape[1]; X = np.empty((len(Y), nF), np.float16); q = 0
    for p in parts: X[q:q + len(p[2])] = p[2]; q += len(p[2]); p[2] = None
    prep = NN.Prep(X[np.random.default_rng(0).choice(len(X), 2_000_000, replace=False)].astype(np.float32)); nc = nF + len(prep.nan_cols)
    Xg = torch.empty((len(X), nc), dtype=torch.float16, device=DEV)
    for s in range(0, len(X), 1_000_000): Xg[s:s + 1_000_000] = torch.from_numpy(prep(X[s:s + 1_000_000].astype(np.float32), np.float16)).to(DEV)
    del X, parts; gc.collect(); Yg = torch.from_numpy(Y).to(DEV); tr_ = load_train(); EV = {}; gts = {}
    for s in (101, 102, 103, 104):
        ms, mk = E.store(s, False); gts[s] = to_gt(random_split(tr_, .1, seed=s)[1]); L = []
        for a in range(0, len(ev), 2000): u, i, _, x = NN.load_rows(ms, mk, FE, ev[a:a + 2000]); L.append((u, i, prep(x, np.float16))); del x
        EV[s] = L
        if s == 101: Uiv, Iiv, _, Xiv = NN.load_rows(ms, mk, FE, iv); Xiv = prep(Xiv, np.float16)
        del ms; gc.collect()
    log(f"train rows {len(Y):,} feats {nc}, eval rows {sum(len(p[0]) for L in EV.values() for p in L):,}"); base = None; Tb = None
    for v in vs:
        t = time.time(); nets = []
        for k in range(nn_): nets.append(train(v if v != "distil" else "base", Xg, Yg, U, Xiv, Iiv, Uiv, gts[101], iv, k, epochs=6, Tg=Tb if v == "distil" else None)); log(f"  {v} net {k} ep {nets[-1][1]} {time.time() - t:.0f}s")
        if v == "base" and "distil" in vs:
            with torch.no_grad(): Tb = torch.cat([sum(n(Xg[s:s + 200000].float()) for n, _ in nets) / len(nets) for s in range(0, len(Xg), 200000)]).float()
        res, sg = {}, []
        for s, L in EV.items():
            uu = np.concatenate([p[0] for p in L]); ii = np.concatenate([p[1] for p in L]); ss = [np.concatenate([score(n, p[2]) for p in L]) for n, _ in nets]
            res[s] = RK.hits(RK.top20(uu, ii, np.mean(ss, 0)), gts[s], ev); sg.append(sum(x[0].sum() for x in [RK.hits(RK.top20(uu, ii, y), gts[s], ev) for y in ss]) / len(ss) / res[s][1].sum())
            np.save(E.SC / f"e125_{v}_{fo}_s{s}.npy", np.mean(ss, 0))
        r = {s: h.sum() / d.sum() for s, (h, d) in res.items()}; tot = sum(h.sum() for h, _ in res.values()) / sum(d.sum() for _, d in res.values())
        if base is None: base = (tot, r, res)
        dd = np.concatenate([res[s][0] - base[2][s][0] for s in res]).astype(float); se = dd.std() * np.sqrt(len(dd)) / sum(d.sum() for _, d in res.values())
        log(f"RESULT {fo} {v:7s} ens {tot:.5f} d {tot - base[0]:+.5f} se {se:.5f} single {np.mean(sg):.5f} splits {[round(float(r[s] - base[1][s]), 5) for s in r]} {time.time() - t:.0f}s"); torch.cuda.empty_cache()
main()
