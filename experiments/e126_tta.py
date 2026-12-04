"""E126: test-time augmentation over histories.  MLP (E110 columns) trained on half x (r10s + n10s rows); the eval half is scored on the
 r10s store (90% history, serving analogue) and on the nested n10s / n10sb stores (80% history, subset of the r10s fit: contains no r10s hold-out).
 blend z(full view) + g * mean z(nested views).  args: split rep"""
import sys, time, gc; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
from e124_lib import *
from src.data import N_USERS
def zs(u, s): d = pd.DataFrame({"u": u, "s": s}); g = d.groupby("u").s; return ((d.s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()
def main():
    SP, rep = int(sys.argv[1]), int(sys.argv[2]); vers = [""]
    E.SIM = E.CE2 = E.CF2 = E.UR = E.C3F = E.E108F = True; FE = E.FEATS + SIM_FEATS + CE_FEATS + FEATS_CF + UR_FEATS + C3_FEATS + E108_FEATS
    _, gt = E.gt_of(SP); R = {}
    for fold, (tr, ev) in E.fold_users().items():
        f = fold.replace("->", ""); rng = np.random.default_rng(500 + rep); iv = np.sort(rng.choice(tr, int(len(tr) * .1), replace=False)); tt = np.setdiff1d(tr, iv); ms, mk = E.store(SP, False)
        ns = [E.nest_store(SP, ver=v) for v in vers]
        U, I, Y, X = NN.load_rows(ms, mk, FE, tt, neg=300, seed=rep + 6); P = [(U, Y, X)]
        for k, (m, q) in enumerate(ns): u, _, y, x = NN.load_rows(m, q, FE, tt, neg=300, seed=rep + 7 + k); P.append((u + (k + 1) * N_USERS, y, x))
        U, Y, X = (np.concatenate([p[j] for p in P]) for j in range(3)); del P; prep = NN.Prep(X, seed=rep); X = prep(X, np.float16); gc.collect()
        Uiv, Iiv, _, Xiv = NN.load_rows(ms, mk, FE, iv); Xiv = prep(Xiv, np.float16); Xg, Yg = torch.from_numpy(X).to(DEV), torch.from_numpy(Y).to(DEV); del X; gc.collect()
        nets = [train("base", Xg, Yg, U, Xiv, Iiv, Uiv, gt, iv, rep * 100 + k, epochs=8)[0] for k in range(5)]; del Xg; torch.cuda.empty_cache()
        def sc(m, q):
            L = []
            for a in range(0, len(ev), 3000): u, i, _, x = NN.load_rows(m, q, FE, ev[a:a + 3000]); x = prep(x, np.float16); L.append(pd.DataFrame({"user_id": u, "item_id": i, "s": np.mean([score(n, x) for n in nets], 0)}))
            return pd.concat(L, ignore_index=True)
        B = sc(ms, mk); u, i = B.user_id.to_numpy(), B.item_id.to_numpy(); zb = zs(u, B.s)
        zv = []; cov = 0
        for m, q in ns: V = B[["user_id", "item_id"]].merge(sc(m, q), on=["user_id", "item_id"], how="left"); cov = V.s.notna().mean(); V["s"] = V.s.fillna(V.groupby("user_id").s.transform("min")); zv.append(zs(u, V.s))
        zv = np.mean(zv, 0); pd.DataFrame({"user_id": u, "item_id": i, "full": zb, "view": zv}).to_parquet(E.SC / f"e126_s{SP}_r{rep}_{f}.parquet", index=False)
        for g in (0, .2, .4, .7, 1., 99.): h, d = RK.hits(RK.top20(u, i, zb + g * zv), gt, ev); R.setdefault(g, []).append((h.sum(), d.sum()))
        log(f"s{SP} r{rep} {f} cov {cov:.3f} " + " ".join(f"g{g}: {v[-1][0] / v[-1][1]:.5f}" for g, v in R.items()))
main()
