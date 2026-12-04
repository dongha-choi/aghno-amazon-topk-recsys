"""E128: final DIN2-nb3 (E110 columns) with the E127 schedule: fully annealed OneCycle, EMA weights of the last step, no epoch selection,
 ALL users (no inner-val hold-out), 8 stores.  Serving on the full store.   args: out_tag epochs n_models seed0 [decay]"""
import sys, gc, time, json, importlib.util; sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import e127_sched as Q
from e127_sched import *
from src.data import PROC
def main():
    tag, ep, nm, s0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); t0 = time.time(); D.ARCH = "din2"; D.LCAP = 32
    E.SIM = E.CE2 = E.CF2 = E.UR = E.C3F = E.E108F = True; FE = E.FEATS + SIM_FEATS + CE_FEATS + FEATS_CF + UR_FEATS + C3_FEATS + E108_FEATS
    spec = importlib.util.spec_from_file_location("e037", "experiments/e037_final.py"); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F); F.SIM = F.CE2 = F.CF2 = F.UR = F.C3F = F.E108F = True
    trn = load_train(); tabs, H, tgs = [], [], []
    for k, n in enumerate(STORES + ["full"]):
        if n == "full": h, tg = trn, "full"
        elif n[0] == "r": h, tg = random_split(trn, .1, seed=int(n[1:]))[0], f"r10seed{n[1:]}"
        elif n[0] == "s": h, tg = random_split(trn, .2, seed=int(n[1:]))[0], f"seed{n[1:]}"
        else: h, tg = E.nest_split(int(n[1:4]), n[4:])[1], f"e030{n}"
        tabs.append(D.item_table(tg)); H.append(D.hist_matrix(h, k * N_ITEMS)); tgs.append(tg)
    T = torch.tensor(np.concatenate(tabs), device=DEV, dtype=torch.bfloat16); del tabs; nbs = [D.nb_all(h, 3, t) for h, t in zip(H, tgs)]
    NB = tuple(torch.tensor(np.concatenate([x[j] for x in nbs]), device=DEV) for j in (0, 1)); Hall = torch.tensor(np.concatenate(H), device=DEV); allu = np.arange(N_USERS); parts = []
    for k, n in enumerate(STORES):
        ms, mk = F.open_any(n); u, i, y, x = NN.load_rows(ms, mk, FE, allu, neg=200, seed=k + 50); parts.append([u + k * N_USERS, i + k * N_ITEMS, y, x.astype(np.float16)]); log(f"{n} {len(y):,}"); del ms, x, u, i, y; gc.collect()
    U, I, Y = (np.concatenate([p[j] for p in parts]) for j in range(3)); Xc = parts[0][3].shape[1]
    smp = np.random.default_rng(0); prep = NN.Prep(np.concatenate([p[3][smp.choice(len(p[3]), 350_000, replace=False)] for p in parts]).astype(np.float32)); Xg = torch.empty((len(Y), Xc + len(prep.nan_cols)), dtype=torch.float16, device=DEV); q = 0
    for p in parts:
        x = p[3]; p[3] = None
        for s in range(0, len(x), 1_000_000): y = prep(x[s:s + 1_000_000].astype(np.float32), np.float16); Xg[q:q + len(y)] = torch.from_numpy(y).to(DEV); q += len(y)
        del x; gc.collect()
    del parts; assert q == len(Y); S = dict(T=T, NB=NB, Hall=Hall, U=U, I=I, Y=Y, Xg=Xg); log(f"rows {q:,} feats {Xg.shape[1]} gpu {torch.cuda.memory_allocated() / 1e9:.1f}G"); sds = []
    for k in range(nm):
        t = time.time(); net, st, _ = train_din(S, 1000 + s0 + k, ep); sds.append({a: b.cpu() for a, b in st["ema"].items()}); torch.save(sds[-1], PROC / "models" / f"{tag}_m{k}.pt"); log(f"  net {k} {time.time() - t:.0f}s")
    del S["Xg"], Xg; gc.collect(); torch.cuda.empty_cache(); full, mk = F.open_full(); out = []; kf = len(STORES)
    for a in range(0, N_USERS, 3000):
        u, i, _, x = NN.load_rows(full, mk, FE, allu[a:a + 3000]); xp = prep(x); ss = 0
        for sd in sds: net.load_state_dict(sd); ss = ss + D.score(net, T, xp, i + kf * N_ITEMS, u + kf * N_USERS, Hall, NB=NB)
        out.append(pd.DataFrame({"user_id": u.astype(np.int32), "item_id": i.astype(np.int32), "score": ss / len(sds)}))
    pd.concat(out, ignore_index=True).to_parquet(PROC / "scores" / f"{tag}.parquet", index=False); log(f"DONE {tag} {(time.time() - t0) / 60:.1f} min")
main()
