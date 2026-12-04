"""E011: stable ranker training (no early stopping, lr 0.03, fixed rounds chosen inside the training users) and
objective comparison. Same samples as E010 (half A n_train users for training, half B n_eval users for evaluation,
sampling seeds 0 1 2; seed s also seeds LightGBM (42+s) and the negative sampling).

Configs:
  (a) E009 baseline           39 features, E009 candidates ("all")
  (b) E009 + UserKNN + time   + uknn_rank/z, t_* (4); UserKNN (k=200, E010) top-100 as extra candidates;
                              no neighbour x similarity features
Part 1: (a) vs (b), lambdarank.  Part 2: (b) with lambdarank / rank_xendcg / binary.
Rounds per config: src/ranker.py select_rounds (inner split of the training users, curves of all seeds averaged).
Delta SE: (i) mean over seeds of the user-paired SE, (ii) SD of the per-seed deltas / sqrt(#seeds).

Run: python experiments/e011_stable.py                       (MacBook sample, ~30 min)
     python experiments/e011_stable.py --n-train 0 --n-eval 0  (whole halves; desktop)
     --budget-min M : configs are run in priority order; remaining ones are skipped after M minutes
"""
import sys, json, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import importlib.util

from src.data import load_train, PROC, N_USERS
from src.split import random_split, to_gt
from src import rerank_v3 as R3, ranker as RK, artifact as A, cf

spec = importlib.util.spec_from_file_location("e10", ROOT / "experiments" / "e010_features.py")
e10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e10)
log = e10.log
OUT = ROOT / "experiments" / "e011"
OUT.mkdir(exist_ok=True)
UKNN_K = RK.UKNN_K  # 200, chosen in E010 on training users
FEATS_A = e10.BASE_FEATS
FEATS_B = FEATS_A + R3.TIME_FEATS + R3.UKNN_FEATS
CONFIGS = [  # priority order
    ("(a) E009 baseline", FEATS_A, False, "lambdarank"),
    ("(b) +UserKNN+time", FEATS_B, True, "lambdarank"),
    ("(b) rank_xendcg", FEATS_B, True, "rank_xendcg"),
    ("(b) binary", FEATS_B, True, "binary"),
]


def prepare(users, fit, val, UV, path):
    if path.exists():
        log(f"cached sample: {path.name}")
        return pd.read_parquet(path)
    D = e10.load_rows(users)
    log(f"loaded E009 rows: {len(D):,}")
    X = cf.to_csr(fit)
    order = A.file_user_order()
    top = R3.uknn_topk(X, users, UKNN_K, 100)
    D = e10.add_new_pairs(D, users, top, fit, val, UV, order)
    uu = D.user_id.to_numpy(); ii = D.item_id.to_numpy()
    for c, v in R3.time_features(uu, ii, fit).items():
        D[c] = v
    us = np.unique(uu)
    D["uknn_rank"], D["uknn_z"] = R3.score_features(R3.uknn_scores(X, us, UKNN_K), uu, ii, us)
    D["nb_pct_merged"] = R3.within_user_pct(uu, D.nb_cos.to_numpy())
    D.to_parquet(path)
    log(f"sample prepared: {len(D):,} rows -> {path.name}")
    return D


def frame(D, feats, use_new, users):
    sel = np.isin(D.user_id.to_numpy(), users)
    if not use_new:
        sel &= ~D.is_new.to_numpy()
    cols = [("nb_pct_merged" if (use_new and f == "nb_pct") else f) for f in feats]
    F = D.loc[sel, cols].reset_index(drop=True); F.columns = feats
    return F, D.user_id.to_numpy()[sel], D.label.to_numpy()[sel], D.item_id.to_numpy()[sel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-eval", type=int, default=6000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--budget-min", type=float, default=30)
    a = ap.parse_args()
    tag = f"tr{a.n_train or 'all'}_ev{a.n_eval or 'all'}"
    t_all = time.time()
    train = load_train()
    fit, val = random_split(train, 0.2, seed=42)
    gt = to_gt(val)
    UV = e10.e5.ials_factors("seed42", fit)
    samples = {s: e10.sample_users(a.n_train, a.n_eval, s) for s in a.seeds}
    users = np.unique(np.concatenate([np.concatenate(v) for v in samples.values()]))
    log(f"E011 [{tag}] seeds {a.seeds}: {len(users)} distinct users")
    D = prepare(users, fit, val, UV, PROC / "cache" / f"e011_sample_{tag}_s{''.join(map(str, a.seeds))}.parquet")

    rows, curves_out, sel_rounds, hits_by = [], {}, {}, {}
    for name, feats, use_new, obj in CONFIGS:
        el = (time.time() - t_all) / 60
        if el > a.budget_min:
            log(f"budget {a.budget_min} min reached ({el:.1f}) -> skip {name}")
            continue
        t0 = time.time()
        cs = []
        for s, (tr, ev) in samples.items():
            F, u, y, it = frame(D, feats, use_new, tr)
            cs.append(RK.curve(F, y, u, it, tr, gt, np.random.default_rng(1000 + s), obj, 42 + s))
            del F; gc.collect()
        R, m, sm = RK.select_rounds(cs)
        sel_rounds[name] = R
        curves_out[name] = dict(rounds=list(range(RK.STEP, RK.MAX_ROUNDS + 1, RK.STEP)),
                                per_seed=[c.tolist() for c in cs], mean=m.tolist(), smooth=sm.tolist(), chosen=R)
        log(f"{name}: inner-val R@20 curve -> rounds {R} (smoothed max {sm.max():.5f}; "
            f"at 100/200/400/800: {m[3]:.5f}/{m[7]:.5f}/{m[15]:.5f}/{m[-1]:.5f})")
        for s, (tr, ev) in samples.items():
            F, u, y, it = frame(D, feats, use_new, np.concatenate([tr, ev]))
            bst = RK.fit(F, y, u, RK.train_rows(u, y, tr, np.random.default_rng(42 + s)), R, obj, 42 + s)
            m_ev = np.isin(u, ev)
            h, d = RK.hits(RK.top20(u[m_ev], it[m_ev], bst.predict(F[m_ev])), gt, ev)
            hits_by[(name, s)] = (h, d)
            rows.append(dict(tag=tag, config=name, objective=obj, seed=s, n_feats=len(feats), rounds=R,
                             r20=h.sum() / d.sum()))
            log(json.dumps(rows[-1], ensure_ascii=False))
            del F, bst; gc.collect()
        log(f"{name}: {(time.time() - t0) / 60:.1f} min")
    json.dump(curves_out, open(OUT / f"e011_curves_{tag}.json", "w"), indent=1)

    Rdf = pd.DataFrame(rows)
    base = "(a) E009 baseline"
    out = []
    for name in Rdf.config.unique():
        ds, ses = [], []
        for s in a.seeds:
            if (name, s) not in hits_by or (base, s) not in hits_by:
                continue
            h, d = hits_by[(name, s)]; hb, _ = hits_by[(base, s)]
            dh = h - hb
            ds.append(dh.sum() / d.sum()); ses.append(np.sqrt(len(dh)) * dh.std() / d.sum())
        r = Rdf[Rdf.config == name]
        out.append(dict(config=name, rounds=sel_rounds[name], r20_mean=r.r20.mean(), r20_sd_seeds=r.r20.std(ddof=1),
                        delta_vs_a=np.mean(ds), se_paired=np.mean(ses),
                        se_seeds=np.std(ds, ddof=1) / np.sqrt(len(ds)) if len(ds) > 1 else np.nan,
                        deltas_per_seed=" / ".join(f"{x:+.5f}" for x in ds)))
    S = pd.DataFrame(out)
    # objectives vs (b) lambdarank (paired)
    bl = "(b) +UserKNN+time"
    for i, name in enumerate(S.config):
        if name.startswith("(b)") and name != bl and all((bl, s) in hits_by and (name, s) in hits_by for s in a.seeds):
            ds = [(hits_by[(name, s)][0] - hits_by[(bl, s)][0]).sum() / hits_by[(bl, s)][1].sum() for s in a.seeds]
            S.loc[i, "delta_vs_b_lambdarank"] = np.mean(ds)
            S.loc[i, "b_deltas_per_seed"] = " / ".join(f"{x:+.5f}" for x in ds)
    Rdf.to_csv(OUT / f"e011_results_{tag}.csv", index=False)
    S.to_csv(OUT / f"e011_summary_{tag}.csv", index=False)
    print(S.round(5).to_string(index=False))
    log(f"total {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
