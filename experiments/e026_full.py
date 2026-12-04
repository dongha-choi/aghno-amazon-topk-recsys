"""E026: hold-out leak audit + fix (src/rerank_v13.py) -> new seed-42 OOF baseline -> E018-C-style final model.

Commands
  audit                 seed-42 store: direct checks of the suspected leaks (rating_number / average_rating / dup_partner)
                        + item-level leak scan of all 55 features (before and after the fix) -> audit_*.csv/json
  fix --stores ...      fixed columns (rerank_v13.FIX_FEATS) for stores s42 s7 r101..r104 full -> cache/e026_fix_<store>/
                        (full: also checks that the fixed values equal the stored ones)
  oof                   seed-42 cross-fit OOF with the fixed features (E018 C trainer, model seeds 0 1 2, presample
                        rng 7 = E025 rep 1; 1 run) -> new baseline; compared with E025 base_r1 (same seeds, leaky features)
  final                 E018 C training set (0.1 splits 101-104 + 0.2 splits 42, 7), 55 features with the fixed columns,
                        rounds from the inner curve on s101 labels, seeds 0 1 2 -> scores, models, submission,
                        items/user differing from E018 C, importance vs E018 C
  --n N                 smoke (N users per half; experiments/e026/smoke)
"""
import sys, json, time, argparse, gc
from datetime import date
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.data import load_train, PROC, N_USERS, N_ITEMS
from src.split import random_split, to_gt
from src import rerank_v2 as R2, rerank_v5 as R5, rerank_v6 as R6, rerank_v7 as R7, rerank_v8 as R8, \
    rerank_v12 as R12, rerank_v13 as R13, ranker as RK
from src.submission import write

CACHE, SCORES, MODELS = PROC / "cache", PROC / "scores", PROC / "models"
OUT = ROOT / "experiments" / "e026"
log = R13.log
N_SUB = 0
STORES = ["s42", "s7", "r101", "r102", "r103", "r104", "full"]


def store_spec(name):
    """(store path, base path, split seed, ratio, scale); ratio None = full train (same as E025)."""
    if name == "s42":
        return CACHE / "e015_local_trall_evall", CACHE / "e009_local", 42, 0.2, 1.25
    if name == "s7":
        return CACHE / "e016_s7", CACHE / "e009_local_s7", 7, 0.2, 1.25
    if name.startswith("r1"):
        s = int(name[1:]); p, b = R7.split_paths(s, 0.1)
        return p, b, s, 0.1, R7.scale_of(0.1)
    if name == "full":
        return CACHE / "e015_full", CACHE / "e009_full", None, None, 1.0
    raise ValueError(name)


def fix_dir(name):
    return CACHE / f"e026_fix_{name}"


def open_store(name, fixed=True):
    p, b, *_ = store_spec(name)
    if not fixed:
        return R12.ExtStore(p, b, [])
    assert (fix_dir(name) / "COMPLETE").exists(), f"fixed features of {name} missing: run `fix`"
    return R12.ExtStore(p, b, [fix_dir(name)])


def hist_of(name, train):
    _, _, seed, ratio, scale = store_spec(name)
    return (train if ratio is None else random_split(train, ratio, seed=seed)[0]), scale


def mask_of(ms):
    return R5.row_mask(ms.src, "e015", False)


FEATS = R6.feature_sets("e015", False)


def halves():
    perm = np.random.default_rng(0).permutation(N_USERS)
    hA, hB = np.sort(perm[: N_USERS // 2]), np.sort(perm[N_USERS // 2:])
    if N_SUB:
        hA, hB = hA[:N_SUB], hB[:N_SUB]
    return hA, hB


# ---------------------------------------------------------------- audit
def cmd_audit(a):
    t0 = time.time()
    train = load_train()
    fit, val = random_split(train, 0.2, seed=42)
    fc = np.bincount(fit.item_id, minlength=N_ITEMS); vc = np.bincount(val.item_id, minlength=N_ITEMS)
    tc = np.bincount(train.item_id, minlength=N_ITEMS)
    res = {}
    # item_meta vs train
    from src.data import load_item_meta
    meta = load_item_meta(columns=["item_id", "rating_number", "average_rating"]).set_index("item_id").reindex(np.arange(N_ITEMS))
    tmean = np.bincount(train.item_id, weights=train.rating, minlength=N_ITEMS) / np.maximum(tc, 1)
    res["meta_rating_number_eq_train_count"] = float((meta.rating_number.to_numpy() == tc).mean())
    res["meta_average_rating_maxabs_diff_train_mean"] = float(np.nanmax(np.abs(meta.average_rating.to_numpy() - tmean)))
    # store rows: sample of users
    ms = open_store("s42", fixed=False); mk = mask_of(ms)
    rng = np.random.default_rng(0)
    users = np.sort(rng.choice(N_USERS, a.audit_users, replace=False))
    rows = np.flatnonzero(mk & np.isin(np.asarray(ms.user_id), users))
    F = ms.frame(FEATS, rows)
    lab = np.asarray(ms.frame(["label"], rows)["label"])
    uu = np.asarray(ms.user_id)[rows]; ii = np.asarray(ms.item_id)[rows]
    res["audit_users"] = int(len(users)); res["audit_rows"] = int(len(rows)); res["audit_pos"] = int(lab.sum())
    rn = F.i_rating_number.to_numpy()
    res["store_rating_number_eq_train_count"] = float((rn == tc[ii]).mean())
    res["store_rating_number_eq_fit_count_x1.25"] = float(np.isclose(rn, fc[ii] * 1.25).mean())
    fmean = np.bincount(fit.item_id, weights=fit.rating, minlength=N_ITEMS) / np.maximum(fc, 1)
    ar = F.i_average_rating.to_numpy()
    d_ar = np.abs(ar - fmean[ii]) > 1e-4
    res["store_avg_rating_differs_from_fit_mean"] = float(d_ar.mean())
    res["rows_item_has_holdout"] = float((vc[ii] > 0).mean())
    res["avg_rating_differs_iff_holdout"] = float((d_ar == (vc[ii] > 0)).mean())
    # label rate by residual rating_number - fit count (= hold-out count)
    resid = rn - fc[ii]
    t = pd.DataFrame({"resid": np.minimum(resid, 10), "lab": lab}).groupby("resid").lab.agg(["size", "mean"])
    res["label_rate_by_rating_number_minus_fit_count"] = {int(k): [int(r["size"]), float(r["mean"])] for k, r in t.iterrows()}
    # dup_partner: all-review partners (store) vs fit-review partners
    p_all = R2.dup_text_pairs(); p_fit = R13.dup_pairs_hist(fit)
    d_store = F.dup_partner.to_numpy(); d_fix = R13.dup_flag(uu, ii, fit, p_fit)
    res["dup_pairs_all_reviews"] = int(len(p_all)); res["dup_pairs_fit_reviews"] = int(len(p_fit))
    for nm, m in (("store_flag", d_store > 0), ("fixed_flag", d_fix > 0), ("only_store_flag", (d_store > 0) & (d_fix == 0)),
                  ("no_flag", d_store == 0)):
        res[f"dup_{nm}"] = dict(rows=int(m.sum()), pos=int(lab[m].sum()), label_rate=float(lab[m].mean()) if m.any() else None)
    log(json.dumps(res, indent=1))
    # item-level scan, before / after
    Fx = F.copy()
    fx = R13.fixed_features(uu, ii, fit, 1.25, p_fit)
    for c, v in fx.items():
        Fx[c] = v
    num = [c for c in FEATS]
    scan_b = R13.item_leak_scan(F[num], ii, fc, vc)
    scan_a = R13.item_leak_scan(Fx[num], ii, fc, vc)
    # row-level: AUC of each feature for the label within rows -> compare before/after only for fixed columns
    T = pd.DataFrame({"feature": num, "item_scan_corr_before": [scan_b[c] for c in num],
                      "item_scan_corr_after": [scan_a[c] for c in num]})
    T["abs_before"] = T.item_scan_corr_before.abs()
    T = T.sort_values("abs_before", ascending=False).drop(columns="abs_before")
    T.to_csv(OUT / "audit_item_scan.csv", index=False)
    log("\n" + T.to_string(index=False))
    res["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(OUT / "audit.json", "w"), indent=1)


# ---------------------------------------------------------------- fix
def cmd_fix(a):
    train = load_train()
    out = {}
    for name in a.stores:
        p, b, seed, ratio, scale = store_spec(name)
        hist, scale = hist_of(name, train)
        ms = R5.MergedStore(p, b)
        if not (fix_dir(name) / "COMPLETE").exists():
            npairs = R13.save_fixed(fix_dir(name), ms, hist, scale)
        else:
            npairs = None; log(f"{name}: exists")
        # compare with the stored (old) columns
        old = ms.frame(R13.FIX_FEATS)
        r = {"rows": int(len(old)), "dup_pairs": npairs, "scale": scale}
        for c in R13.FIX_FEATS:
            new = np.load(fix_dir(name) / f"{c}.npy")
            o = old[c].to_numpy().astype(np.float64); n = new.astype(np.float64)
            same = (np.isclose(o, n, rtol=1e-6, atol=1e-5) | (np.isnan(o) & np.isnan(n)))
            r[c] = dict(share_equal=float(same.mean()), old_mean=float(np.nanmean(o)), new_mean=float(np.nanmean(n)))
        out[name] = r
        log(f"{name}: {json.dumps(r)}")
        del ms, old; gc.collect()
    prev = json.load(open(OUT / "fix.json")) if (OUT / "fix.json").exists() else {}
    prev.update(out)
    json.dump(prev, open(OUT / "fix.json", "w"), indent=1)


# ---------------------------------------------------------------- oof
def cmd_oof(a):
    t_all = time.time()
    seeds, data_seed, run = [0, 1, 2], 7, "fix_r1"
    log(f"E026 oof {run}: {vars(a)}")
    train = load_train()
    _, val = random_split(train, 0.2, seed=42)
    gt = to_gt(val)
    ms = open_store("s42"); mk = mask_of(ms)
    hA, hB = halves()
    hits, rows = {}, []
    for fold, (tr, ev) in {"A->B": (hA, hB), "B->A": (hB, hA)}.items():
        t = time.time()
        ivu = R7.inner_val_users(tr, seeds)
        D = R7.Data7([(ms, mk, tr, ivu)], FEATS, presample_neg=300, seed=data_seed)
        models, R, curves = R8.train(D, tr, gt, seeds, "lambdarank", max_rounds=a.max_rounds)
        del D; gc.collect()
        np.save(OUT / f"curves_{run}_{fold.replace('->', '')}.npy", np.array(curves))
        preds = R6.predict(ms, mk, FEATS, ev, models)
        hits[fold] = RK.hits(preds, gt, ev)
        rows.append(dict(run=run, fold=fold, rounds=int(R), r20=float(hits[fold][0].sum() / hits[fold][1].sum()),
                         minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
        if fold == "A->B":
            g = np.mean([b.feature_importance("gain") for b in models], 0)
            imp = pd.DataFrame({"feature": FEATS, "gain": g}).sort_values("gain", ascending=False)
            imp["gain_share"] = imp.gain / imp.gain.sum()
            imp.to_csv(OUT / f"importance_{run}.csv", index=False)
        del models; gc.collect()
    H = np.concatenate([hits[f][0] for f in hits]); Dn = np.concatenate([hits[f][1] for f in hits])
    res = dict(run=run, oof=float(H.sum() / Dn.sum()), per_fold={f: float(h[0].sum() / h[1].sum()) for f, h in hits.items()},
               rounds={r["fold"]: r["rounds"] for r in rows})
    if not N_SUB:
        z = np.load(ROOT / "experiments/e025/hits_base_r1.npz")
        dH = np.concatenate([hits[f][0] - z[f"{f}|h"] for f in hits]); D0 = np.concatenate([z[f"{f}|d"] for f in hits])
        res["leaky_ref"] = "E025 base_r1 (same seeds / presample rng, leaky columns)"
        res["delta_vs_leaky"] = float(dH.sum() / D0.sum()); res["se_vs_leaky"] = float(np.sqrt(len(dH)) * dH.std() / D0.sum())
        res["delta_vs_leaky_per_fold"] = {f: float((hits[f][0] - z[f"{f}|h"]).sum() / z[f"{f}|d"].sum()) for f in hits}
        np.savez(OUT / f"hits_{run}.npz", **{f"{f}|{k}": x for f, (h, d) in hits.items() for k, x in (("h", h), ("d", d))})
    res["minutes"] = round((time.time() - t_all) / 60, 1)
    pd.DataFrame(rows).to_csv(OUT / f"results_{run}.csv", index=False)
    json.dump(res, open(OUT / f"summary_{run}.json", "w"), indent=1)
    log(f"OOF {run}: {json.dumps(res)}")


# ---------------------------------------------------------------- final
def cmd_final(a):
    t_all = time.time()
    train = load_train()
    allu = np.arange(N_USERS) if not N_SUB else np.unique(np.concatenate(halves()))
    seeds = [0, 1, 2]
    ivu = R7.inner_val_users(allu, seeds)
    none = np.array([], np.int64)
    parts = []
    for k, name in enumerate(["r101", "r102", "r103", "r104", "s42", "s7"]):
        ms = open_store(name)
        parts.append((ms, mask_of(ms), allu, ivu if k == 0 else none))
    D = R7.Data7(parts, FEATS, presample_neg=300)
    log(f"training data: {len(D.y):,} rows, {int(D.y.sum()):,} positives")
    _, val101 = random_split(train, 0.1, seed=101)
    models, R, curves = R8.train(D, allu, to_gt(val101), seeds, "lambdarank", max_rounds=a.max_rounds)
    del D; gc.collect()
    np.save(OUT / "curves_final.npy", np.array(curves))
    m = np.mean(curves, 0)
    log(f"final: {R} rounds (mean curve {m[R // RK.STEP - 1]:.5f}, max {m.max():.5f})")
    g = np.mean([b.feature_importance("gain") for b in models], 0)
    imp = pd.DataFrame({"feature": FEATS, "gain": g}).sort_values("gain", ascending=False)
    imp["gain_share"] = imp.gain / imp.gain.sum()
    imp.to_csv(OUT / "importance_final.csv", index=False)
    full = open_store("full"); mk = mask_of(full)
    S = R8.score_all(full, mk, FEATS, allu, models)
    preds = R8.top20_of(S)
    res = dict(rounds=int(R), curve_at_rounds=float(m[R // RK.STEP - 1]), curve_max=float(m.max()),
               top_features=imp.feature.head(15).tolist())
    if N_SUB:
        log(f"smoke: {len(preds)} users scored")
    else:
        S.to_parquet(SCORES / "e026_final.parquet", index=False)
        R8.save_models(models, MODELS, "e026_final")
        pc = R8.top20_of(pd.read_parquet(SCORES / "e018_C.parquet"))
        diff = np.array([20 - len(set(preds[u]) & set(pc[u])) for u in preds])
        res["diff_vs_C_mean"] = float(diff.mean())
        res["diff_vs_C_dist"] = {int(k): int(v) for k, v in zip(*np.unique(diff, return_counts=True))}
        ic = pd.read_csv(ROOT / "experiments/e018/importance_C.csv")
        J = ic[["feature", "gain_share"]].rename(columns={"gain_share": "share_C"}).merge(
            imp[["feature", "gain_share"]].rename(columns={"gain_share": "share_E026"}), on="feature")
        J["delta"] = J.share_E026 - J.share_C
        J["rank_C"] = J.share_C.rank(ascending=False).astype(int); J["rank_E026"] = J.share_E026.rank(ascending=False).astype(int)
        J.sort_values("share_E026", ascending=False).to_csv(OUT / "importance_vs_C.csv", index=False)
        oof = json.load(open(OUT / "summary_fix_r1.json"))["oof"] if (OUT / "summary_fix_r1.json").exists() else float("nan")
        f = ROOT / "submissions" / f"{date.today():%Y%m%d}_e026_fix.csv"
        write(preds, f, train, local_r20=float("nan"),
              note=f"E026: E018 C with leak-fixed i_rating_number/i_average_rating/dup_partner, {R} rounds; "
                   f"new seed-42 OOF baseline {oof:.5f}")
        res["submission"] = str(f.relative_to(ROOT))
        log(f"wrote {res['submission']} (items/user differing from C: {res['diff_vs_C_mean']:.2f})")
    res["minutes"] = round((time.time() - t_all) / 60, 1)
    json.dump(res, open(OUT / "summary_final.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "fix", "oof", "final"])
    ap.add_argument("--stores", nargs="+", default=STORES)
    ap.add_argument("--audit-users", type=int, default=6000)
    ap.add_argument("--max-rounds", type=int, default=R8.MAX_ROUNDS)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    global N_SUB, OUT
    N_SUB = a.n
    OUT = OUT / "smoke" if a.n else OUT
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    {"audit": cmd_audit, "fix": cmd_fix, "oof": cmd_oof, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
