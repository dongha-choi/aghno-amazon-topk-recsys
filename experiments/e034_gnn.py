"""E034: artifact-graph LightGCN (src/gnn.py) scores as ranker features.
  check --split 101 [--alpha a]   standalone R@20 on the 0.1 split (hist = fit) vs iALS (cached factors)
  feats --store r101|...|full     train on the store's hist, write gnn_score / gnn_z for every store row to
                                  cache/e034_gnn_<store>/ (row order of the store; read via rerank_v12.ExtStore)
"""
import sys, json, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.data import load_train, PROC, N_USERS
from src.split import random_split
from src import gnn as G, rerank_v5 as R5, rerank_v7 as R7, rerank_v3 as R3, rerank_v12 as R12

CACHE = PROC / "cache"
OUT = ROOT / "experiments" / "e034"
log = R12.log
GNN_FEATS = ["gnn_score", "gnn_z"]


def hist_of(store, train):
    if store.startswith("r1"):
        return random_split(train, 0.1, seed=int(store[1:]))
    if store == "s42":
        return random_split(train, 0.2, seed=42)
    if store == "s7":
        return random_split(train, 0.2, seed=7)
    return train, train.iloc[:0]


def store_paths(store):
    if store.startswith("r1"):
        return R7.split_paths(int(store[1:]), 0.1)
    return {"s42": (CACHE / "e015_local_trall_evall", CACHE / "e009_local"), "s7": (CACHE / "e016_s7", CACHE / "e009_local_s7"),
            "full": (CACHE / "e015_full", CACHE / "e009_full")}[store]


def cmd_check(a):
    train = load_train()
    fit, val = hist_of(f"r{a.split}", train)
    import importlib.util
    spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
    e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
    Ui, Vi = e5.ials_factors(f"r10seed{a.split}", fit)
    res = {"ials": G.topk_recall(Ui, Vi, fit, val)}
    log(f"ials R@20 {res['ials']:.5f}")
    for al in a.alphas:
        t = time.time()
        U, V = G.train(fit, alpha=al, epochs=a.epochs, log=log)
        res[f"gnn_a{al}"] = G.topk_recall(U, V, fit, val)
        log(f"gnn alpha {al}: R@20 {res[f'gnn_a{al}']:.5f} ({time.time() - t:.0f}s)")
    json.dump(res, open(OUT / f"check_s{a.split}.json", "w"), indent=1)


def cmd_feats(a):
    t = time.time()
    train = load_train()
    hist, _ = hist_of(a.store, train)
    U, V = G.train(hist, alpha=a.alpha, epochs=a.epochs, log=log)
    p, b = store_paths(a.store)
    ms = R5.MergedStore(p, b)
    uu = np.asarray(ms.user_id).astype(np.int64); ii = np.asarray(ms.item_id).astype(np.int64)
    sc = G.pair_scores(U, V, uu, ii)
    z = R3.within_user_z(uu, sc) if hasattr(R3, "within_user_z") else None
    if z is None:
        s = pd.Series(sc); g = s.groupby(uu)
        z = ((s - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy(np.float32)
    out = CACHE / f"e034_gnn{a.tag}_{a.store}"; out.mkdir(parents=True, exist_ok=True)
    np.save(out / "gnn_score.npy", sc.astype(np.float32)); np.save(out / "gnn_z.npy", np.asarray(z, np.float32))
    (out / "COMPLETE").write_text(f"{len(sc)} rows, alpha {a.alpha}, epochs {a.epochs}\n")
    log(f"[{out.name}] {len(sc):,} rows ({(time.time() - t) / 60:.1f} min)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "feats"])
    ap.add_argument("--split", type=int, default=101)
    ap.add_argument("--store", default="r101")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    {"check": cmd_check, "feats": cmd_feats}[a.cmd](a)


if __name__ == "__main__":
    main()
