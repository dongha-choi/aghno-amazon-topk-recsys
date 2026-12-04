"""E005b: wider gap-fill windows and distance-weighted ranking (seed 42 and 7).

Base = iALS f=512 reg=600 alpha=100 it=30 (cached factors from E005). Candidate rules (own items removed):
  hard   W : item held by some user within W on the left AND within W on the right;
             priority = closer of the two farthest sides (max(dL, dR) smaller = better), ties by iALS score
  dist2  W : same two-sided condition, priority = sum of 1/d over all holders within W on both sides
  dist1  W : one-sided allowed, priority = sum of 1/d within W (left + right); optional min score threshold
Each rule replaces the lowest iALS items with up to m candidates (Recall@20 is set-based).
Run: python experiments/e005b_wide.py | python experiments/e005b_wide.py submit <mode> <W> <m> [thr]
"""
import sys, csv
from datetime import date
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import importlib.util

from src.data import load_train, load_test_users
from src.split import random_split, to_gt
from src.metrics import recall_at_k
from src import cf, artifact as A
from src.submission import write

spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
OUT = ROOT / "experiments" / "e005b_results.csv"
WMAX = 20
train, order = e5.train, e5.order


def candidates(hist, W_list):
    F, DL, DR, SL, SR = A.side_distances(hist, order, WMAX)
    C = {}
    for W in W_list:
        dl = DL.copy(); dl.data[dl.data > W] = 0; dl.eliminate_zeros()
        dr = DR.copy(); dr.data[dr.data > W] = 0; dr.eliminate_zeros()
        both = A._bin(dl).multiply(A._bin(dr))
        far = dl.maximum(dr).multiply(both)
        hard = far.copy(); hard.data = (WMAX + 1) - hard.data  # higher = better
        # 1/d sums restricted to d <= W: recompute from distances is not possible, so rebuild per W
        _, _, _, sl, sr = A.side_distances(hist, order, W) if W < WMAX else (None, None, None, SL, SR)
        s = (sl + sr).tocsr()
        C[("hard", W)] = A.to_user_rows(A.drop_own(hard, F), order)
        C[("dist2", W)] = A.to_user_rows(A.drop_own(s.multiply(both).tocsr(), F), order)
        C[("dist1", W)] = A.to_user_rows(A.drop_own(s, F), order)
    return C


def rules():
    for W in [5, 7, 10, 15, 20]:
        for m in [2, 3, 5]:
            yield ("hard", W, m, None)
    for W in [5, 10, 20]:
        for m in [2, 3, 5]:
            yield ("dist2", W, m, None)
            for thr in [None, 1.0, 1.5]:
                yield ("dist1", W, m, thr)


def evaluate(seed):
    fit, val = random_split(train, 0.2, seed=seed)
    gt = to_gt(val)
    U, V = e5.ials_factors(f"seed{seed}", fit)
    base = cf.topk(e5.Fixed(U, V), cf.to_csr(fit), gt.keys(), 40)
    r0 = recall_at_k({u: l[:20] for u, l in base.items()}, gt)
    score = lambda u, items: U[u] @ V[items].T
    C = candidates(fit, [5, 7, 10, 15, 20])
    print(f"seed {seed} iALS alone {r0:.5f}", flush=True)
    rows = []
    for mode, W, m, thr in rules():
        p = A.insert_ranked(base, C[(mode, W)], score, m, min_value=thr)
        r = recall_at_k(p, gt)
        rows.append(dict(seed=seed, mode=mode, W=W, m=m, thr=thr if thr is not None else "", r20=r, gain=r - r0))
        print(f"  {mode:5s} W={W:2d} m={m} thr={thr}: R@20={r:.5f} gain={r - r0:+.5f} ({(r / r0 - 1) * 100:+.1f}%)",
              flush=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    if sys.argv[1:2] == ["submit"]:
        mode, W, m = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        thr = float(sys.argv[5]) if len(sys.argv) > 5 else None
        import pandas as pd
        res = pd.read_csv(OUT)
        sel = res[(res.seed == 42) & (res["mode"] == mode) & (res.W == W) & (res.m == m)]
        sel = sel[sel.thr.isna()] if thr is None else sel[sel.thr == thr]
        local = float(sel.r20.iloc[-1]) if len(sel) else None
        U, V = e5.ials_factors("full", train)
        users = load_test_users()
        base = cf.topk(e5.Fixed(U, V), cf.to_csr(train), users, 40)
        C = candidates(train, [W])
        p = A.insert_ranked(base, C[(mode, W)], lambda u, items: U[u] @ V[items].T, m, min_value=thr)
        tag = f"{mode}_w{W}_m{m}" + (f"_thr{thr:g}" if thr is not None else "")
        out = ROOT / "submissions" / f"{date.today():%Y%m%d}_e005b_ials_{tag}.csv"
        write(p, out, train, local_r20=local, note=f"E005b iALS + gap {mode} W={W} m={m} thr={thr}")
        print("local R@20 (seed 42):", local, "| wrote", out.relative_to(ROOT))
    else:
        for seed in [42, 7]:
            evaluate(seed)
