"""E005: insert artifact gap-fill candidates (src/artifact.py) into the iALS Top-20.

Recall@20 is set-based, so "insert at the front" == "replace the lowest-ranked iALS items". Variants:
max_tier (which gap rules are used) x max_insert (max #candidates inserted per user).
Base = iALS f=512 reg=600 alpha=100 it=30 (E003 best). No-artifact baseline = iALS alone.
Run: python experiments/e005_gapfill.py            (seed 42 grid + seed 7 check of the best rules)
     python experiments/e005_gapfill.py submit T M (full train, tier<=T, max_insert=M)
"""
import sys, csv
from datetime import date
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from src.data import load_train, load_test_users, PROC
from src.split import random_split, to_gt
from src.metrics import recall_at_k, recall_macro
from src import cf, artifact
from src.submission import write

CACHE = PROC / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "experiments" / "e005_results.csv"
IALS_KW = dict(factors=512, reg=600.0, alpha=100.0, iters=30)
train = load_train()
order = artifact.file_user_order()


def ials_factors(tag, hist):
    p = CACHE / f"ials_512_600_100_30_{tag}.npz"
    if p.exists():
        z = np.load(p)
        return z["U"], z["V"]
    m = cf.IALS(**IALS_KW).fit(cf.to_csr(hist))
    np.savez(p, U=m.U, V=m.V)
    return m.U, m.V


class Fixed:
    def __init__(self, U, V): self.U, self.V = U, V
    def score(self, Xb, users): return self.U[users] @ self.V.T


def evaluate(seed, grid):
    fit, val = random_split(train, 0.2, seed=seed)
    gt = to_gt(val)
    U, V = ials_factors(f"seed{seed}", fit)
    X = cf.to_csr(fit)
    base = cf.topk(Fixed(U, V), X, gt.keys(), 40)
    T = artifact.gap_tiers(fit, order)
    score = lambda u, items: U[u] @ V[items].T
    b20 = {u: l[:20] for u, l in base.items()}
    r0 = recall_at_k(b20, gt)
    rows = [dict(seed=seed, max_tier=0, max_insert=0, r20=r0, r20_macro=recall_macro(b20, gt), gain=0.0,
                 inserted_per_user=0.0, new_per_user=0.0)]
    print(f"seed {seed} iALS alone R@20={r0:.5f}", flush=True)
    for mt, mi in grid:
        p = artifact.insert(base, T, score, mt, mi)
        r = recall_at_k(p, gt)
        new = np.mean([len(set(p[u]) - set(b20[u])) for u in gt])  # items not already in iALS top-20
        rows.append(dict(seed=seed, max_tier=mt, max_insert=mi, r20=r, r20_macro=recall_macro(p, gt), gain=r - r0,
                         inserted_per_user=np.mean([min(mi, int(((T[u].data <= mt)).sum())) for u in gt]),
                         new_per_user=new))
        print(f"  tier<={mt} ({artifact.TIER_NAMES[mt]:5s}) max_insert={mi:2d}: R@20={r:.5f} "
              f"gain={r - r0:+.5f} ({(r / r0 - 1) * 100:+.1f}%)  new items/user={new:.3f}", flush=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


if __name__ == "__main__":
    if sys.argv[1:2] == ["submit"]:
        mt, mi = int(sys.argv[2]), int(sys.argv[3])
        import pandas as pd
        res = pd.read_csv(OUT)
        hit = res[(res.seed == 42) & (res.max_tier == mt) & (res.max_insert == mi)]
        local = float(hit.r20.iloc[-1]) if len(hit) else None
        U, V = ials_factors("full", train)
        users = load_test_users()
        X = cf.to_csr(train)
        base = cf.topk(Fixed(U, V), X, users, 40)
        T = artifact.gap_tiers(train, order)  # neighbours' full train items
        p = artifact.insert(base, T, lambda u, items: U[u] @ V[items].T, mt, mi)
        out = ROOT / "submissions" / f"{date.today():%Y%m%d}_e005_ials_gap_t{mt}_m{mi}.csv"
        write(p, out, train, local_r20=local, note=f"E005 iALS + gap-fill tier<={mt} max_insert={mi}")
        print("local R@20 (seed 42):", local, "| wrote", out.relative_to(ROOT))
        print("users with >=1 inserted candidate:", np.mean([(T[u].data <= mt).any() for u in users]))
    else:
        grid = [(mt, mi) for mt in [1, 2, 3, 4, 5] for mi in [1, 2, 3, 5, 20]]
        evaluate(42, grid)
