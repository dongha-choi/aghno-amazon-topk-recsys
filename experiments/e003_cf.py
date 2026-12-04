"""E003: CF candidate models on the random split (seed 42, ratio 0.2).

Models: ItemKNN(cosine+shrink, #neighbours), RP3beta(alpha, beta), EASE(lambda, float32), iALS(implicit).
Reports Recall@20 (Kaggle micro + macro for reference) and Recall@100/200 (candidate coverage for re-ranking).
Results -> experiments/e003_results.csv. Best configs re-checked on split seed 7.
Run: python experiments/e003_cf.py [itemknn rp3 ease ials confirm]
"""
import sys, time, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from src.data import load_train
from src.split import random_split, to_gt
from src.metrics import recall_at_k, recall_macro
from src import cf

OUT = ROOT / "experiments" / "e003_results.csv"
FIELDS = ["seed", "model", "params", "r20", "r20_macro", "r100", "r200", "fit_s", "pred_s"]
train = load_train()


def split(seed):
    fit, val = random_split(train, 0.2, seed=seed)
    return cf.to_csr(fit), to_gt(val)


def run(model, name, params, X, gt, seed, G=None):
    t0 = time.time()
    model.fit(X, G) if G is not None else model.fit(X)
    t1 = time.time()
    p = cf.topk(model, X, gt.keys(), 200)
    t2 = time.time()
    row = dict(seed=seed, model=name, params=params, r20=recall_at_k(p, gt, 20), r20_macro=recall_macro(p, gt, 20),
               r100=recall_at_k(p, gt, 100), r200=recall_at_k(p, gt, 200), fit_s=round(t1 - t0), pred_s=round(t2 - t1))
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"{name:8s} {params:40s} R@20={row['r20']:.5f} (macro {row['r20_macro']:.5f}) "
          f"R@100={row['r100']:.4f} R@200={row['r200']:.4f}  [{row['fit_s']}s+{row['pred_s']}s]", flush=True)
    return row


def grid_itemknn(X, gt, seed):
    for sh in [50, 100, 200, 500, 1000]:
        for k in [200, 1000, None]:
            run(cf.ItemKNN(k=k, shrink=sh), "ItemKNN", f"k={k} shrink={sh}", X, gt, seed)


def grid_rp3(X, gt, seed):
    for a in [0.5, 0.75, 1.0]:
        for b in [0.0, 0.2, 0.4, 0.6]:
            run(cf.RP3beta(alpha=a, beta=b, k=None), "RP3beta", f"alpha={a} beta={b} k=None", X, gt, seed)


def grid_ease(X, gt, seed, lams=(100, 300, 1000, 3000, 10000)):
    G = (X.T @ X).toarray().astype(np.float32)
    for lam in lams:
        run(cf.EASE(lam), "EASE", f"lambda={lam}", X, gt, seed, G=G)


def grid_ials(X, gt, seed):
    for reg in [0.01, 0.1, 1.0]:
        for alpha in [1.0, 5.0, 20.0, 50.0]:
            run(cf.IALS(128, reg, alpha, 15), "iALS", f"f=128 reg={reg} alpha={alpha} it=15", X, gt, seed)


def refine(X, gt, seed):
    grid_ease(X, gt, seed, lams=(500, 700))
    for a in [0.25, 0.4]:
        for b in [0.1, 0.2, 0.3]:
            run(cf.RP3beta(alpha=a, beta=b), "RP3beta", f"alpha={a} beta={b} k=None", X, gt, seed)
    for f in [64, 256, 512]:
        run(cf.IALS(f, 1.0, 20.0, 15), "iALS", f"f={f} reg=1.0 alpha=20.0 it=15", X, gt, seed)
    for reg in [10.0, 100.0]:
        run(cf.IALS(256, reg, 20.0, 15), "iALS", f"f=256 reg={reg} alpha=20.0 it=15", X, gt, seed)


BEST = {  # best config per model on seed 42 (grid + refine, see experiments/e003_results.csv)
    "ItemKNN": lambda: cf.ItemKNN(k=None, shrink=100),
    "RP3beta": lambda: cf.RP3beta(alpha=0.25, beta=0.2),
    "EASE": lambda: cf.EASE(500),
    "iALS": lambda: cf.IALS(512, 600.0, 100.0, 30),
}
BEST_PARAMS = {"ItemKNN": "k=None shrink=100", "RP3beta": "alpha=0.25 beta=0.2 k=None", "EASE": "lambda=500",
               "iALS": "f=512 reg=600.0 alpha=100.0 it=30"}


def confirm(*_):
    """Re-evaluate the best config of each model on an independent split (seed 7)."""
    X7, gt7 = split(7)
    for name, mk in BEST.items():
        run(mk(), name, BEST_PARAMS[name], X7, gt7, 7)


if __name__ == "__main__":
    which = sys.argv[1:] or ["itemknn", "rp3", "ease", "ials"]
    X, gt = split(42)
    for w in which:
        {"itemknn": grid_itemknn, "rp3": grid_rp3, "ease": grid_ease, "ials": grid_ials, "refine": refine,
         "confirm": confirm}.get(w, lambda *a: None)(X, gt, 42)
