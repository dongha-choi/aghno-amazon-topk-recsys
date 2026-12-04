"""E024: input weighting of the user x item matrix for base CF models, standalone R@20 / R@200.

Split: random_split seed 42 (0.2), models fit on the fit 80%; the weighted matrix is both the model input and the
scoring profile (seen items = same non-zeros, filtered by src.cf.topk).
Weightings (data are binary, so tf = 1 everywhere; "documents" = users, "terms" = items):
  bin          : 0/1 (current)
  tfidf        : w_ui = idf_i,                          idf_i = log(N_users) - log1p(pop_i)
  bm25 K1,B    : w_ui = idf_i * (K1 + 1) / (K1 * L_u + 1),  L_u = (1 - B) + B * n_u / mean(n)
Every weighted matrix is rescaled so the mean non-zero weight is 1, keeping the scale-dependent hyperparameters
(EASE lambda, ItemKNN shrink, iALS alpha) comparable to the 0/1 baseline. RP3beta row/column-normalises anyway.
Models: RP3beta(a=0.25, b=0.2), EASE(lambda=500), ItemKNN(k=all, shrink=100); optional iALS(512, 600, 100, 30).
Run: python experiments/e024_weighting.py [--ials <weighting name>] [--only name,name]
"""
import sys, time, csv, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy.sparse as sp

from src.data import load_train
from src.split import random_split, to_gt
from src.metrics import recall_at_k
from src import cf

OUT = ROOT / "experiments" / "e024"
OUT.mkdir(exist_ok=True)
CSV = OUT / "results.csv"
FIELDS = ["weighting", "model", "r20", "r200", "fit_s", "pred_s"]
T0 = time.time()

ap = argparse.ArgumentParser()
ap.add_argument("--ials", default=None, help="weighting name for one iALS run (skips the 3-model grid)")
ap.add_argument("--only", default=None, help="comma-separated weighting names for the grid")
args = ap.parse_args()

train = load_train()
fit, val = random_split(train, 0.2, seed=42)
gt = to_gt(val)
users = sorted(gt)
X = cf.to_csr(fit)
n_users = X.shape[0]
pop = np.asarray(X.sum(0)).ravel()
n_u = np.asarray(X.sum(1)).ravel()
idf = (np.log(n_users) - np.log1p(pop)).astype(np.float32)


def weighted(kind, K1=None, B=None):
    W = X.tocoo(copy=True)
    if kind == "bin":
        return X
    w = idf[W.col].copy()
    if kind == "bm25":
        L = (1 - B) + B * n_u / n_u[n_u > 0].mean()
        w *= (K1 + 1) / (K1 * L[W.row] + 1)
    W.data = (w / w.mean()).astype(np.float32)
    return W.tocsr()


WEIGHTINGS = {
    "bin": ("bin", None, None),
    "tfidf": ("tfidf", None, None),
    "bm25_K1.2_B0.75": ("bm25", 1.2, 0.75),
    "bm25_K100_B0.8": ("bm25", 100.0, 0.8),   # implicit library default
    "bm25_K100_B0.4": ("bm25", 100.0, 0.4),
}


def run(model, wname, mname, Xw):
    t0 = time.time()
    model.fit(Xw)
    t1 = time.time()
    p = cf.topk(model, Xw, users, 200)
    t2 = time.time()
    row = dict(weighting=wname, model=mname, r20=recall_at_k(p, gt, 20), r200=recall_at_k(p, gt, 200),
               fit_s=round(t1 - t0), pred_s=round(t2 - t1))
    new = not CSV.exists()
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"[{time.time() - T0:5.0f}s] {wname:16s} {mname:8s} R@20={row['r20']:.5f} R@200={row['r200']:.4f} "
          f"[{row['fit_s']}s+{row['pred_s']}s]", flush=True)


if args.ials:
    Xw = weighted(*WEIGHTINGS[args.ials])
    run(cf.IALS(512, 600.0, 100.0, 30), args.ials, "iALS", Xw)
    sys.exit()

names = args.only.split(",") if args.only else list(WEIGHTINGS)
for wname in names:
    Xw = weighted(*WEIGHTINGS[wname])
    if wname != "bin":
        d = Xw.data
        print(f"{wname}: weight min/median/max = {d.min():.3f}/{np.median(d):.3f}/{d.max():.3f}", flush=True)
    run(cf.RP3beta(alpha=0.25, beta=0.2), wname, "RP3beta", Xw)
    run(cf.ItemKNN(k=None, shrink=100), wname, "ItemKNN", Xw)
    run(cf.EASE(500.0), wname, "EASE", Xw)
