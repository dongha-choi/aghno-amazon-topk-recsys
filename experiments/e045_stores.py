"""E045: reuse the E021 serving stores (random_split(train, 0.1, seed) for seed 201, 202, same build code as the
r10x training stores, labels = the removed 10%) as training stores r201, r202: E026 leak-fixed columns
-> cache/e026_fix_r20x, then check that all 55 E029 features load."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.data import load_train, PROC
from src.split import random_split
from src import rerank_v5 as R5, rerank_v6 as R6, rerank_v12 as R12, rerank_v13 as R13
CACHE = PROC / "cache"
FEATS = R6.feature_sets("e015", False)
train = load_train()
for s in [int(x) for x in sys.argv[1:]]:
    t0 = time.time()
    p, b, fx = CACHE / f"e021_serve_s{s}", CACHE / f"e009_serve_s{s}", CACHE / f"e026_fix_r{s}"
    hist = random_split(train, 0.1, seed=s)[0]
    ms = R5.MergedStore(p, b)
    if not (fx / "COMPLETE").exists():
        R13.save_fixed(fx, ms, hist, 1 / 0.9)
    es = R12.ExtStore(p, b, [fx]); mk = R5.row_mask(es.src, "e015", False)
    rows = es.rows_of(np.arange(200)); rows = rows[mk[rows]]
    F = R6.frame(es, FEATS, rows)
    print(s, "ok", F.shape, "nan share", float(F.isna().mean().mean()), f"{(time.time()-t0)/60:.1f} min", flush=True)
