"""Check: does training on more history explain LB/local = 1.113 for iALS (E003)?

Local trains on fit = 80% of train; the submission trains on 100% of train (1.25x data per user).
Simulate the same 1.25x ratio inside the local split: fit2 = fit minus round(0.2 * n) random items per user
(= 64% of train), evaluate both on the same val (seed 42). Ratio R@20(fit) / R@20(fit2) estimates the effect.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_train
from src.split import random_split, to_gt
from src.metrics import recall_at_k
from src import cf, popularity as pop

train = load_train()
fit, val = random_split(train, 0.2, seed=42)
fit2, _ = random_split(fit, 0.2, seed=1)
gt = to_gt(val)
for nm, f in [("fit (80%)", fit), ("fit2 (64%)", fit2)]:
    X = cf.to_csr(f)
    # seen-filter must use the full fit (items in fit\\fit2 are not in val anyway, but keep them excluded)
    m = cf.IALS(512, 600.0, 100.0, 30).fit(X)
    # iALS scores use the learned user factors; filter with the FULL fit so both runs exclude the same items
    out = cf.topk(m, cf.to_csr(fit), gt.keys(), 20)
    s_pop = pop.item_scores(f, n_items=19547)
    pp = pop.recommend(s_pop, fit, gt.keys())
    print(f"{nm:11s} iALS R@20={recall_at_k(out, gt):.5f}  pop R@20={recall_at_k(pp, gt):.5f}", flush=True)
