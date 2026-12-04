"""E001: popularity baselines. Local Recall@20 under random and temporal splits; writes submission for best random-split variant."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datetime import date

from src.data import load_train, load_test_users
from src.split import random_split, temporal_split, to_gt
from src.metrics import recall_at_k
from src import popularity as pop
from src.submission import write

train = load_train()
variants = {
    "count": dict(mode="count"),
    "window365": dict(mode="window", window_days=365),
    "window180": dict(mode="window", window_days=180),
    "decay180": dict(mode="decay", half_life_days=180),
    "decay365": dict(mode="decay", half_life_days=365),
}
res = {}
for split_name, (fit, val) in {"random": random_split(train, 0.2, seed=42), "temporal": temporal_split(train, 0.2)}.items():
    gt = to_gt(val)
    for name, kw in variants.items():
        s = pop.item_scores(fit, n_items=19547, **kw)
        preds = pop.recommend(s, fit, gt.keys())
        res[(split_name, name)] = recall_at_k(preds, gt)
        print(f"{split_name:9s} {name:10s} recall@20={res[(split_name, name)]:.5f}")

# submissions for count (all-time) and decay365 — LB A/B between them tells whether test is temporal
test_users = load_test_users()
for name in ["count", "decay180"]:
    s = pop.item_scores(train, n_items=19547, **variants[name])
    preds = pop.recommend(s, train, test_users)
    out = Path(__file__).resolve().parents[1] / "submissions" / f"{date.today():%Y%m%d}_e001_pop_{name}.csv"
    write(preds, out, train)
    print("wrote", out.name)
