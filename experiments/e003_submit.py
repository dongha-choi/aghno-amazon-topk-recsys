"""E003 submission: retrain the best single CF model on the FULL train.csv and write a validated submission.

Usage: python experiments/e003_submit.py ease 1000
       python experiments/e003_submit.py ials 512 600 100 30   (factors reg alpha [iterations, default 15])
The local Recall@20 (random split seed 42) of the same config is looked up in experiments/e003_results.csv and
registered for tools/sync_submissions.py.
"""
import sys
from datetime import date
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_train, load_test_users
from src import cf
from src.submission import write

name, *args = sys.argv[1:]
model = {
    "ease": lambda a: cf.EASE(float(a[0])),
    "itemknn": lambda a: cf.ItemKNN(k=None if a[0] == "None" else int(a[0]), shrink=float(a[1])),
    "rp3": lambda a: cf.RP3beta(alpha=float(a[0]), beta=float(a[1])),
    "ials": lambda a: cf.IALS(int(a[0]), float(a[1]), float(a[2]), int(a[3]) if len(a) > 3 else 15),
}[name](args)
PARAMS = {  # same string format as e003_results.csv
    "ease": lambda a: f"lambda={int(float(a[0]))}",
    "itemknn": lambda a: f"k={a[0]} shrink={int(float(a[1]))}",
    "rp3": lambda a: f"alpha={float(a[0])} beta={float(a[1])} k=None",
    "ials": lambda a: f"f={int(a[0])} reg={float(a[1])} alpha={float(a[2])} it={int(a[3]) if len(a) > 3 else 15}",
}
import pandas as pd
res = pd.read_csv(ROOT / "experiments" / "e003_results.csv")
hit = res[(res.seed == 42) & (res.params == PARAMS[name](args))]
local_r20 = float(hit.r20.iloc[-1]) if len(hit) else None
print("local R@20 (seed 42):", local_r20)
tag = f"{name}_" + "_".join(args)

train = load_train()
X = cf.to_csr(train)
model.fit(X)
users = load_test_users()
preds = cf.topk(model, X, users, 20)
out = ROOT / "submissions" / f"{date.today():%Y%m%d}_e003_{tag}.csv"
write(preds, out, train, local_r20=local_r20, note=f"E003 {name} {PARAMS[name](args)}")  # validates format
print("wrote", out.relative_to(ROOT))
