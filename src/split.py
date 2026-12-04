"""Local validation split mimicking the inferred test construction.

Inferred (see docs/eda_summary.md): for each user, test = random round(0.2 * n_total) interactions,
train = the rest. The train-count histogram has bumps every 4 (14, 18, 22, ...) which only round(0.2n)
with n_total >= 15 reproduces.

`random_split` applies the same rule to train.csv: hold out round(ratio * n_u) random interactions per user.
`temporal_split` holds out the latest round(ratio * n_u) by timestamp (for comparison / LB A-B test).
"""
import numpy as np
import pandas as pd


def _n_hold(n: np.ndarray, ratio: float) -> np.ndarray:
    return np.rint(n * ratio).astype(int)


def random_split(df: pd.DataFrame, ratio: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["_r"] = rng.random(len(d))
    d["_rank"] = d.groupby("user_id")["_r"].rank(method="first") - 1
    n = d.groupby("user_id")["item_id"].transform("size").to_numpy()
    is_val = d["_rank"].to_numpy() < _n_hold(n, ratio)
    d = d.drop(columns=["_r", "_rank"])
    return d[~is_val].reset_index(drop=True), d[is_val].reset_index(drop=True)


def temporal_split(df: pd.DataFrame, ratio: float = 0.2):
    d = df.copy()
    d["_rank"] = d.groupby("user_id")["timestamp"].rank(method="first", ascending=False) - 1
    n = d.groupby("user_id")["item_id"].transform("size").to_numpy()
    is_val = d["_rank"].to_numpy() < _n_hold(n, ratio)
    d = d.drop(columns=["_rank"])
    return d[~is_val].reset_index(drop=True), d[is_val].reset_index(drop=True)


def to_gt(val: pd.DataFrame) -> dict:
    return val.groupby("user_id")["item_id"].apply(list).to_dict()
