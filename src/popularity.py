"""Popularity recommenders (exclude each user's seen items)."""
import numpy as np
import pandas as pd

DAY_MS = 86_400_000


def item_scores(df: pd.DataFrame, mode: str = "count", half_life_days: float = 365.0, window_days: float = 365.0,
                n_items: int | None = None) -> np.ndarray:
    n_items = n_items or int(df.item_id.max()) + 1
    t_end = df.timestamp.max()
    if mode == "count":
        w = np.ones(len(df))
    elif mode == "decay":
        w = 0.5 ** ((t_end - df.timestamp.to_numpy()) / (half_life_days * DAY_MS))
    elif mode == "window":
        w = (df.timestamp.to_numpy() >= t_end - window_days * DAY_MS).astype(float)
    else:
        raise ValueError(mode)
    s = np.bincount(df.item_id.to_numpy(), weights=w, minlength=n_items).astype(float)
    # tie-break by all-time count so results are deterministic and sensible
    s += 1e-9 * np.bincount(df.item_id.to_numpy(), minlength=n_items)
    return s


def recommend(scores: np.ndarray, seen: pd.DataFrame, users, k: int = 20) -> dict:
    order = np.argsort(-scores, kind="stable")
    seen_sets = seen.groupby("user_id")["item_id"].apply(set).to_dict()
    head = order[: k + 400]  # max seen per user is 387
    out = {}
    for u in users:
        s = seen_sets.get(u, set())
        out[u] = [int(i) for i in head if i not in s][:k]
    return out
