"""Kaggle metric: Recall@20 (micro-averaged), checked against docs/competition.md "Evaluation":

  "모든 유저에 대해 맞힌 아이템 수를 합산하고, 이를 정답 아이템 수의 합(유저당 최대 20개까지만 계산)으로 나눈 값"
  => score = sum_u |Top20_u ∩ GT_u| / sum_u min(|GT_u|, 20)        (micro, = recall_at_k)

`recall_macro` (mean_u |Top20_u ∩ GT_u| / min(|GT_u|, 20)) is NOT the Kaggle metric; it is reported only for reference
(it weights every user equally, while micro weights users by |GT_u|, i.e. heavy users count more).
"""
from typing import Mapping, Sequence


def _per_user(preds, gt, k):
    for u, g in gt.items():
        g = set(g)
        if not g:
            continue
        p = preds.get(u, [])
        yield len(set(list(p)[:k]) & g), min(len(g), k)


def recall_at_k(preds: Mapping[int, Sequence[int]], gt: Mapping[int, Sequence[int]], k: int = 20) -> float:
    """Kaggle metric (micro). preds: user -> ranked item list; gt: user -> GT items. Missing preds count as 0 hits."""
    hits = denom = 0
    for h, d in _per_user(preds, gt, k):
        hits += h
        denom += d
    return hits / denom if denom else 0.0


def recall_macro(preds, gt, k: int = 20) -> float:
    """Reference only: per-user recall averaged over users."""
    vals = [h / d for h, d in _per_user(preds, gt, k)]
    return sum(vals) / len(vals) if vals else 0.0


def recall_both(preds, gt, k: int = 20) -> dict:
    return {"micro": recall_at_k(preds, gt, k), "macro": recall_macro(preds, gt, k)}


def recall_per_user(preds, gt, k: int = 20) -> dict:
    out = {}
    for u, g in gt.items():
        g = set(g)
        p = preds.get(u, [])
        out[u] = (len(set(list(p)[:k]) & g), min(len(g), k))
    return out
