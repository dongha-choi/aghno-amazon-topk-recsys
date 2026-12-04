"""Ordering Artifact features from train_reviews.jsonl user order (see docs/eda_summary.md 6, 8).

gap-fill: item i is a candidate for user u (not in u's history) when users on BOTH sides of u in file order hold i.
Tiers (lower = more precise, measured on random split seed 42 in E004):
  1 "L2&R2": the 2 users immediately left AND the 2 immediately right all hold i      (precision ~0.41)
  2 "w=1"  : immediate left neighbour and immediate right neighbour hold i            (~0.19)
  3 "w=2"  : some user within 2 on the left and some within 2 on the right hold i    (~0.12)
  4 "w=3"  : ... within 3                                                             (~0.08)
  5 "w=5"  : ... within 5                                                             (~0.04)
Each candidate gets its most precise tier.
"""
import numpy as np
import scipy.sparse as sp

from .data import load_reviews, N_USERS, N_ITEMS
from .cf import to_csr

TIER_NAMES = {1: "L2&R2", 2: "w=1", 3: "w=2", 4: "w=3", 5: "w=5"}


def file_user_order() -> np.ndarray:
    """user_ids sorted by first appearance in train_reviews.jsonl."""
    rv = load_reviews(columns=["user_id"])
    return rv.groupby("user_id")["file_pos"].min().sort_values().index.to_numpy()


def _shift(M, s):
    """row r of result = row r-s of M (s>0: neighbour s positions earlier), zero padded."""
    Z = sp.csr_matrix((abs(s), M.shape[1]), dtype=np.float32)
    return sp.vstack([Z, M[:-s]]).tocsr() if s > 0 else sp.vstack([M[-s:], Z]).tocsr()


def _bin(M):
    M = M.tocsr().astype(np.float32)
    M.data[:] = 1.0
    M.eliminate_zeros()
    return M


def gap_tiers(hist_df, order: np.ndarray | None = None, max_tier: int = 5) -> sp.csr_matrix:
    """(N_USERS x N_ITEMS) CSR in user_id row order; value = best tier (1..max_tier) of a gap-fill candidate.

    hist_df: the interactions visible to the recommender (fit for local eval, full train for submission).
    Items already in the user's own history are removed.
    """
    order = file_user_order() if order is None else order
    F = _bin(to_csr(hist_df)[order])
    masks = {}
    if max_tier >= 1:
        masks[1] = _shift(F, 1).multiply(_shift(F, 2)).multiply(_shift(F, -1)).multiply(_shift(F, -2))
    if max_tier >= 2:
        masks[2] = _shift(F, 1).multiply(_shift(F, -1))
    for t, w in [(3, 2), (4, 3), (5, 5)]:
        if max_tier >= t:
            L = _bin(sum(_shift(F, s) for s in range(1, w + 1)))
            R = _bin(sum(_shift(F, -s) for s in range(1, w + 1)))
            masks[t] = L.multiply(R)
    # best tier: start from the loosest and overwrite with tighter tiers
    T = sp.csr_matrix(F.shape, dtype=np.float32)
    for t in sorted(masks, reverse=True):
        M = _bin(masks[t])
        T = T - T.multiply(M) + M * t
    T = _bin(T).multiply(T)  # keep values
    T = (T - T.multiply(F)).tocsr()
    T.eliminate_zeros()
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return T[inv].tocsr()  # back to user_id rows


def insert(base: dict, cand: sp.csr_matrix, item_score, max_tier: int, max_insert: int, k: int = 20) -> dict:
    """Put up to `max_insert` gap candidates (tier <= max_tier, ordered by tier then model score) at the front of
    each user's ranked list, then fill with the base ranking (no duplicates), truncate to k.

    item_score(u, items) -> model scores used to order candidates inside a tier.
    """
    out = {}
    for u, lst in base.items():
        a, b = cand.indptr[u], cand.indptr[u + 1]
        items, tiers = cand.indices[a:b], cand.data[a:b]
        keep = tiers <= max_tier
        items, tiers = items[keep], tiers[keep]
        if len(items) == 0 or max_insert == 0:
            out[u] = list(lst)[:k]
            continue
        sc = item_score(u, items)
        ordr = np.lexsort((-sc, tiers))[:max_insert]
        front = [int(i) for i in items[ordr]]
        fs = set(front)
        out[u] = (front + [i for i in lst if i not in fs])[:k]
    return out


# ---------------------------------------------------------------- E005b: wide windows / distance-weighted score
def side_distances(hist_df, order: np.ndarray, w: int):
    """Nearest-neighbour distance on each side (file order) holding each item, within w.

    Returns (F, DL, DR, SL, SR) as CSR in FILE order rows:
      DL/DR: distance (1..w) to the nearest user on the left/right holding the item (absent = not within w)
      SL/SR: sum over d<=w of 1/d for users on that side holding the item
    Also returns F (file-order history). The user's own items are NOT removed here (see `drop_own`).
    """
    F = _bin(to_csr(hist_df)[order])
    out = []
    for sgn in (1, -1):  # left, right
        D = sp.csr_matrix(F.shape, dtype=np.float32)
        S = D.copy()
        for d in range(w, 0, -1):  # overwrite with closer distances
            M = _shift(F, sgn * d)
            D = D - D.multiply(M) + M * d
            S = S + M * (1.0 / d)
        out += [D.tocsr(), S.tocsr()]
    DL, SL, DR, SR = out
    return F, DL, DR, SL, SR


def to_user_rows(M, order):
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return M[inv].tocsr()


def drop_own(M, F):
    M = (M - M.multiply(F)).tocsr()
    M.eliminate_zeros()
    return M


def insert_ranked(base: dict, C: sp.csr_matrix, item_score, max_insert: int, k: int = 20, min_value=None) -> dict:
    """Like `insert`, but C values are priorities where HIGHER is better (ties -> model score).
    Only candidates with value >= min_value are used."""
    out = {}
    for u, lst in base.items():
        a, b = C.indptr[u], C.indptr[u + 1]
        items, vals = C.indices[a:b], C.data[a:b]
        if min_value is not None:
            keep = vals >= min_value
            items, vals = items[keep], vals[keep]
        if len(items) == 0 or max_insert == 0:
            out[u] = list(lst)[:k]
            continue
        sc = item_score(u, items)
        ordr = np.lexsort((-sc, -vals))[:max_insert]
        front = [int(i) for i in items[ordr]]
        fs = set(front)
        out[u] = (front + [i for i in lst if i not in fs])[:k]
    return out
