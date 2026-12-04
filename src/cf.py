"""Collaborative-filtering candidate models (ID only): ItemKNN(cosine), RP3beta, EASE, iALS.

All models expose `fit(X)` with X = binary user x item CSR (float32) and `score(X_rows, user_idx)` returning a dense
(n_rows x n_items) float32 score block. `topk(model, X, users, k)` handles batching + seen-item filtering.
"""
import numpy as np
import scipy.sparse as sp

from .data import N_USERS, N_ITEMS


def to_csr(df, n_users=N_USERS, n_items=N_ITEMS) -> sp.csr_matrix:
    X = sp.csr_matrix((np.ones(len(df), dtype=np.float32), (df.user_id.to_numpy(), df.item_id.to_numpy())),
                      shape=(n_users, n_items))
    X.sum_duplicates()
    X.data[:] = 1.0
    return X


def _topk_sparse_cols(W: np.ndarray, k: int) -> sp.csr_matrix:
    """Keep the k largest entries in every column of dense W (item_from x item_to). Returns CSR (dense if k is None)."""
    n = W.shape[0]
    if k is None or k >= n:
        return W
    idx = np.argpartition(-W, k, axis=0)[:k]               # (k, n) row indices per column
    cols = np.broadcast_to(np.arange(n), idx.shape)
    vals = W[idx, cols]
    M = sp.csr_matrix((vals.ravel(), (idx.ravel(), cols.ravel())), shape=W.shape, dtype=np.float32)
    M.eliminate_zeros()
    return M


def spd_inv(G: np.ndarray) -> np.ndarray:
    """Inverse of a symmetric positive-definite matrix via LAPACK potrf+potri (~7x faster than np.linalg.inv here)."""
    from scipy.linalg import lapack
    potrf, potri = (lapack.spotrf, lapack.spotri) if G.dtype == np.float32 else (lapack.dpotrf, lapack.dpotri)
    L, info = potrf(G, lower=False, overwrite_a=True, clean=False)
    assert info == 0, f"potrf failed ({info})"
    P, info = potri(L, lower=False, overwrite_c=True)
    assert info == 0, f"potri failed ({info})"
    n, b = P.shape[0], 2048
    for s in range(b, n, b):  # potri fills only the upper triangle; mirror it blockwise (low memory)
        P[s:s + b, :s] = P[:s, s:s + b].T
    for s in range(0, n, b):  # diagonal blocks
        blk = P[s:s + b, s:s + b]
        il = np.tril_indices_from(blk, -1)
        blk[il] = blk.T[il]
    return P


class ItemKNN:
    """Item-based CF, cosine similarity with optional shrink, top-k neighbours per item."""

    def __init__(self, k=None, shrink=0.0):  # k=None: keep all neighbours
        self.k, self.shrink = k, shrink

    def fit(self, X):
        C = (X.T @ X).toarray().astype(np.float32)
        n = np.sqrt(np.diag(C)).astype(np.float32)
        np.fill_diagonal(C, 0.0)
        C /= (np.outer(n, n) + self.shrink + 1e-8)
        self.W = _topk_sparse_cols(C, self.k)
        return self

    def score(self, Xb, users=None):
        R = Xb @ self.W
        return R.toarray() if sp.issparse(R) else np.asarray(R)


class RP3beta:
    """RP3beta (Paudel et al. 2017): W = (P_iu^a P_ui^a) / pop_j^beta, top-k per target column."""

    def __init__(self, alpha=1.0, beta=0.5, k=None):
        self.alpha, self.beta, self.k = alpha, beta, k

    def fit(self, X):
        Pui = sp.diags(1.0 / np.maximum(np.asarray(X.sum(1)).ravel(), 1)) @ X
        Piu = sp.diags(1.0 / np.maximum(np.asarray(X.sum(0)).ravel(), 1)) @ X.T.tocsr()
        Pui = Pui.tocsr(); Piu = Piu.tocsr()
        Pui.data **= self.alpha; Piu.data **= self.alpha
        W = (Piu @ Pui).toarray().astype(np.float32)
        pop = np.asarray(X.sum(0)).ravel().astype(np.float32)
        W /= np.power(np.maximum(pop, 1), self.beta)[None, :]
        np.fill_diagonal(W, 0.0)
        self.W = _topk_sparse_cols(W, self.k)
        return self

    def score(self, Xb, users=None):
        R = Xb @ self.W
        return R.toarray() if sp.issparse(R) else np.asarray(R)


class EASE:
    """EASE (Steck 2019), closed form, float32. B = I - P/diag(P), P = (X^T X + lambda I)^-1."""

    def __init__(self, lam=500.0):
        self.lam = lam

    def fit(self, X, G=None):
        G = (X.T @ X).toarray().astype(np.float32) if G is None else G.copy()
        G[np.diag_indices_from(G)] += self.lam
        P = spd_inv(G)
        del G
        B = P / (-np.diag(P))[None, :]
        np.fill_diagonal(B, 0.0)
        self.B = B.astype(np.float32)
        return self

    def score(self, Xb, users=None):
        return np.asarray(Xb @ self.B)


class IALS:
    """iALS via the `implicit` library (CPU). confidence = 1 + alpha * x."""

    def __init__(self, factors=128, reg=0.01, alpha=10.0, iters=15, seed=42):
        self.kw = dict(factors=factors, regularization=reg, alpha=alpha, iterations=iters, random_state=seed)

    def fit(self, X):
        from implicit.cpu.als import AlternatingLeastSquares
        self.m = AlternatingLeastSquares(**self.kw, calculate_training_loss=False)
        self.m.fit(X.tocsr(), show_progress=False)
        self.U = np.asarray(self.m.user_factors, dtype=np.float32)
        self.V = np.asarray(self.m.item_factors, dtype=np.float32)
        return self

    def score(self, Xb, users):
        return self.U[users] @ self.V.T


def topk(model, X, users, k=200, batch=2048) -> dict:
    """Ranked top-k unseen items per user. X: fit matrix (seen filter + model input)."""
    users = np.asarray(list(users))
    out = {}
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        Xb = X[ub]
        S = model.score(Xb, ub).astype(np.float32, copy=False)
        r, c = Xb.nonzero()
        S[r, c] = -np.inf
        part = np.argpartition(-S, k, axis=1)[:, :k]
        ps = np.take_along_axis(S, part, 1)
        order = np.argsort(-ps, axis=1, kind="stable")
        top = np.take_along_axis(part, order, 1)
        for u, row in zip(ub, top):
            out[int(u)] = row.tolist()
    return out


def topk_array(model, X, users, k=200, batch=2048) -> np.ndarray:
    """Like `topk` but returns an int32 array (len(users) x k), ranked, seen items excluded."""
    users = np.asarray(users)
    out = np.empty((len(users), k), dtype=np.int32)
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        Xb = X[ub]
        S = model.score(Xb, ub).astype(np.float32, copy=False)
        r, c = Xb.nonzero()
        S[r, c] = -np.inf
        part = np.argpartition(-S, k, axis=1)[:, :k]
        ordr = np.argsort(-np.take_along_axis(S, part, 1), axis=1, kind="stable")
        out[s:s + len(ub)] = np.take_along_axis(part, ordr, 1)
    return out
