"""E034: LightGCN on a graph with user-item edges (hist) AND file-order user-user edges (Ordering Artifact), GPU.

graph    nodes = users + items. user-item edges from hist (weight 1). user-user edges between users within +-K
         positions in the train_reviews.jsonl user order, weight alpha / d (alpha = 0 -> plain LightGCN = artifact off).
         A_hat = D^-1/2 A D^-1/2 (symmetric).
model    E0 (d) -> L propagation layers -> mean of layers; score(u, i) = <e_u, e_i>
loss     BPR on hist user-item pairs with uniform negatives + L2 on E0 of the batch.
No label is used anywhere: everything is built from `hist` (the store's fit) and the file order, so the scores are
valid features for that store (same leakage status as the iALS / smoothed-CF features).
"""
import time
import numpy as np
import scipy.sparse as sp
import torch

from .data import N_USERS, N_ITEMS
from .artifact import file_user_order

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def build_adj(hist, alpha=0.5, K=5):
    u = hist.user_id.to_numpy(); i = hist.item_id.to_numpy() + N_USERS
    rows = [u, i]; cols = [i, u]; vals = [np.ones(len(u), np.float32)] * 2
    if alpha > 0:
        order = file_user_order()
        for d in range(1, K + 1):
            a, b = order[:-d], order[d:]
            w = np.full(len(a), alpha / d, np.float32)
            rows += [a, b]; cols += [b, a]; vals += [w, w]
    n = N_USERS + N_ITEMS
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    A.sum_duplicates()
    deg = np.asarray(A.sum(1)).ravel()
    dinv = np.where(deg > 0, 1 / np.sqrt(deg), 0).astype(np.float32)
    A = sp.diags(dinv) @ A @ sp.diags(dinv)
    A = A.tocoo()
    idx = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(A.data, dtype=torch.float32), (n, n)).coalesce().to(DEV)


class LightGCN(torch.nn.Module):
    def __init__(self, A, d=128, layers=3):
        super().__init__()
        self.A, self.layers = A, layers
        self.E = torch.nn.Parameter(torch.randn(N_USERS + N_ITEMS, d) * 0.1)

    def propagate(self):
        h = self.E; out = [h]
        for _ in range(self.layers):
            h = torch.sparse.mm(self.A, h); out.append(h)
        return torch.stack(out).mean(0)


def train(hist, alpha=0.5, K=5, d=128, layers=3, epochs=40, batch=8192, lr=2e-3, reg=1e-4, seed=0, log=print):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    A = build_adj(hist, alpha, K)
    m = LightGCN(A, d, layers).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    u = hist.user_id.to_numpy(); i = hist.item_id.to_numpy()
    seen = set((u.astype(np.int64) * N_ITEMS + i).tolist())
    n = len(u)
    for ep in range(epochs):
        t = time.time(); perm = rng.permutation(n); tot = 0.0
        for s in range(0, n, batch):
            b = perm[s:s + batch]
            uu = torch.tensor(u[b], device=DEV); ip = torch.tensor(i[b], device=DEV)
            ineg = torch.tensor(rng.integers(0, N_ITEMS, len(b)), device=DEV)
            Z = m.propagate()
            eu, ep_, en = Z[uu], Z[N_USERS + ip], Z[N_USERS + ineg]
            x = (eu * ep_).sum(1) - (eu * en).sum(1)
            e0 = m.E
            l2 = (e0[uu].pow(2).sum() + e0[N_USERS + ip].pow(2).sum() + e0[N_USERS + ineg].pow(2).sum()) / len(b)
            loss = -torch.nn.functional.logsigmoid(x).mean() + reg * l2
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        if ep % 5 == 4 or ep == epochs - 1:
            log(f"    gnn ep {ep + 1}: bpr {tot / n:.4f} ({time.time() - t:.1f}s)")
    with torch.no_grad():
        Z = m.propagate()
    return Z[:N_USERS].cpu().numpy(), Z[N_USERS:].cpu().numpy()


def pair_scores(U, V, uu, ii, chunk=2_000_000):
    out = np.empty(len(uu), np.float32)
    for s in range(0, len(uu), chunk):
        out[s:s + chunk] = (U[uu[s:s + chunk]] * V[ii[s:s + chunk]]).sum(1)
    return out


def topk_recall(U, V, hist, val, k=20):
    """standalone micro R@k with seen items removed (quick diagnostic)."""
    import pandas as pd
    gt = val.groupby("user_id").item_id.apply(set)
    H = hist.groupby("user_id").item_id.apply(np.array)
    Ut = torch.tensor(U, device=DEV); Vt = torch.tensor(V, device=DEV)
    users = gt.index.to_numpy(); hits = 0; den = 0
    for s in range(0, len(users), 4096):
        ub = users[s:s + 4096]
        S = Ut[torch.tensor(ub, device=DEV)] @ Vt.T
        for r, x in enumerate(ub):
            if x in H.index:
                S[r, torch.tensor(H[x], device=DEV)] = -1e9
        top = torch.topk(S, k, 1).indices.cpu().numpy()
        for r, x in enumerate(ub):
            g = gt[x]; hits += len(g & set(top[r].tolist())); den += min(len(g), k)
    return hits / den
