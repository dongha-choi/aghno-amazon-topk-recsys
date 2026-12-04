"""E029: GPU neural listwise ranker on the same candidate store / 55 features as the LightGBM ranker.

Different model family from the GBDT (for ensembling): a feature MLP plus learned item embeddings and a user
history embedding (mean of the user's hist item embeddings) with an explicit user x item product.
  input   55 features -> per-feature rank-gauss (quantiles fitted on training rows) + NaN indicators
          item id embedding e_i (64), user vector e_u = mean_{j in hist_u} e_j (same table)
  score   MLP([h(feat), e_i, e_u * e_i, <e_u, e_i>])
  loss    per user softmax cross-entropy over its candidate rows (positives averaged), i.e. ListNet-style top-1
Training rows: all positives + `neg` sampled negatives per training user. Epochs are chosen on inner-val users
(R@20 on all their candidates). Everything is computed from the store (hist-only features) and the hist pairs.
"""
import time
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from . import rerank_v6 as R6, ranker as RK
from .data import N_ITEMS

log = RK.log if hasattr(RK, "log") else print
DEV = "cuda" if torch.cuda.is_available() else "cpu"
POS_WEIGHT = False   # E031 metric alignment switch (see listwise_loss)


# ---------------------------------------------------------------- data
def load_rows(ms, mask, feats, users, chunk=3000, neg=None, seed=0):
    """Active candidate rows of `users` sorted by user: (user, item, label, F float32). neg: keep all positives +
    `neg` random negatives per user (users without a positive dropped)."""
    rng = np.random.default_rng(seed)
    U, I, Y, X = [], [], [], []
    for s in range(0, len(users), chunk):
        r = ms.rows_of(users[s:s + chunk]); r = r[mask[r]]
        F = R6.frame(ms, feats, r)
        if neg is not None:
            assert ms.label is not None
            uu = np.asarray(ms.user_id[r]); y = np.asarray(ms.label[r]) > 0
            key = rng.random(len(r)); key[y] = -1.0
            o = np.lexsort((key, uu)); uo = uu[o]
            first = np.r_[0, np.flatnonzero(uo[1:] != uo[:-1]) + 1]
            rank = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
            haspos = pd.Series(y).groupby(uu).transform("any").to_numpy()
            npos = pd.Series(y.astype(int)).groupby(uu).transform("sum").to_numpy()
            keep_o = (rank < npos[o] + neg) & haspos[o]
            sel = np.sort(o[keep_o]); r = r[sel]; F = F.iloc[sel].reset_index(drop=True)
        X.append(F.to_numpy(np.float32)); U.append(np.asarray(ms.user_id[r], np.int64))
        I.append(np.asarray(ms.item_id[r], np.int64)); Y.append(np.zeros(len(r), np.float32) if ms.label is None else np.asarray(ms.label[r], np.float32))
        del F; gc.collect()
    return np.concatenate(U), np.concatenate(I), np.concatenate(Y), np.concatenate(X)


class Prep:
    """Rank-gauss per feature (interpolated quantiles) + NaN indicators for features that have NaNs."""

    def __init__(self, X, n_q=512, sample=2_000_000, seed=0):
        rng = np.random.default_rng(seed)
        S = X[rng.choice(len(X), min(sample, len(X)), replace=False)]
        self.q = []
        for j in range(X.shape[1]):
            v = S[:, j]; v = v[np.isfinite(v)]
            qs = np.unique(np.quantile(v, np.linspace(0, 1, n_q))) if len(v) else np.array([0.0])
            self.q.append(qs)
        self.nan_cols = [j for j in range(X.shape[1]) if np.isnan(S[:, j]).any()]

    def __call__(self, X, dtype=np.float32):
        out = np.zeros((len(X), X.shape[1] + len(self.nan_cols)), dtype)
        for j, qs in enumerate(self.q):
            v = X[:, j]
            if len(qs) < 2:
                continue
            u = np.interp(v, qs, np.linspace(0, 1, len(qs)))
            u = np.clip(u, 1e-3, 1 - 1e-3)
            z = np.sqrt(2) * torch.erfinv(torch.from_numpy(2 * u - 1)).numpy()
            z[~np.isfinite(v)] = 0.0
            out[:, j] = z
        for k, j in enumerate(self.nan_cols):
            out[:, X.shape[1] + k] = np.isnan(X[:, j])
        return out


def hist_lists(hist, users):
    """Padded hist item lists (index N_ITEMS = pad) for user ids 0..max(users)."""
    g = hist.groupby("user_id").item_id.apply(np.array)
    n = int(max(users.max(), g.index.max())) + 1
    L = max(len(v) for v in g)
    H = np.full((n, L), N_ITEMS, np.int64)
    for u, v in g.items():
        H[u, :len(v)] = v
    return H


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, n_in, d_emb=64, hidden=512, drop=0.2, emb_drop=0.0):
        super().__init__()
        self.d_emb, self.emb_drop = d_emb, nn.Dropout(emb_drop)
        self.emb = nn.Embedding(N_ITEMS + 1, max(d_emb, 1), padding_idx=N_ITEMS)
        nn.init.normal_(self.emb.weight, std=0.02)
        with torch.no_grad():
            self.emb.weight[N_ITEMS].zero_()
        self.f = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(drop))
        self.m = nn.Sequential(nn.Linear(hidden + (2 * d_emb + 1 if d_emb else 0), hidden), nn.LayerNorm(hidden), nn.GELU(),
                               nn.Dropout(drop), nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(drop),
                               nn.Linear(hidden // 2, 1))

    def user_vec(self, H):
        e = self.emb(H)                      # (U, L, d)
        n = (H != N_ITEMS).sum(1, keepdim=True).clamp(min=1)
        return e.sum(1) / n

    def forward(self, x, items, uvec):
        if not self.d_emb:
            return self.m(self.f(x)).squeeze(1)
        ei = self.emb_drop(self.emb(items))
        p = uvec * ei
        return self.m(torch.cat([self.f(x), ei, p, p.sum(1, keepdim=True)], 1)).squeeze(1)


# ---------------------------------------------------------------- training
def _groups(u):
    """start/end index per user of a user-sorted array."""
    b = np.flatnonzero(np.r_[True, u[1:] != u[:-1], True])
    return b[:-1], b[1:]


def listwise_loss(s, y, seg, n_seg):
    """mean over users of -(1/|P|) sum_{p in P} log softmax(s)_p ; seg = user index per row (0..n_seg-1)."""
    m = torch.full((n_seg,), -1e30, device=s.device).scatter_reduce(0, seg, s, "amax")
    e = torch.exp(s - m[seg])
    lse = torch.log(torch.zeros(n_seg, device=s.device).index_add_(0, seg, e)) + m
    npos = torch.zeros(n_seg, device=s.device).index_add_(0, seg, y)
    lp = torch.zeros(n_seg, device=s.device).index_add_(0, seg, y * (s - lse[seg]))
    ok = npos > 0
    if POS_WEIGHT:   # E031: every positive weighted equally (micro Recall@20), not every user
        return -(lp[ok].sum() / npos[ok].sum())
    return -(lp[ok] / npos[ok]).mean()


def score(net, X, I, U, H, batch=200_000):
    net.eval(); out = np.empty(len(X), np.float32)
    with torch.no_grad():
        for s in range(0, len(X), batch):
            x = torch.from_numpy(X[s:s + batch]).to(DEV).float(); it = torch.from_numpy(I[s:s + batch]).to(DEV)
            uu = U[s:s + batch]; uq, inv = np.unique(uu, return_inverse=True)
            uv = net.user_vec(torch.from_numpy(H[uq]).to(DEV))[torch.from_numpy(inv).to(DEV)]
            out[s:s + batch] = net(x, it, uv).float().cpu().numpy()
    return out


def r20(U, I, S, gt, users):
    h, d = RK.hits(RK.top20(U, I, S), gt, users)
    return h.sum() / d.sum()


def train(Xtr, Itr, Utr, Ytr, Xiv, Iiv, Uiv, gt, iv_users, H, seed=0, epochs=12, users_per_batch=128, lr=1e-3,
          wd=1e-5, d_emb=64, hidden=512, drop=0.2, emb_lr_mult=1.0, emb_wd=0.0, emb_drop=0.0):
    """Rows must be sorted by user. Returns (best state, best epoch, curve)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(Xtr.shape[1], d_emb, hidden, drop, emb_drop).to(DEV)
    emb_p = [net.emb.weight]; rest = [p for n, p in net.named_parameters() if n != "emb.weight"]
    opt = torch.optim.AdamW([dict(params=rest), dict(params=emb_p, lr=lr * emb_lr_mult, weight_decay=emb_wd)],
                            lr=lr, weight_decay=wd)
    st, en = _groups(Utr)
    nb = int(np.ceil(len(st) / users_per_batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr * emb_lr_mult], total_steps=epochs * nb,
                                                pct_start=0.1)
    Xg, Ig, Yg = torch.from_numpy(Xtr).to(DEV), torch.from_numpy(Itr).to(DEV), torch.from_numpy(Ytr).to(DEV)
    # Utr may hold query ids (user + k * N_USERS for multi-store training); H is indexed by Utr % len(H)
    Hg = torch.from_numpy(H).to(DEV)
    curve, best, best_state = [], -1, None
    for ep in range(epochs):
        net.train(); t = time.time(); tot = 0.0
        perm = rng.permutation(len(st))
        for b in range(nb):
            gi = perm[b * users_per_batch:(b + 1) * users_per_batch]
            idx = np.concatenate([np.arange(st[g], en[g]) for g in gi])
            seg = np.repeat(np.arange(len(gi)), en[gi] - st[gi])
            it = torch.from_numpy(idx).to(DEV)
            uv = net.user_vec(Hg[torch.from_numpy(Utr[st[gi]] % len(H)).to(DEV)])[torch.from_numpy(seg).to(DEV)]
            s = net(Xg[it].float(), Ig[it], uv)
            loss = listwise_loss(s, Yg[it], torch.from_numpy(seg).to(DEV), len(gi))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        r = r20(Uiv, Iiv, score(net, Xiv, Iiv, Uiv, H), gt, iv_users)
        curve.append(r)
        log(f"    ep {ep + 1}: loss {tot / nb:.4f} inner-val R@20 {r:.5f} ({time.time() - t:.0f}s)")
        if r > best:
            best, best_ep = r, ep + 1
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    del Xg, Ig, Yg, Hg; torch.cuda.empty_cache()
    return net, best_ep, curve
