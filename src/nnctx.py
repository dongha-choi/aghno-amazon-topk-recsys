"""E032: listwise CONTEXT ranker -- each user's whole candidate set is one sequence; candidates attend to each other.

row encoder  MLP(58 -> d) on the rank-gauss features (nnrank.Prep)
context      2 Transformer encoder layers (d, 4 heads, no positional encoding: the set is unordered) with a key
             padding mask, residual to the row encoding
score        Linear(d -> 1); loss = per-user softmax cross-entropy over ALL its candidates (nnrank.listwise_loss)
Training uses every candidate of a user (the same set it is scored on), so the context is identical in training
and scoring. Users are batched with padding to the longest set in the batch.
"""
import time
import numpy as np
import torch
import torch.nn as nn

from . import nnrank as NN

DEV = NN.DEV


class CtxNet(nn.Module):
    def __init__(self, n_in, d=192, heads=4, layers=2, drop=0.1):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=drop, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.ctx = nn.TransformerEncoder(layer, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, x, pad):
        h = self.enc(x)
        h = h + self.ctx(h, src_key_padding_mask=pad)
        return self.out(h).squeeze(-1)


def _groups(u):
    b = np.flatnonzero(np.r_[True, u[1:] != u[:-1], True])
    return b[:-1], b[1:]


def _batch(X, st, en, gi, Y=None):
    L = int((en[gi] - st[gi]).max())
    B = len(gi)
    xb = np.zeros((B, L, X.shape[1]), np.float32); pad = np.ones((B, L), bool)
    yb = np.zeros((B, L), np.float32) if Y is not None else None
    for k, g in enumerate(gi):
        n = en[g] - st[g]
        xb[k, :n] = X[st[g]:en[g]]; pad[k, :n] = False
        if Y is not None:
            yb[k, :n] = Y[st[g]:en[g]]
    return xb, pad, yb


def score(net, X, U, users_per_batch=64):
    net.eval(); out = np.empty(len(X), np.float32)
    st, en = _groups(U)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in range(0, len(st), users_per_batch):
            gi = np.arange(b, min(b + users_per_batch, len(st)))
            xb, pad, _ = _batch(X, st, en, gi)
            s = net(torch.from_numpy(xb).to(DEV), torch.from_numpy(pad).to(DEV)).float().cpu().numpy()
            for k, g in enumerate(gi):
                out[st[g]:en[g]] = s[k, :en[g] - st[g]]
    return out


def masked_loss(s, y, pad):
    s = s.masked_fill(pad, -1e9)
    lsm = torch.log_softmax(s, 1)
    npos = y.sum(1)
    lp = (y * lsm).sum(1)
    ok = npos > 0
    if NN.POS_WEIGHT:
        return -(lp[ok].sum() / npos[ok].sum())
    return -(lp[ok] / npos[ok]).mean()


def train(Xtr, Utr, Ytr, Xiv, Iiv, Uiv, gt, iv_users, seed=0, epochs=8, users_per_batch=32, lr=5e-4, wd=1e-4,
          d=192, layers=2, drop=0.1, log=print):
    """Rows sorted by user (all candidates of each user). Epoch chosen on inner-val R@20."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = CtxNet(Xtr.shape[1], d, 4, layers, drop).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    st, en = _groups(Utr)
    haspos = np.array([Ytr[a:b].sum() > 0 for a, b in zip(st, en)])
    keep = np.flatnonzero(haspos)
    nb = int(np.ceil(len(keep) / users_per_batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * nb, pct_start=0.1)
    best, best_state, curve, best_ep = -1, None, [], 0
    for ep in range(epochs):
        net.train(); t = time.time(); tot = 0.0
        perm = rng.permutation(keep)
        for b in range(nb):
            gi = perm[b * users_per_batch:(b + 1) * users_per_batch]
            xb, pad, yb = _batch(Xtr, st, en, gi, Ytr)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = net(torch.from_numpy(xb).to(DEV), torch.from_numpy(pad).to(DEV))
            loss = masked_loss(s.float(), torch.from_numpy(yb).to(DEV), torch.from_numpy(pad).to(DEV))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); tot += loss.item()
        r = NN.r20(Uiv, Iiv, score(net, Xiv, Uiv), gt, iv_users)
        curve.append(r)
        log(f"    ctx ep {ep + 1}: loss {tot / nb:.4f} inner-val R@20 {r:.5f} ({time.time() - t:.0f}s)")
        if r > best:
            best, best_ep = r, ep + 1
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, best_ep, curve
