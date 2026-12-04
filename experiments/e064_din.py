"""E064: target-aware attention (DIN) NN ranker over the user's history, with FROZEN item content/CF vectors.

Concept: Hybrid (feature MLP as E029 + content (bge text, CLIP image) + CF (the store's own iALS item factors)).
artifact: the 55(+12 sim) row features keep the artifact columns (switch: none here; FEATS as e030).
Why: E029 learned item-ID embeddings memorised the training users' answers (overfit after 1 epoch). Here item vectors are
frozen [bge 768 | clip 512 | iALS 512] (each block L2-normalised); only a projection (1792 -> d) and the attention are
learned, so the model learns HOW to compare a candidate with each history item (which history items matter for this
candidate) instead of memorising items. E063 showed similarity-distribution summaries carry a small consistent signal.
Score = MLP([h(features), pooled, pooled * p_i, max_j <p_i, p_hj>, mean_j <p_i, p_hj>]),
pooled = sum_j softmax_j(q(p_i) . k(p_hj)) v(p_hj). Loss/training/selection = E029 NN (listwise, inner-val epochs).
Leak: every store uses its OWN history (split fit / nested 80% hist) and its own iALS factors (fitted on that history);
eval half rows are never trained on (cross-fit halves as e030).
  python experiments/e064_din.py --split 101 --rep 1 [--sim] [--n-models 3]
"""
import sys, json, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import e030_eval as E
from src import nnrank as NN, ranker as RK, rerank_v8 as R8
from src.data import PROC, N_USERS, N_ITEMS

DEV = "cuda"
LCAP = 32
ARCH = "din"      # E067: "din2" = per-block projections, one attention head per block, per-block dot summaries
REV = False       # E077: add the review-text block (cache/rev256_<tag>.npy, e077_revvec.py)
SPEC = False      # E067: add the spectral CF block (cache/spec256_<tag>.npy, e067_specvec.py)
TIME = False      # E082: time-aware attention (item monthly review distribution block + history event-time embedding
                  #       + candidate density at each history event as attention bias / summaries)
T0_MS = 1325376000000   # 2012-01-01 UTC; earlier events go to bin 0 (0.1% of rows)
MONTH_MS = 30.44 * 86400000
NBIN = 138              # 2012-01 .. 2023-06
TBG = None        # E082: (n_users_all, LCAP) event-time bins aligned with Hall (pad = NBIN)
DT = None         # E082: (n_tab + 1, NBIN + 1) log1p(share * NBIN) of each item's review-time distribution (pad row / col 0)
CONS = 0          # E083: item-side consumer attention, W nearest consumers of the candidate on each side in file order
CK = CU = UT = POSG = None   # E083: sorted (store item * N_USERS + file pos) keys, their consumer users, user table, file pos
KP = False        # E088: kernel pooling (K-NRM) of raw per-block candidate-history cosines -> soft histogram features
TRAW = None       # E088: raw frozen table (n_tab + 1, sum(BLOCKS)) on GPU (pad row last)
KMU = [1.0, 0.9, 0.7, 0.5, 0.3, 0.1, -0.1, -0.3, -0.5, -0.7, -0.9]


def set_traw(T):
    global TRAW
    if KP:
        TRAW = torch.cat([T, torch.zeros(1, T.shape[1], device=T.device, dtype=T.dtype)])


PAIR = False      # E113: pairwise cEASE B[h, i] (ce3, e108_feats.make_B) as attention bias + summaries
BT = None         # E113: (n_store, N_ITEMS, N_ITEMS) half on GPU


def set_pair(hists):
    """E113: ce3 item-item matrix of each store's OWN history (same B as the c3_* row features)."""
    global BT
    from e106_feats import C3
    from e108_feats import make_B
    from src.rerank_v4 import review_sim
    from src import cf
    ce = C3(); out = []
    for h in hists:
        X = cf.to_csr(h).astype(np.float32); X.data[:] = 1
        out.append(torch.asinh(make_B(ce, X, ce.time_gram(h).cpu(), review_sim(h)) * 100).to(torch.bfloat16).cpu()); torch.cuda.empty_cache()
    del ce
    BT = torch.empty((len(out), N_ITEMS, N_ITEMS), dtype=torch.bfloat16, device=DEV)
    for k in range(len(out)): BT[k] = out[k].to(DEV); out[k] = None
    log(f"  pair tables {tuple(BT.shape)}")


HSA = False       # E087: one transformer layer of self-attention over the history tokens before the target attention
DROP = ()         # E081: ablation, zero these blocks of the frozen item table ("bge", "clip", "ials")
BLOCKS = [768, 512, 512]
log = E.log


def item_table(ials_tag):
    blocks = []
    for nm in ("bge", "clip"):
        X = np.load(PROC / "emb" / f"{nm}.npy").astype(np.float32); blocks.append(X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9))
    V = np.load(PROC / "cache" / f"ials_512_600_100_30_{ials_tag}.npz")["V"].astype(np.float32)
    blocks.append(V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9))
    for j, nm in enumerate(("bge", "clip", "ials")):
        if nm in DROP:
            blocks[j] = np.zeros_like(blocks[j])
    if SPEC:
        V = np.load(PROC / "cache" / f"spec256_{ials_tag}.npy").astype(np.float32)
        blocks.append(V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9))
    if REV:
        V = np.load(PROC / "cache" / f"rev256_{ials_tag}.npy").astype(np.float32)
        blocks.append(V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9))
    return np.concatenate(blocks, 1)


def tbin(ts):
    return np.clip(((np.asarray(ts) - T0_MS) // MONTH_MS).astype(np.int64), 0, NBIN - 1)


def hist_tmatrix(hist, offset, seed=0):
    """E082: hist_matrix plus the aligned event-time bins (same random subset; pad = NBIN)."""
    rng = np.random.default_rng(seed)
    H = np.full((N_USERS, LCAP), -1, np.int64); TB = np.full((N_USERS, LCAP), NBIN, np.int64)
    hb = hist.assign(b=tbin(hist.timestamp))
    for u, g in hb.groupby("user_id"):
        v, b = g.item_id.to_numpy(), g.b.to_numpy()
        if len(v) > LCAP:
            k = rng.choice(len(v), LCAP, replace=False); v, b = v[k], b[k]
        H[u, :len(v)] = v + offset; TB[u, :len(v)] = b
    return H, TB


def time_table(hist, sigma=1.5):
    """E082: per-item monthly review-time share from the store's OWN history (Gaussian-smoothed over months).
    returns (block, dens): block = sqrt(share) (unit L2 per item with interactions), dens = log1p(share * NBIN)."""
    C = np.zeros((N_ITEMS, NBIN), np.float64)
    np.add.at(C, (hist.item_id.to_numpy(), tbin(hist.timestamp)), 1.0)
    r = np.arange(-6, 7); k = np.exp(-0.5 * (r / sigma) ** 2); k /= k.sum()
    Cs = np.zeros_like(C)
    for o, w in zip(r, k):
        src = slice(max(0, -o), NBIN - max(0, o)); dst = slice(max(0, o), NBIN - max(0, -o))
        Cs[:, dst] += w * C[:, src]
    share = Cs / np.maximum(Cs.sum(1, keepdims=True), 1e-12)
    return np.sqrt(share).astype(np.float32), np.log1p(share * NBIN).astype(np.float32)


def set_time(hists, Hs_shape_users=None):
    """E082: build TBG (aligned with Hall) and DT (aligned with T) from the per-store histories list."""
    global TBG, DT
    tbs, dts = [], []
    for k, h in enumerate(hists):
        _, tb = hist_tmatrix(h, k * N_ITEMS); tbs.append(tb)
        dts.append(time_table(h)[1])
    D = np.concatenate(dts + [np.zeros((1, NBIN), np.float32)], 0)
    D = np.concatenate([D, np.zeros((len(D), 1), np.float32)], 1)
    TBG = torch.tensor(np.concatenate(tbs, 0), device=DEV); DT = torch.tensor(D, device=DEV, dtype=torch.bfloat16)


def set_cons(hists, tags):
    """E083: per-store consumer index from each store's OWN history (no holdout rows) + frozen iALS user vectors."""
    global CK, CU, UT, POSG
    from src.artifact import file_user_order
    order = file_user_order(); pos = np.empty(N_USERS, np.int64); pos[order] = np.arange(N_USERS)
    keys, cus, uts = [], [], []
    for k, (h, tg) in enumerate(zip(hists, tags)):
        it = h.item_id.to_numpy().astype(np.int64) + k * N_ITEMS; us = h.user_id.to_numpy().astype(np.int64)
        keys.append(it * N_USERS + pos[us]); cus.append(us + k * N_USERS)
        U = np.load(PROC / "cache" / f"ials_512_600_100_30_{tg}.npz")["U"].astype(np.float32)
        U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
        U = U @ np.linalg.svd(U, full_matrices=False)[2][:64].T   # frozen 64-d (per-batch table projection stays cheap)
        uts.append(U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9))
    key = np.concatenate(keys); o = np.argsort(key, kind="stable")
    CK = torch.tensor(key[o], device=DEV); CU = torch.tensor(np.concatenate(cus)[o], device=DEV)
    UT = torch.tensor(np.concatenate(uts + [np.zeros((1, uts[0].shape[1]), np.float32)]), device=DEV, dtype=torch.bfloat16)
    POSG = torch.tensor(pos, device=DEV)


def hist_matrix(hist, offset, seed=0):
    """(N_USERS, LCAP) item indices (+offset), pad = -1; random LCAP subset for longer histories."""
    rng = np.random.default_rng(seed)
    H = np.full((N_USERS, LCAP), -1, np.int64)
    for u, g in hist.groupby("user_id").item_id:
        v = g.to_numpy()
        if len(v) > LCAP:
            v = rng.choice(v, LCAP, replace=False)
        H[u, :len(v)] = v + offset
    return H


def nb_matrix(H, K, LN=64):
    """Neighbour tokens per user: hist rows (H, same store) of file neighbours at offsets -1,+1,-2,+2,...,+-K, non-pad
    compacted to the front, capped at LN; returns (items, |offset|), pad item = -1 / offset 0."""
    from src.artifact import file_user_order
    order = file_user_order(); pos = np.empty(N_USERS, np.int64); pos[order] = np.arange(N_USERS)
    off = H.min() if False else None
    toks, dist = [], []
    for d in range(1, K + 1):
        for sgn in (-1, 1):
            q = pos + sgn * d; ok = (q >= 0) & (q < N_USERS)
            v = order[np.clip(q, 0, N_USERS - 1)]
            t = np.where(ok[:, None], H[v], -1); toks.append(t); dist.append(np.where(t >= 0, d, 0))
    T = np.concatenate(toks, 1); D = np.concatenate(dist, 1)
    o = np.argsort(T < 0, axis=1, kind="stable")[:, :LN]
    return np.take_along_axis(T, o, 1), np.take_along_axis(D, o, 1)


HP = {}   # E078: DIN2 hyper-parameter overrides (lr, d, hidden, drop, wd); empty = defaults
KNN = 0   # E074: + CF-neighbour tokens (top-KNN users by the store's own iALS user cosine), type index nb + 1


def knn_tokens(H, ials_tag, K, LN=64):
    """history tokens (H rows, same store) of each user's K most similar users (iALS user cosine, self excluded)."""
    Uf = torch.tensor(np.load(PROC / "cache" / f"ials_512_600_100_30_{ials_tag}.npz")["U"], device=DEV, dtype=torch.float32)
    Uf = Uf / (Uf.norm(dim=1, keepdim=True) + 1e-9)
    nbr = []
    for s0 in range(0, N_USERS, 4096):
        S = Uf[s0:s0 + 4096] @ Uf.T
        S[torch.arange(len(S)), torch.arange(s0, s0 + len(S))] = -2
        nbr.append(S.topk(K, dim=1).indices.cpu().numpy())
    nbr = np.concatenate(nbr)
    T = H[nbr].reshape(N_USERS, -1)
    o = np.argsort(T < 0, axis=1, kind="stable")[:, :LN]
    return np.take_along_axis(T, o, 1)


def nb_all(H, nb, ials_tag):
    """file-neighbour tokens (+ E074 CF-neighbour tokens when KNN > 0)."""
    n, d = nb_matrix(H, nb)
    if KNN:
        t = knn_tokens(H, ials_tag, KNN)
        n = np.concatenate([n, t], 1); d = np.concatenate([d, np.where(t >= 0, nb + 1, 0)], 1)
    return n, d


class DIN(nn.Module):
    def __init__(self, n_in, d_vec, d=64, hidden=512, drop=0.2, nb=0):
        super().__init__()
        self.nb = nb
        if nb:   # E066: target-aware attention over file-neighbour history items (+ |offset| embedding)
            self.q2 = nn.Linear(d, d); self.k2 = nn.Linear(d, d); self.v2 = nn.Linear(d, d)
            self.demb = nn.Embedding(nb + 1, d)
        self.proj = nn.Linear(d_vec, d, bias=False)
        self.q = nn.Linear(d, d); self.k = nn.Linear(d, d); self.v = nn.Linear(d, d)
        self.f = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(drop))
        self.m = nn.Sequential(nn.Linear(hidden + (2 * d + 2) * (2 if nb else 1), hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
                               nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden // 2, 1))
        self.d = d

    def forward(self, x, PT, items, Hrow, NBrow=None, Drow=None):
        """x (R, n_in); PT projected table (n_tab+1, d) with last row = pad zeros; items (R,); Hrow (R, L) (pad = -1)."""
        pi = PT[items]                                     # R x d
        mask = Hrow < 0
        ph = PT[torch.where(mask, torch.full_like(Hrow, PT.shape[0] - 1), Hrow)]   # R x L x d
        att = (self.q(pi)[:, None] * self.k(ph)).sum(-1) / self.d ** 0.5
        att = att.masked_fill(mask, -1e4).softmax(1)
        pooled = (att[..., None] * self.v(ph)).sum(1)
        dots = (pi[:, None] * ph).sum(-1)
        n = (~mask).sum(1).clamp(min=1)
        mx = dots.masked_fill(mask, -1e4).max(1).values
        mx = torch.where(n > 0, mx, torch.zeros_like(mx)) * ((~mask).any(1))
        mean = dots.masked_fill(mask, 0).sum(1) / n
        feats = [self.f(x), pooled, pooled * pi, mx[:, None], mean[:, None]]
        if self.nb:
            m2 = NBrow < 0
            pn = PT[torch.where(m2, torch.full_like(NBrow, PT.shape[0] - 1), NBrow)] + self.demb(Drow)
            a2 = (self.q2(pi)[:, None] * self.k2(pn)).sum(-1) / self.d ** 0.5
            a2 = a2.masked_fill(m2, -1e4).softmax(1)
            pool2 = (a2[..., None] * self.v2(pn)).sum(1) * (~m2).any(1, keepdim=True)
            d2 = (pi[:, None] * PT[torch.where(m2, torch.full_like(NBrow, PT.shape[0] - 1), NBrow)]).sum(-1)
            n2 = (~m2).sum(1).clamp(min=1)
            mx2 = d2.masked_fill(m2, -1e4).max(1).values * ((~m2).any(1))
            feats += [pool2, pool2 * pi, mx2[:, None], (d2.masked_fill(m2, 0).sum(1) / n2)[:, None]]
        return self.m(torch.cat(feats, 1)).squeeze(1)


class DIN2(nn.Module):
    """E067: block-wise frozen vectors -> per-block projection (d each), multi-head target attention with one head per
    block (q/k/v mix blocks), per-block max/mean projected dot products; history trimmed to the batch's longest."""

    def __init__(self, n_in, blocks, d=64, hidden=512, drop=0.2, nb=0):
        super().__init__()
        self.blocks, self.h, self.d, self.nb = blocks, len(blocks), d, nb
        D = d * self.h
        if nb:   # E071: per-block target attention over file-neighbour history items (+ |offset| embedding)
            self.q2 = nn.Linear(D, D); self.k2 = nn.Linear(D, D); self.v2 = nn.Linear(D, D)
            self.demb = nn.Embedding(nb + 1 + (1 if KNN else 0), D); nn.init.zeros_(self.demb.weight)
        self.projs = nn.ModuleList(nn.Linear(b, d, bias=False) for b in blocks)
        self.pair = PAIR
        if PAIR:
            self.pw = nn.Parameter(torch.zeros(self.h)); self.pw2 = nn.Parameter(torch.zeros(self.h))
        self.time = TIME
        if TIME:   # E082: history event-time embedding (added to keys/values) + per-head density bias
            self.temb = nn.Embedding(NBIN + 1, D); nn.init.zeros_(self.temb.weight)
            self.tbias = nn.Parameter(torch.zeros(self.h))
        self.q = nn.Linear(D, D); self.k = nn.Linear(D, D); self.v = nn.Linear(D, D)
        self.hsa = (nn.TransformerEncoderLayer(D, self.h, dim_feedforward=2 * D, dropout=drop, batch_first=True, norm_first=True,
                                               activation="gelu") if HSA else None)
        self.cons = CONS
        if CONS:   # E083: target-aware attention over the candidate's file-nearest consumers (user vector + signed log distance)
            self.uproj = nn.Linear(UT.shape[1], D, bias=False)
            self.cq = nn.Linear(D, D); self.cq2 = nn.Linear(D, D, bias=False); self.ck = nn.Linear(D, D); self.cv = nn.Linear(D, D)
            self.cdemb = nn.Embedding(33, D)
            self.register_buffer("woff", torch.arange(-CONS, CONS), persistent=False)
        self.f = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(drop))
        self.kp = KP
        if KP:
            self.register_buffer("kmu", torch.tensor(KMU), persistent=False)
            self.register_buffer("ksig", torch.tensor([1e-3] + [0.1] * (len(KMU) - 1)), persistent=False)
        self.m = nn.Sequential(nn.Linear(hidden + (2 * D + 2 * self.h) * (2 if nb else 1) + (2 if TIME else 0) + ((2 * D + 2) if CONS else 0)
                                         + (2 * 3 * len(KMU) if KP else 0) + ((6 if nb else 3) if PAIR else 0), hidden), nn.LayerNorm(hidden), nn.GELU(),
                               nn.Dropout(drop), nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(drop),
                               nn.Linear(hidden // 2, 1))

    def proj(self, T):
        o, out = 0, []
        for b, p in zip(self.blocks, self.projs):
            out.append(p(T[:, o:o + b])); o += b
        return torch.cat(out, 1)

    def _att(self, Hu, Du, PT, pi, inv, pos, cnt, q, k, v, demb=None, tb=None, items=None, sa=None, pw=None):
        R, h, d = len(pi), self.h, self.d
        L = int((Hu >= 0).sum(1).max().clamp(min=1)); Hu = Hu[:, :L]
        mask = Hu < 0; hi = torch.where(mask, torch.full_like(Hu, PT.shape[0] - 1), Hu)   # G x L
        G, Rm = len(Hu), int(cnt.max())
        tok = PT[hi]
        if demb is not None:
            tok = tok + demb(Du[:, :L])
        extra = []
        if tb is not None:   # E082
            tb = tb[:, :L]; tok = tok + self.temb(tb)
            dens = DT[items[:, None], tb[inv]].float()                       # R x L: candidate's density at each event
            mr = mask[inv]; nr = (~mr).sum(1).clamp(min=1)
            extra = [(dens.masked_fill(mr, -1e4).max(1).values * (~mr).any(1))[:, None], (dens.masked_fill(mr, 0).sum(1) / nr)[:, None]]
            Dp = pi.new_zeros(G, Rm, L); Dp[inv, pos] = dens.to(Dp.dtype)
        if sa is not None:   # E087: history items contextualise each other (users always have >= 1 history token)
            tok = sa(tok, src_key_padding_mask=mask)
        Ku, Vu, Pu = k(tok).view(G, L, h, d), v(tok).view(G, L, h, d), PT[hi].view(G, L, h, d)
        Qp = pi.new_zeros(G, Rm, h, d); Qp[inv, pos] = q(pi).view(R, h, d)
        Pp = pi.new_zeros(G, Rm, h, d); Pp[inv, pos] = pi.view(R, h, d)
        mk = mask[:, None, :, None]
        logit = torch.einsum("grhd,glhd->grlh", Qp, Ku) / d ** 0.5
        if tb is not None:
            logit = logit + Dp[..., None] * self.tbias
        if pw is not None:   # E113: candidate and history share the store index
            ip = items.new_zeros(G, Rm); ip[inv, pos] = items % N_ITEMS
            st_ = items.new_zeros(G); st_[inv] = items // N_ITEMS
            Bp = BT[st_[:, None, None], (hi % N_ITEMS)[:, None, :], ip[:, :, None]].float().masked_fill(mask[:, None, :], 0.0)   # G x Rm x L
            logit = logit + Bp[..., None] * pw
        att = logit.masked_fill(mk, -1e4).softmax(2)
        if pw is not None:
            k2 = Bp.masked_fill(mask[:, None, :], -20.0).topk(min(2, L), 2).values.clamp(min=-5.0)
            extra = extra + [torch.stack([k2[..., 0], k2[..., -1], (att.mean(3) * Bp).sum(2)], -1)[inv, pos]]
        anyh = (~mask).any(1)[:, None, None]
        pooled = (torch.einsum("grlh,glhd->grhd", att, Vu) * anyh[..., None])[inv, pos].reshape(R, h * d)
        dots = torch.einsum("grhd,glhd->grlh", Pp, Pu)
        n = (~mask).sum(1).clamp(min=1)[:, None, None]
        mx = (dots.masked_fill(mk, -1e4).max(2).values * anyh)[inv, pos]
        mean = (dots.masked_fill(mk, 0).sum(2) / n)[inv, pos]
        return [pooled, pooled * pi, mx, mean] + extra

    def _kp(self, Hu, items, inv, pos, cnt):
        """E088: per block (bge, CLIP, iALS) soft histogram of raw cosines between the candidate and each history item."""
        L = int((Hu >= 0).sum(1).max().clamp(min=1)); Hu = Hu[:, :L]
        mask = Hu < 0; hi = torch.where(mask, torch.full_like(Hu, TRAW.shape[0] - 1), Hu)
        G, Rm = len(Hu), int(cnt.max())
        mr = mask[inv]; n = (~mr).sum(1, keepdim=True).clamp(min=1).float()
        out, o = [], 0
        for b in self.blocks[:3]:
            Tb = TRAW[:, o:o + b]; o += b
            Cp = Tb.new_zeros(G, Rm, b); Cp[inv, pos] = Tb[items]
            cos = torch.einsum("grd,gld->grl", Cp, Tb[hi])[inv, pos].float()          # R x L
            k = torch.exp(-(cos[..., None] - self.kmu) ** 2 / (2 * self.ksig ** 2)) * (~mr)[..., None]
            sk = k.sum(1)                                                               # R x K
            out += [torch.log1p(sk), sk / n]
        return out

    def _cons(self, pi, items, uq):
        """E083: tokens = the candidate's consumers (store history) nearest to the target user in file order, W per side."""
        pu = POSG[uq % N_USERS]
        j = torch.searchsorted(CK, items * N_USERS + pu)
        idx = (j[:, None] + self.woff).clamp(0, len(CK) - 1)
        kk = CK[idx]; dist = kk % N_USERS - pu[:, None]
        valid = ((kk // N_USERS) == items[:, None]) & (dist != 0)
        ad = dist.abs().clamp(min=1).float()
        b = (torch.sign(dist) * (1 + torch.floor(torch.log2(ad)))).clamp(-16, 16).long() + 16
        cu = torch.where(valid, CU[idx], torch.full_like(idx, UT.shape[0] - 1))
        # exact rewrite of attention over tok = uproj(u) + cdemb(b): fold ck/cv into the 64-d user space and the 33-bucket
        # table, so no per-token D-dim projection (ck bias is constant per row -> softmax-invariant, dropped)
        uu = UT[cu]; ut = UT[uq]
        utar = self.uproj(ut)
        qv = self.cq(pi) + self.cq2(utar)                                     # R x D
        Wk = self.ck.weight @ self.uproj.weight; Wv = self.cv.weight @ self.uproj.weight   # D x 64
        KB = nn.functional.linear(self.cdemb.weight, self.ck.weight); VB = nn.functional.linear(self.cdemb.weight, self.cv.weight)
        logit = ((qv @ Wk)[:, None] * uu).sum(-1) + torch.gather(qv @ KB.T, 1, b)
        logit = logit / qv.shape[1] ** 0.5
        att = logit.masked_fill(~valid, -1e4).softmax(1)
        anyv = valid.any(1, keepdim=True)
        ab = torch.zeros(len(b), KB.shape[0], device=b.device, dtype=att.dtype).scatter_add_(1, b, att)
        pooled = ((att[..., None] * uu).sum(1) @ Wv.T + ab @ VB + self.cv.bias) * anyv
        nv = valid.sum(1)
        sim = (uu.float() * ut.float()[:, None]).sum(-1).masked_fill(~valid, 0).sum(1) / nv.clamp(min=1)
        return [pooled, pooled * utar, torch.log1p(nv.float())[:, None], sim[:, None]]

    def forward(self, x, PT, items, Hall, uq, NB=None):
        """rows grouped by consecutive query id uq; attention computed per group (history shared by its rows)."""
        R = len(items)
        g, inv, cnt = torch.unique_consecutive(uq, return_inverse=True, return_counts=True)
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(R, device=uq.device) - start[inv]
        pi = PT[items]
        feats = [self.f(x)] + self._att(Hall[g], None, PT, pi, inv, pos, cnt, self.q, self.k, self.v,
                                        tb=TBG[g] if self.time else None, items=items, sa=self.hsa, pw=self.pw if self.pair else None)
        if self.nb:
            feats += self._att(NB[0][g], NB[1][g], PT, pi, inv, pos, cnt, self.q2, self.k2, self.v2, self.demb, items=items, pw=self.pw2 if self.pair else None)
        if self.cons:
            feats += self._cons(pi, items, uq)
        if self.kp:
            feats += self._kp(Hall[g], items, inv, pos, cnt)
        return self.m(torch.cat(feats, 1)).squeeze(1)


def lgb_cols(path):
    """E073: per-user z-score and rank fraction of an out-of-fold LGB score file (computed on the user's full list)."""
    S = pd.read_parquet(path)
    g = S.groupby("user_id").score
    S["lz"] = ((S.score - g.transform("mean")) / (g.transform("std") + 1e-9)).astype(np.float32)
    S["lr"] = (g.rank(ascending=False, method="first") / g.transform("size")).astype(np.float32)
    return S[["user_id", "item_id", "lz", "lr"]]


def add_lgb(X, U, I, L):
    """append [lz, lr] columns for rows (U, I) from L (NaN where missing, e.g. nested-store rows)."""
    K = pd.DataFrame({"user_id": U.astype(np.int64), "item_id": I.astype(np.int64)})
    M = K.merge(L.astype({"user_id": np.int64, "item_id": np.int64}), on=["user_id", "item_id"], how="left")
    return np.concatenate([X, M[["lz", "lr"]].to_numpy(np.float32)], 1)


def project(net, T):
    PT = net.proj(T)
    return torch.cat([PT, torch.zeros(1, PT.shape[1], device=PT.device, dtype=PT.dtype)], 0)


def score(net, T, X, I, Uq, Hall, batch=60_000, NB=None):
    net.eval(); out = np.empty(len(X), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        PT = project(net, T)
        for s in range(0, len(X), batch):
            x = torch.from_numpy(X[s:s + batch]).to(DEV).float(); it = torch.from_numpy(I[s:s + batch]).to(DEV)
            uq = torch.from_numpy(Uq[s:s + batch]).to(DEV)
            if ARCH == "din2":
                out[s:s + batch] = net(x, PT, it, Hall, uq, NB).float().cpu().numpy(); continue
            h = Hall[uq]
            nbk = (NB[0][uq], NB[1][uq]) if NB is not None else (None, None)
            out[s:s + batch] = net(x, PT, it, h, *nbk).float().cpu().numpy()
    return out


def train(Xtr, Itr, Hall, Utr, Ytr, Xiv, Iiv, Uiv, gt, iv_users, T, seed, epochs=10, users_per_batch=128, lr=1e-3,
          NB=None, nb=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    lr = HP.get("lr", lr)
    net = (DIN2(Xtr.shape[1], BLOCKS, d=HP.get("d", 64), hidden=HP.get("hidden", 512), drop=HP.get("drop", 0.2), nb=nb)
           if ARCH == "din2" else DIN(Xtr.shape[1], T.shape[1], nb=nb)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=HP.get("wd", 1e-5))
    st, en = NN._groups(Utr)
    nb = int(np.ceil(len(st) / users_per_batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * nb, pct_start=0.1)
    Xg, Ig, Yg, Ug = (torch.from_numpy(a).to(DEV) if not (PAIR and j == 0) else torch.from_numpy(a) for j, a in enumerate((Xtr, Itr, Ytr, Utr)))   # E113: rows stay in RAM
    best, best_state, best_ep = -1, None, 0
    for ep in range(epochs):
        net.train(); t = time.time(); tot = 0.0
        perm = rng.permutation(len(st))
        for b in range(nb):
            gi = perm[b * users_per_batch:(b + 1) * users_per_batch]
            idx = torch.from_numpy(np.concatenate([np.arange(st[g], en[g]) for g in gi])).to(DEV)
            seg = torch.from_numpy(np.repeat(np.arange(len(gi)), en[gi] - st[gi])).to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PT = project(net, T)
                uq = Ug[idx]
                nbk = (NB[0][uq], NB[1][uq]) if NB is not None else (None, None)
                xb = (Xg[idx.cpu()].to(DEV) if PAIR else Xg[idx]).float()
                s = (net(xb, PT, Ig[idx], Hall, uq, NB) if ARCH == "din2" else
                     net(xb, PT, Ig[idx], Hall[uq], *nbk)).float()
            loss = NN.listwise_loss(s, Yg[idx], seg, len(gi))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        r = NN.r20(Uiv, Iiv % N_ITEMS, score(net, T, Xiv, Iiv, Uiv, Hall, NB=NB), gt, iv_users)
        log(f"    ep {ep + 1}: loss {tot / nb:.4f} inner-val R@20 {r:.5f} ({time.time() - t:.0f}s)")
        if r > best:
            best, best_ep = r, ep + 1
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    del Xg, Ig, Yg, Ug; torch.cuda.empty_cache()
    return net, best_ep


def final(a):
    """Serving: DIN trained on the E029 final NN stores (each with its own hist + iALS), scored on the full store."""
    import importlib.util
    from src.data import load_train
    from src.split import random_split, to_gt
    spec = importlib.util.spec_from_file_location("e037", ROOT / "experiments" / "e037_final.py")
    F37 = importlib.util.module_from_spec(spec); spec.loader.exec_module(F37)
    F37.SIM = a.sim
    if a.no_artifact:
        F37.set_noart()
    F37.CEASE = a.cease; F37.NBT = a.nbt; F37.CE2 = a.ce2
    F37.CF2 = F37.UR = F37.C3F = a.e106; F37.E108F = a.e108; F37.E115F = a.e115
    FEATS = E.FEATS
    t0 = time.time(); train = load_train()
    stores = a.stores.split(",")
    tags = {"s42": "seed42", "s7": "seed7"}
    hists, tabs, H, tgs = [], [], [], []
    for k, name in enumerate(stores + ["full"]):
        if name.startswith("r1"):
            h = random_split(train, 0.1, seed=int(name[1:]))[0]; tg = f"r10seed{name[1:]}"
        elif name in tags:
            h = random_split(train, 0.2, seed=int(name[1:]))[0]; tg = tags[name]
        elif name.startswith("n1"):   # E076: nested 80% store (e030 n<split>[b]) with its own hist + iALS
            h = E.nest_split(int(name[1:4]), name[4:])[1]; tg = f"e030n{name[1:]}"
        else:
            h = train; tg = "full"
        tab = item_table(tg)
        if TIME:
            tab = np.concatenate([tab, time_table(h)[0]], 1)
        hists.append(h)
        tabs.append(tab); H.append(hist_matrix(h, k * N_ITEMS)); tgs.append(tg)
    if TIME:
        set_time(hists)
    if CONS:
        set_cons(hists, tgs)
    if PAIR:
        set_pair(hists)
    del hists
    T = torch.tensor(np.concatenate(tabs, 0), device=DEV, dtype=torch.bfloat16); del tabs
    set_traw(T)
    NB = None
    if a.nb:   # E071: file-neighbour tokens per store (neighbours' history in the same store)
        nbs = [nb_all(h_, a.nb, tg_) for h_, tg_ in zip(H, tgs)]
        NB = (torch.tensor(np.concatenate([x[0] for x in nbs]), device=DEV), torch.tensor(np.concatenate([x[1] for x in nbs]), device=DEV))
    Hall = torch.tensor(np.concatenate(H, 0), device=DEV); del H
    allu = np.arange(N_USERS); rng = np.random.default_rng(900)
    iv = np.sort(rng.choice(allu, int(len(allu) * 0.1), replace=False)); tt = np.setdiff1d(allu, iv)
    parts = []
    for k, name in enumerate(stores):
        ms, mk = F37.open_any(name)
        U, I, Y, X = NN.load_rows(ms, mk, FEATS, tt, neg=a.neg or 200, seed=k + 100 * a.seed_offset)
        parts.append((U + k * N_USERS, I + k * N_ITEMS, Y, X.astype(np.float16)))
        log(f"  {name}: {len(Y):,} rows")
        if k == 0:
            Uiv, Iiv, _, Xiv = NN.load_rows(ms, mk, FEATS, iv)
        del ms; gc.collect()
    Utr = np.concatenate([p[0] for p in parts]); Itr = np.concatenate([p[1] for p in parts])
    Ytr = np.concatenate([p[2] for p in parts]); Xraw = np.empty((len(Ytr), parts[0][3].shape[1]), np.float16); q = 0   # low-memory concat
    for j in range(len(parts)):
        x = parts[j][3]; Xraw[q:q + len(x)] = x; q += len(x); parts[j] = None; del x
    del parts; gc.collect()
    prep = NN.Prep(Xraw[np.random.default_rng(0).choice(len(Xraw), 3_000_000, replace=False)].astype(np.float32))
    Xtr = np.empty((len(Xraw), Xraw.shape[1] + len(prep.nan_cols)), np.float16)
    for s in range(0, len(Xraw), 2_000_000): Xtr[s:s + 2_000_000] = prep(Xraw[s:s + 2_000_000].astype(np.float32), np.float16)
    del Xraw; gc.collect(); Xiv = prep(Xiv)
    gt101 = to_gt(random_split(train, 0.1, seed=101)[1])
    nets, eps = [], []
    for k in range(a.n_models):
        net, ep = train_fn(Xtr, Itr, Hall, Utr, Ytr, Xiv, Iiv, Uiv, gt101, iv, T, seed=k + a.seed_offset, epochs=a.epochs,
                           NB=NB, nb=a.nb)
        nets.append(net); eps.append(ep)
    del Xtr, Itr, Utr, Ytr; gc.collect()
    full, mk = F37.open_full(); out = []
    kf = len(stores)
    for s in range(0, N_USERS, 3000):
        U, I, _, X = NN.load_rows(full, mk, FEATS, allu[s:s + 3000]); Xp = prep(X)
        out.append(pd.DataFrame({"user_id": U.astype(np.int32), "item_id": I.astype(np.int32),
                                 "score": np.mean([score(n_, T, Xp, I + kf * N_ITEMS, U + kf * N_USERS, Hall, NB=NB) for n_ in nets], 0)}))
    S = pd.concat(out, ignore_index=True); S.to_parquet(PROC / "scores" / f"{a.out_tag}.parquet", index=False)
    for k, n_ in enumerate(nets):
        torch.save(n_.state_dict(), PROC / "models" / f"{a.out_tag}_m{k}.pt")
    res = dict(best_epochs=eps, minutes=round((time.time() - t0) / 60, 1))
    json.dump(res, open(ROOT / "experiments" / "e064" / f"summary_{a.out_tag}.json", "w"), indent=1); log(json.dumps(res))


train_fn = train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--nb", type=int, default=0, help="E066: file-neighbour offsets +-nb (0 = off = artifact switch)")
    ap.add_argument("--stores", default="r101,r102,r103,r104,s42,s7")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out-tag", default="e064_din_final")
    ap.add_argument("--split", type=int, default=101)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--n-models", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--only-fold", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--arch", default="din", choices=["din", "din2"])
    ap.add_argument("--spec", action="store_true")
    ap.add_argument("--lcap", type=int, default=32)
    ap.add_argument("--e106", action="store_true", help="E109: + E102 / E104 / E106 columns (cf2 ur c3)")
    ap.add_argument("--e115", action="store_true", help="+ E115 columns (artifact)")
    ap.add_argument("--posw", action="store_true", help="E118: every positive weighted equally in the listwise loss")
    ap.add_argument("--pair", action="store_true", help="E113: pairwise cEASE in the attentions (din2)")
    ap.add_argument("--e108", action="store_true", help="+ E108 columns")
    ap.add_argument("--ce2", action="store_true", help="E101: + tuned collective EASE columns")
    ap.add_argument("--nbt", action="store_true", help="E100: + neighbour review-time columns (artifact)")
    ap.add_argument("--cease", action="store_true", help="E099: + cEASE score columns")
    ap.add_argument("--no-artifact", action="store_true", help="artifact ablation: no artifact columns / artifact-only candidates (use with --nb 0)")
    ap.add_argument("--neg", type=int, default=0, help="E075: sampled negatives per user (0 = default 300 V2 / 200 final)")
    ap.add_argument("--hp", default="", help="E078: k=v,... overrides of lr,d,hidden,drop,wd")
    ap.add_argument("--rev", action="store_true", help="E077: + review-text TF-IDF SVD block")
    ap.add_argument("--nest2", action="store_true", help="E076: + second nested store n<split>b for training")
    ap.add_argument("--knn", type=int, default=0, help="E074: CF-neighbour users whose history joins the neighbour tokens")
    ap.add_argument("--kp", action="store_true", help="E088: kernel pooling of raw candidate-history cosines per block")
    ap.add_argument("--hsa", action="store_true", help="E087: self-attention layer over history tokens (BST-style)")
    ap.add_argument("--cons", type=int, default=0, help="E083: item-side consumer attention, W file-nearest consumers per side (artifact)")
    ap.add_argument("--time", action="store_true", help="E082: time-aware attention (din2 only)")
    ap.add_argument("--smoke", action="store_true", help="code check: 2000 train users, use with --only-fold and --tag smoke")
    ap.add_argument("--drop", default="", help="E081: ablation, comma list of frozen blocks to zero (bge,clip,ials)")
    ap.add_argument("--stack-lgb", default="", help="E073: OOF LGB score run (e030 files) as DIN input columns")
    a = ap.parse_args()
    global ARCH, SPEC, LCAP, BLOCKS, KNN, REV, HP, DROP, TIME, CONS
    TIME, CONS = a.time, a.cons
    global HSA, KP, PAIR
    HSA, KP, PAIR = a.hsa, a.kp, a.pair
    NN.POS_WEIGHT = a.posw
    if a.posw: a.tag += 'posw'
    if a.pair: assert a.arch == 'din2' and a.lcap; a.tag += 'pair'
    DROP = tuple(t for t in a.drop.split(",") if t)
    HP = {k: (int(v) if k in ("d", "hidden") else float(v)) for k, v in (t.split("=") for t in a.hp.split(",") if t)}
    ARCH, SPEC, LCAP, KNN, REV = a.arch, a.spec, a.lcap, a.knn, a.rev
    BLOCKS = [768, 512, 512] + ([256] if SPEC else []) + ([256] if REV else []) + ([NBIN] if TIME else [])
    if a.sim:
        from e063_simfeat import SIM_FEATS
        E.SIM = True; E.FEATS = E.FEATS + SIM_FEATS
    if a.cease:
        from e099_cease import CEASE_FEATS
        E.CEASE = True; E.FEATS = E.FEATS + CEASE_FEATS; a.tag += "cease"
    if a.nbt:
        from e100_nbtime import NBT_FEATS
        E.NBT = True; E.FEATS = E.FEATS + NBT_FEATS; a.tag += "nbt"
    if a.ce2:
        from e101_feats import CE_FEATS
        E.CE2 = True; E.FEATS = E.FEATS + CE_FEATS; a.tag += "ce2"
    if a.e106:
        from e102_feats import FEATS_CF
        from e104_feats import UR_FEATS
        from e106_feats import C3_FEATS
        E.CF2 = E.UR = E.C3F = True; E.FEATS = E.FEATS + FEATS_CF + UR_FEATS + C3_FEATS; a.tag += "e106"
    if a.e108:
        from e108_feats import E108_FEATS
        E.E108F = True; E.FEATS = E.FEATS + E108_FEATS; a.tag += "e108"
    if a.e115:
        from e115_feats import E115_FEATS
        assert not a.no_artifact
        E.E115F = True; E.FEATS = E.FEATS + E115_FEATS; a.tag += "e115"
    if a.no_artifact:   # artifact ablation: needs the neighbour branches off too
        assert a.nb == 0 and a.cons == 0 and not a.nbt
        E.set_noart()
    if a.final:
        return final(a)
    FEATS = E.FEATS
    rep = E.REPS[a.rep]; split = a.split
    run = f"din{a.tag}{'stk' if a.stack_lgb else ''}{'sim' if a.sim else ''}{'_noart' if a.no_artifact else ''}{f'_nb{a.nb}' if a.nb else ''}{f'_knn{a.knn}' if a.knn else ''}{f'_neg{a.neg}' if a.neg else ''}{'_n2' if a.nest2 else ''}{'_rev' if a.rev else ''}{('_drop' + '-'.join(DROP)) if DROP else ''}{'_time' if TIME else ''}{f'_cons{CONS}' if CONS else ''}{'_hsa' if HSA else ''}{'_kp' if KP else ''}_s{split}_r{a.rep}"; t0 = time.time()
    fit, gt = E.gt_of(split)
    ms, mk = E.store(split, False)
    ms_n, mk_n = E.nest_store(split)
    hist_n = E.nest_split(split)[1]
    tags = [f"r10seed{split}", f"e030n{split}"] + ([f"e030n{split}b"] if a.nest2 else [])
    hl = [fit, hist_n] + ([E.nest_split(split, "b")[1]] if a.nest2 else [])
    tabs = [item_table(tg) for tg in tags]
    if TIME:   # E082: + item monthly review-time block from each store's own history
        tabs = [np.concatenate([t_, time_table(h_)[0]], 1) for t_, h_ in zip(tabs, hl)]; set_time(hl)
    if CONS:
        set_cons(hl, tags)
    if PAIR:
        set_pair(hl)
    T = torch.tensor(np.concatenate(tabs, 0), device=DEV, dtype=torch.bfloat16); del tabs
    set_traw(T)
    Hs = [hist_matrix(fit, 0), hist_matrix(hist_n, N_ITEMS)]
    if a.nest2:   # E076: second nested store (n<split>b) as a third training store
        ms_b, mk_b = E.nest_store(split, ver="b"); Hs.append(hist_matrix(hl[2], 2 * N_ITEMS))
    Hall = torch.tensor(np.concatenate(Hs, 0), device=DEV)
    NB = None
    if a.nb:
        nbs = [nb_all(h_, a.nb, tg) for h_, tg in zip(Hs, tags)]
        NB = (torch.tensor(np.concatenate([x[0] for x in nbs]), device=DEV), torch.tensor(np.concatenate([x[1] for x in nbs]), device=DEV))
    hits, rows = {}, []
    for fold, (tr, ev) in E.fold_users().items():
        if a.only_fold and fold != a.only_fold:
            continue
        t = time.time()
        rng = np.random.default_rng(500 + a.rep)
        iv = np.sort(rng.choice(tr, int(len(tr) * 0.1), replace=False)); tt = np.setdiff1d(tr, iv)
        if a.smoke:   # code check only: few users, nothing judged
            tt, iv, ev = tt[:2000], iv[:500], ev[:1000]
        Utr, Itr, Ytr, Xtr = NN.load_rows(ms, mk, FEATS, tt, neg=a.neg or 300, seed=rep["data_seed"])
        U2, I2, Y2, X2 = NN.load_rows(ms_n, mk_n, FEATS, tt, neg=a.neg or 300, seed=rep["data_seed"] + 1)
        if a.stack_lgb:   # E073: OOF LGB score of the train-half users = the opposite fold's file (LGB fit on the eval half)
            fa, fb = fold.split("->")
            L_tr = lgb_cols(E.SC / f"{a.stack_lgb}_s{split}_r{a.rep}_{fb}{fa}.parquet")
            L_ev = lgb_cols(E.SC / f"{a.stack_lgb}_s{split}_r{a.rep}_{fa}{fb}.parquet")
            Xtr = add_lgb(Xtr, Utr, Itr, L_tr); X2 = add_lgb(X2, U2, I2, L_tr.iloc[:0])
        Utr = np.concatenate([Utr, U2 + N_USERS]); Itr = np.concatenate([Itr, I2 + N_ITEMS])
        Ytr = np.concatenate([Ytr, Y2]); Xtr = np.concatenate([Xtr, X2]); del U2, I2, Y2, X2
        if a.nest2:
            U3, I3, Y3, X3 = NN.load_rows(ms_b, mk_b, FEATS, tt, neg=a.neg or 300, seed=rep["data_seed"] + 2)
            Utr = np.concatenate([Utr, U3 + 2 * N_USERS]); Itr = np.concatenate([Itr, I3 + 2 * N_ITEMS])
            Ytr = np.concatenate([Ytr, Y3]); Xtr = np.concatenate([Xtr, X3]); del U3, I3, Y3, X3
        prep = NN.Prep(Xtr, seed=rep["nn_seed"]); Xtr = prep(Xtr)
        Uiv, Iiv, _, Xiv = NN.load_rows(ms, mk, FEATS, iv)
        if a.stack_lgb:
            Xiv = add_lgb(Xiv, Uiv, Iiv, L_tr)
        Xiv = prep(Xiv)
        log(f"[{run} {fold}] train rows {len(Ytr):,} ({int(Ytr.sum()):,} pos) ({time.time() - t:.0f}s)")
        nets, eps = [], []
        for k in range(a.n_models):
            net, ep = train(Xtr, Itr, Hall, Utr, Ytr, Xiv, Iiv, Uiv, gt, iv, T, seed=rep["nn_seed"] * 100 + k, epochs=a.epochs,
                            NB=NB, nb=a.nb)
            nets.append(net); eps.append(ep)
        del Xtr, Itr, Utr, Ytr, Xiv; gc.collect()
        parts = []
        for s0 in range(0, len(ev), 3000):
            U, I, _, X = NN.load_rows(ms, mk, FEATS, ev[s0:s0 + 3000])
            if a.stack_lgb:
                X = add_lgb(X, U, I, L_ev)
            Xp = prep(X)
            parts.append(pd.DataFrame({"user_id": U.astype(np.int32), "item_id": I.astype(np.int32),
                                       "score": np.mean([score(n_, T, Xp, I, U, Hall, NB=NB) for n_ in nets], 0)}))
            del X, Xp; gc.collect()
        S = pd.concat(parts, ignore_index=True)
        S.to_parquet(E.SC / f"{run}_{fold.replace('->', '')}.parquet", index=False)
        hits[fold] = RK.hits(R8.top20_of(S), gt, ev)
        rows.append(dict(run=run, fold=fold, best_epochs=eps, r20=float(hits[fold][0].sum() / hits[fold][1].sum()),
                         minutes=round((time.time() - t) / 60, 1)))
        log(json.dumps(rows[-1]))
        del nets, S; torch.cuda.empty_cache(); gc.collect()
    if not a.only_fold:
        E.save_hits(run, hits)
    json.dump(dict(run=run, folds=rows, minutes=round((time.time() - t0) / 60, 1)),
              open(E.OUT / f"summary_{run}{'_' + a.only_fold.replace('->', '') if a.only_fold else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
