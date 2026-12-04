"""E062: item-level set neural network (user history + file-order neighbour histories, masked-item training).

Concept: CF (item-ID set model over the user's history) + artifact (file-order neighbours' histories as extra tokens,
with a copy/pointer pathway that can lift a specific neighbour item). --art 0 drops all neighbour tokens (same model).

Training (per split s): history = fit of random_split(train, 0.1, seed=s) (full train for --split 0 = serving).
  Each step, every user's history is randomly split 20% targets / 80% input (BERT4Rec-style set masking);
  loss = mean over targets of full-softmax log-likelihood over all items, input items excluded from the softmax.
  Neighbours (offset +-1..+-K in train_reviews.jsonl user order) contribute their full history as tokens.
  Early stopping on 1,500 internal-val users with a fixed mask (their targets never trained on).
  The split's hold-out is never read during training -> scores are leak-free features / blend components for every
  row of that split store (same status as the iALS/EASE scores fitted on the split's fit).
Output: scores (user_id, item_id, score) for all candidate rows of the split store (data/processed/scores/e062/),
  standalone full-catalog R@20 on the split hold-out (info only, not used for any selection).
Commands:
  train --split 101|102|0 --art 1|0 --seed N
  blend --split 101|102 --tag <run>      V2 blend on top of the current V2 baseline (LGB pnqw r1+r2 + 0.5 NN)
"""
import sys, json, time, argparse, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import load_train, PROC, N_USERS, N_ITEMS
from src.split import random_split, to_gt
from src.artifact import file_user_order

OUT = ROOT / "experiments" / "e062"
SC = PROC / "scores" / "e062"
SC30 = PROC / "scores" / "e030"
DEV = "cuda"
N_TB = 32


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- data
class Hist:
    """Padded per-user history on GPU: item (pad = N_ITEMS), rating, time bucket."""

    def __init__(self, hist, tb_edges):
        hist = hist.sort_values(["user_id", "timestamp"])
        n = np.bincount(hist.user_id.to_numpy(), minlength=N_USERS)
        L = int(n.max())
        pos = np.arange(len(hist)) - np.repeat(np.cumsum(n) - n, n)
        P = np.full((N_USERS, L), N_ITEMS, np.int64); R = np.zeros((N_USERS, L), np.int64); T = np.zeros((N_USERS, L), np.int64)
        u = hist.user_id.to_numpy()
        P[u, pos] = hist.item_id.to_numpy(); R[u, pos] = hist.rating.to_numpy().astype(int)
        T[u, pos] = np.searchsorted(tb_edges, hist.timestamp.to_numpy())
        self.P, self.R, self.T = (torch.tensor(x, device=DEV) for x in (P, R, T))
        self.n = torch.tensor(n, device=DEV)
        self.L = L


def neighbours(K):
    order = file_user_order()
    pos = np.empty(N_USERS, np.int64); pos[order] = np.arange(len(order))
    offs = [d for d in range(-K, K + 1) if d != 0]
    nb = np.full((N_USERS, len(offs)), -1, np.int64)
    for j, d in enumerate(offs):
        q = pos + d
        ok = (q >= 0) & (q < len(order))
        nb[ok, j] = order[q[ok]]
    return torch.tensor(nb, device=DEV)


def rand_sort(H, users, gen):
    """Items of each user in random order (pads last)."""
    k = torch.rand(len(users), H.L, device=DEV, generator=gen)
    k[H.P[users] == N_ITEMS] = 2.0
    perm = torch.argsort(k, 1)
    return perm


def gather_cols(X, idx):
    return torch.gather(X, 1, idx)


def build_batch(H, NB, users, gen, Lu, Ln, train, fixed_nt=None, perm_u=None):
    """Returns token tensors (item, rating, tb, type), key padding mask, targets (item ids, pad=N_ITEMS)."""
    B = len(users)
    nu = H.n[users]
    if train or fixed_nt is not None:
        perm = perm_u if perm_u is not None else rand_sort(H, users, gen)
        nt = fixed_nt if fixed_nt is not None else torch.clamp(torch.round(0.2 * nu.float()).long(), min=1)
        nt = torch.minimum(nt, nu - 1).clamp(min=0)
        Tm = 80
        ti = torch.arange(Tm, device=DEV)[None].expand(B, -1)
        tpos = gather_cols(perm, ti.clamp(max=H.L - 1))
        tgt = gather_cols(H.P[users], tpos)
        tgt = torch.where(ti < nt[:, None], tgt, torch.full_like(tgt, N_ITEMS))
        ii = nt[:, None] + torch.arange(Lu, device=DEV)[None]
        valid = ii < nu[:, None]
        ipos = gather_cols(perm, ii.clamp(max=H.L - 1))
    else:
        tgt = None
        Lu = H.L
        ipos = torch.arange(Lu, device=DEV)[None].expand(B, -1)
        valid = ipos < nu[:, None]
    it = torch.where(valid, gather_cols(H.P[users], ipos), torch.full_like(ipos, N_ITEMS))
    rt = gather_cols(H.R[users], ipos) * valid
    tb = gather_cols(H.T[users], ipos) * valid
    ty = torch.zeros_like(it)
    toks = [(it, rt, tb, ty, ~valid)]
    if NB is not None:
        nbu = NB[users]                                   # B x 2K
        for j in range(nbu.shape[1]):
            v = nbu[:, j]
            has = v >= 0
            vv = v.clamp(min=0)
            perm = rand_sort(H, vv, gen)[:, :Ln]
            ok = (torch.gather(H.P[vv], 1, perm) != N_ITEMS) & has[:, None]
            ni = torch.where(ok, torch.gather(H.P[vv], 1, perm), torch.full_like(perm, N_ITEMS))
            toks.append((ni, torch.gather(H.R[vv], 1, perm) * ok, torch.gather(H.T[vv], 1, perm) * ok,
                         torch.full_like(ni, j + 1), ~ok))
    cat = [torch.cat([t[k] for t in toks], 1) for k in range(5)]
    return cat, tgt, it


# ---------------------------------------------------------------- model
class SetNet(nn.Module):
    def __init__(self, n_types, d=128, layers=2, heads=4, drop=0.1, copy=True):
        super().__init__()
        self.item = nn.Embedding(N_ITEMS + 1, d, padding_idx=N_ITEMS)
        self.rat = nn.Embedding(6, d); self.tb = nn.Embedding(N_TB + 1, d); self.typ = nn.Embedding(n_types, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        el = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(el, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        self.bias = nn.Parameter(torch.zeros(N_ITEMS + 1))
        self.copy = copy
        if copy:
            self.cp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.drop = nn.Dropout(drop)
        nn.init.normal_(self.item.weight, std=0.02)

    def forward(self, it, rt, tb, ty, pad):
        x = self.item(it) + self.rat(rt) + self.tb(tb) + self.typ(ty)
        B = x.shape[0]
        x = torch.cat([self.cls.expand(B, -1, -1), self.drop(x)], 1)
        m = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), pad], 1)
        h = self.enc(x, src_key_padding_mask=m)
        h = self.norm(h)
        q = self.out(h[:, 0])
        logits = q @ self.item.weight.T + self.bias
        if self.copy:
            nbm = (ty > 0) & ~pad
            if nbm.any():
                ht = h[:, 1:]
                c = self.cp(torch.cat([ht, q[:, None].expand_as(ht)], -1)).squeeze(-1)
                c = torch.where(nbm, c, torch.zeros_like(c))
                logits = logits.scatter_add(1, torch.where(nbm, it, torch.full_like(it, N_ITEMS)), c)
        logits[:, N_ITEMS] = -1e4
        return logits


def masked_loss(logits, inp, tgt):
    logits = logits.float().scatter(1, inp, -1e4)
    lsm = F.log_softmax(logits, 1)
    lt = torch.gather(lsm, 1, tgt)
    m = (tgt != N_ITEMS) & (torch.gather(logits, 1, tgt) > -1e3)
    lt = torch.where(m, lt, torch.zeros_like(lt))
    return -(lt * m).sum() / m.sum().clamp(min=1)


def recall_at20(logits, inp, tgt):
    logits = logits.scatter(1, inp, -1e9)
    top = logits.topk(20, 1).indices
    m = tgt != N_ITEMS
    hit = (top[:, :, None] == tgt[:, None, :]).any(1) & m
    return hit.sum().item(), torch.clamp(m.sum(1), max=20).sum().item()


# ---------------------------------------------------------------- train
def split_fit(split):
    train = load_train()
    if split == 0:
        return train, None
    fit, val = random_split(train, 0.1, seed=split)
    return fit, val


def run_name(a):
    return f"inn_a{a.art}_k{a.K}_d{a.d}{'_ii' if a.init_ials else ''}_s{a.split}_seed{a.seed}{a.tag}"


def cmd_train(a):
    OUT.mkdir(parents=True, exist_ok=True); SC.mkdir(parents=True, exist_ok=True)
    name = run_name(a); t0 = time.time()
    torch.manual_seed(a.seed); gen = torch.Generator(device=DEV); gen.manual_seed(a.seed)
    fit, val = split_fit(a.split)
    edges = np.quantile(load_train().timestamp.to_numpy(), np.linspace(0, 1, N_TB + 1)[1:-1])
    H = Hist(fit, edges)
    NB = neighbours(a.K) if a.art else None
    n_types = 1 + (2 * a.K if a.art else 0)
    net = SetNet(n_types, d=a.d, layers=a.layers, drop=a.drop, copy=bool(a.art)).to(DEV)
    if a.init_ials:   # item embeddings <- PCA of the split's own iALS item factors (fitted on the same fit = no leak)
        z = np.load(PROC / "cache" / f"ials_512_600_100_30_{'full' if a.split == 0 else f'r10seed{a.split}'}.npz")
        V = z["V"] - z["V"].mean(0)
        Uv, Sv, _ = np.linalg.svd(V, full_matrices=False)
        Vp = Uv[:, :a.d] * Sv[:a.d]; Vp = Vp / Vp.std() * 0.05
        with torch.no_grad():
            net.item.weight[:N_ITEMS] = torch.tensor(Vp, dtype=torch.float32, device=DEV)
        log(f"item embeddings initialised from iALS (PCA {a.d})")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    rng = np.random.default_rng(a.seed)
    users_all = np.flatnonzero(H.n.cpu().numpy() >= 3)
    iv = np.sort(rng.choice(users_all, 1500, replace=False))
    tr = np.setdiff1d(np.arange(N_USERS), iv)
    ivt = torch.tensor(iv, device=DEV)
    g2 = torch.Generator(device=DEV); g2.manual_seed(12345)
    iv_perm = rand_sort(H, ivt, g2)
    iv_nt = torch.clamp(torch.round(0.2 * H.n[ivt].float()).long(), min=1)
    steps_per_ep = math.ceil(len(tr) / a.bs)
    total = steps_per_ep * a.max_epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05)
    best, best_ep, bad, best_state = -1, 0, 0, None
    log(f"[{name}] users {len(tr):,} train / {len(iv)} iv, hist rows {len(fit):,}, max len {H.L}")
    for ep in range(1, a.max_epochs + 1):
        net.train(); te = time.time(); tl = 0.0
        perm = rng.permutation(tr)
        for s0 in range(0, len(perm), a.bs):
            u = torch.tensor(perm[s0:s0 + a.bs], device=DEV)
            (it, rt, tb, ty, pad), tgt, inp = build_batch(H, NB, u, gen, a.Lu, a.Ln, True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(it, rt, tb, ty, pad)
            loss = masked_loss(logits, inp, tgt)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tl += loss.item()
        if ep % a.eval_every == 0 or ep == a.max_epochs:
            net.eval(); h = d = 0
            with torch.no_grad():
                for s0 in range(0, len(iv), 128):
                    u = ivt[s0:s0 + 128]
                    (it, rt, tb, ty, pad), tgt, inp = build_batch(H, NB, u, g2, H.L, a.Ln_eval, True,
                                                                  fixed_nt=iv_nt[s0:s0 + 128], perm_u=iv_perm[s0:s0 + 128])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = net(it, rt, tb, ty, pad).float()
                    hh, dd = recall_at20(lg, inp, tgt); h += hh; d += dd
            r = h / d
            log(f"[{name}] ep {ep} loss {tl / steps_per_ep:.4f} iv R@20 {r:.4f} ({time.time() - te:.0f}s/ep)")
            if r > best:
                best, best_ep, bad = r, ep, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
    net.load_state_dict(best_state)
    torch.save(best_state, OUT / f"{name}.pt")
    log(f"[{name}] best iv R@20 {best:.4f} at ep {best_ep} ({(time.time() - t0) / 60:.1f} min)")
    res = dict(run=name, args=vars(a), iv_r20=best, best_ep=best_ep)
    # ---- inference: full logits per user, gather candidate rows
    C = cand_rows(a.split)
    S = score_rows(net, H, NB, C, a)
    S.to_parquet(SC / f"{name}.parquet", index=False)
    if val is not None:
        gt = to_gt(val)
        res["holdout_full_r20"] = full_recall(net, H, NB, gt, a)
        log(f"[{name}] hold-out full-catalog R@20 {res['holdout_full_r20']:.4f}")
    res["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(OUT / f"summary_{name}.json", "w"), indent=1)


def cand_rows(split):
    if split == 0:
        return pd.read_parquet(PROC / "scores" / "e041_lgb6qw_curve.parquet", columns=["user_id", "item_id"])
    return pd.concat([pd.read_parquet(SC30 / f"lgb_fix_pnqw_s{split}_r1_{f}.parquet", columns=["user_id", "item_id"])
                      for f in ("AB", "BA")], ignore_index=True)


def user_logits(net, H, NB, users, a):
    u = torch.tensor(users, device=DEV)
    g = torch.Generator(device=DEV); g.manual_seed(777)
    (it, rt, tb, ty, pad), _, inp = build_batch(H, NB, u, g, H.L, a.Ln_eval, False)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return net(it, rt, tb, ty, pad).float(), inp


def score_rows(net, H, NB, C, a):
    net.eval()
    C = C.sort_values(["user_id", "item_id"]).reset_index(drop=True)
    uu = C.user_id.to_numpy(); ii = C.item_id.to_numpy()
    out = np.empty(len(C), np.float32)
    starts = np.searchsorted(uu, np.arange(N_USERS + 1))
    for s0 in range(0, N_USERS, 128):
        us = np.arange(s0, min(s0 + 128, N_USERS))
        lg, _ = user_logits(net, H, NB, us, a)
        r0, r1 = starts[us[0]], starts[us[-1] + 1]
        rows_u = uu[r0:r1] - s0
        out[r0:r1] = lg[torch.tensor(rows_u, device=DEV), torch.tensor(ii[r0:r1], device=DEV)].cpu().numpy()
    C["score"] = out
    return C


def full_recall(net, H, NB, gt, a):
    net.eval(); h = d = 0
    users = np.array(sorted(gt))
    for s0 in range(0, len(users), 128):
        us = users[s0:s0 + 128]
        lg, inp = user_logits(net, H, NB, us, a)
        lg = lg.scatter(1, inp, -1e9)
        top = lg.topk(20, 1).indices.cpu().numpy()
        for k, u in enumerate(us):
            g = gt[u]; h += len(set(top[k]) & set(g)); d += min(len(g), 20)
    return h / d


# ---------------------------------------------------------------- V2 blend
def zs(S):
    g = S.groupby("user_id").score
    return ((S.score - g.transform("mean")) / (g.transform("std") + 1e-9)).to_numpy()


def cmd_blend(a):
    sys.path.insert(0, str(ROOT / "experiments"))
    import e030_eval as E
    from src import ranker as RK
    _, gt = E.gt_of(a.split)
    I = pd.read_parquet(SC / f"{a.tag}.parquet")
    reps = [r for r in (1, 2) if (SC30 / f"lgb_fix_pnqw_s{a.split}_r{r}_AB.parquet").exists()]
    ws = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
    rows = []
    hits = {w: {} for w in ws}
    for f, (tr, ev) in E.fold_users().items():
        k = f.replace("->", "")
        Ls = [pd.read_parquet(SC30 / f"lgb_fix_pnqw_s{a.split}_r{r}_{k}.parquet") for r in reps]
        L = Ls[0][["user_id", "item_id"]].copy()
        zl = np.mean([zs(L.merge(x, on=["user_id", "item_id"], how="left")) for x in Ls], 0)
        N = L.merge(pd.read_parquet(SC30 / f"nn_pn_train_s{a.split}_r1_{k}.parquet"), on=["user_id", "item_id"], how="left")
        J = L.merge(I, on=["user_id", "item_id"], how="left"); assert J.score.notna().all()
        base = zl + 0.5 * zs(N)
        L["score"] = base; zb = zs(L)
        zi = zs(J)
        for w in ws:
            hits[w][f] = RK.hits(RK.top20(L.user_id.to_numpy(), L.item_id.to_numpy(), zb + w * zi), gt, ev)
        hi = RK.hits(RK.top20(L.user_id.to_numpy(), L.item_id.to_numpy(), zi), gt, ev)
        rows.append(dict(fold=f, alone_in_cand=float(hi[0].sum() / hi[1].sum())))
    b = {f: hits[0.0][f] for f in hits[0.0]}
    res = dict(run=a.tag, split=a.split, lgb_reps=reps, alone=rows, by_w={})
    for w in ws:
        per = {f: float((hits[w][f][0].sum() - b[f][0].sum()) / b[f][1].sum()) for f in b}
        tot = float(sum(hits[w][f][0].sum() for f in b) / sum(b[f][1].sum() for f in b))
        res["by_w"][str(w)] = dict(r20=tot, d_AB=per["A->B"], d_BA=per["B->A"],
                                   delta=float(sum(hits[w][f][0].sum() - b[f][0].sum() for f in b) / sum(b[f][1].sum() for f in b)))
        np.savez(OUT / f"hits_blend_{a.tag}_w{w}.npz", **{f"{f}|{kk}": x for f, (h, d) in hits[w].items() for kk, x in (("h", h), ("d", d))})
    log(json.dumps(res, indent=1))
    json.dump(res, open(OUT / f"blend_{a.tag}.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "blend"])
    ap.add_argument("--split", type=int, default=101)
    ap.add_argument("--art", type=int, default=1)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--Lu", type=int, default=200)
    ap.add_argument("--Ln", type=int, default=48)
    ap.add_argument("--Ln-eval", type=int, default=64)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--init-ials", type=int, default=0)
    a = ap.parse_args()
    {"train": cmd_train, "blend": cmd_blend}[a.cmd](a)


if __name__ == "__main__":
    main()
