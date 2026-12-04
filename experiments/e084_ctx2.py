"""E084: candidate-set CONTEXT second stage on top of the strong stage-1 blend (LGB pnqw + 1.0 * DIN2-nb3).

Concept: Hybrid (stage-1 = CF/content/artifact LGB + DIN; stage-2 = list-wise re-ranking of the stage-1 top-K).
artifact: only through the stage-1 scores / row features (the 55+12 features keep the artifact columns).
Why: E032 (context NN as a parallel ranker on a weak base) did not add. Here the context model only sees each user's
stage-1 top-K (K=50) and learns a RESIDUAL r added to the stage-1 score (output layer zero-initialised, so it starts at
the stage-1 ranking). The candidates attend to each other (2-layer transformer), with frozen item vectors
[bge | CLIP | iALS] projected, so it can learn list-level effects (redundancy, coherence with the rest of the list) that
per-row scorers cannot see.
Leak-free cross-fit inside a V2 split: to evaluate fold A->B (eval users = B), stage-2 is trained on the A users with the
OOF stage-1 scores of the B->A files (models fit on B) and applied to the B users with the A->B files (models fit on A).
Labels = the split holdout. Stage-1 scores are the seed averages (reps 1, 2) exactly as in v2_judge.
  python experiments/e084_ctx2.py --split 101 [--n-models 2]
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
import e064_din as DN
from v2_judge import comp
from src import nnrank as NN, ranker as RK
from src.data import N_ITEMS

DEV = "cuda"
K = 50
log = E.log


def stage1(split, f, users, lgb_run, din_run, w):
    keys = pd.read_parquet(E.SC / f"{lgb_run}_s{split}_r1_{f}.parquet", columns=["user_id", "item_id"])
    zl = comp(keys, lgb_run, split, f, [1, 2]); zd = comp(keys, din_run, split, f, [1, 2])
    keys = keys.assign(zl=zl.astype(np.float32), zd=zd.astype(np.float32), s=(zl + w * zd).astype(np.float32))
    keys = keys[keys.user_id.isin(users)]
    top = keys.sort_values(["user_id", "s"], ascending=[True, False]).groupby("user_id", sort=False).head(K).copy()
    top["rk"] = top.groupby("user_id", sort=False).cumcount().astype(np.float32)
    return top


def tensors(top, ms, mk, feats, prep=None):
    us = np.sort(top.user_id.unique())
    U, I, Y, X = NN.load_rows(ms, mk, feats, us)
    R = pd.DataFrame({"user_id": U, "item_id": I, "y": Y.astype(np.float32), "ix": np.arange(len(U))})
    top = top.merge(R, on=["user_id", "item_id"], how="left")
    assert top.ix.notna().all()
    top = top.sort_values(["user_id", "rk"])
    if prep is None:
        prep = NN.Prep(X[top.ix.to_numpy().astype(np.int64)])
    Xf = prep(X[top.ix.to_numpy().astype(np.int64)])
    n = len(us); cnt = top.groupby("user_id", sort=False).size().to_numpy()
    pos = top.rk.to_numpy().astype(np.int64); row = np.repeat(np.arange(n), cnt)
    F = np.zeros((n, K, Xf.shape[1] + 4), np.float32)
    F[row, pos, :Xf.shape[1]] = Xf
    F[row, pos, -4:] = np.stack([top.zl, top.zd, top.s, top.rk / K], 1)
    S = np.full((n, K), -1e4, np.float32); S[row, pos] = top.s
    Yt = np.zeros((n, K), np.float32); Yt[row, pos] = top.y
    It = np.full((n, K), N_ITEMS, np.int64); It[row, pos] = top.item_id
    pad = np.ones((n, K), bool); pad[row, pos] = False
    return us, F, S, Yt, It, pad, prep


class Ctx2(nn.Module):
    def __init__(self, n_in, d_vec, d=128, heads=4, layers=2, drop=0.1):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        self.vproj = nn.Linear(d_vec, d, bias=False)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=drop, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.ctx = nn.TransformerEncoder(layer, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        nn.init.zeros_(self.out[1].weight); nn.init.zeros_(self.out[1].bias)

    def forward(self, x, T, it, pad):
        h = self.enc(x) + self.vproj(T[it])
        h = self.ctx(h, src_key_padding_mask=pad)
        return self.out(h).squeeze(-1)


def listwise(s, y, pad):
    s = s.masked_fill(pad, -1e4)
    lp = s.log_softmax(1)
    npos = y.sum(1); keep = npos > 0
    return -((lp * y).sum(1)[keep] / npos[keep]).mean()


def hits_of(us, It, sc, gt):
    top = np.argsort(-sc, 1)[:, :20]
    preds = {int(u): [int(i) for i in It[k, top[k]] if i < N_ITEMS] for k, u in enumerate(us)}
    return RK.hits(preds, gt, us)


def run_fold(split, fold, a, ms, mk, feats, T, gt):
    tr, ev = E.fold_users()[fold]
    fa, fb = fold.split("->")
    t_tr = stage1(split, fb + fa, tr, a.lgb, a.din, a.w)          # train users' OOF scores (models fit on the other half)
    t_ev = stage1(split, fa + fb, ev, a.lgb, a.din, a.w)
    us_tr, F, S, Y, It, P, prep = tensors(t_tr, ms, mk, feats)
    us_ev, Fe, Se, Ye, Ie, Pe, _ = tensors(t_ev, ms, mk, feats, prep)
    rng = np.random.default_rng(7); iv = rng.random(len(us_tr)) < 0.1
    g = lambda *xs: [torch.tensor(x, device=DEV) for x in xs]
    Ft, St, Yt, Itt, Pt = g(F[~iv], S[~iv], Y[~iv], It[~iv], P[~iv])
    Fv, Sv, Iv, Pv = g(F[iv], S[iv], It[iv], P[iv])
    Fe_, Se_, Ie_, Pe_ = g(Fe, Se, Ie, Pe)
    outs = []
    for m in range(a.n_models):
        torch.manual_seed(m); net = Ctx2(F.shape[2], T.shape[1]).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        n = len(Ft); bs = 256

        def pred(Fx, Sx, Ix, Px):
            net.eval(); o = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for s0 in range(0, len(Fx), 2048):
                    o.append((Sx[s0:s0 + 2048] + net(Fx[s0:s0 + 2048], T, Ix[s0:s0 + 2048], Px[s0:s0 + 2048]).float()).masked_fill(Px[s0:s0 + 2048], -1e4))
            return torch.cat(o).cpu().numpy()
        h0, d0 = hits_of(us_tr[iv], It[iv], S[iv], gt)
        best = h0.sum() / d0.sum(); best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}   # epoch 0 = stage-1
        best_ep = 0
        for ep in range(a.epochs):
            net.train(); perm = torch.randperm(n, device=DEV); tot = 0
            for s0 in range(0, n, bs):
                b = perm[s0:s0 + bs]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    sc = St[b] + net(Ft[b], T, Itt[b], Pt[b]).float()
                loss = listwise(sc, Yt[b], Pt[b]); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
            h, d = hits_of(us_tr[iv], It[iv], pred(Fv, Sv, Iv, Pv), gt)
            r = h.sum() / d.sum()
            log(f"  [{fold} m{m}] ep {ep + 1} loss {tot / (n / bs):.4f} inner-val {r:.5f} (stage-1 {h0.sum() / d0.sum():.5f})")
            if r > best:
                best = r; best_ep = ep + 1; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        log(f"  [{fold} m{m}] best epoch {best_ep}")
        net.load_state_dict(best_state); outs.append(pred(Fe_, Se_, Ie_, Pe_) - Se)
    res = Se + np.mean(outs, 0)
    hb, d = hits_of(us_ev, Ie, Se, gt); hn, _ = hits_of(us_ev, Ie, res, gt)
    return dict(base=float(hb.sum() / d.sum()), new=float(hn.sum() / d.sum()), delta=float((hn.sum() - hb.sum()) / d.sum()),
                _h=(int(hb.sum()), int(hn.sum()), int(d.sum())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--lgb", default="lgb_fix_pnqw"); ap.add_argument("--din", default="dine070sim_nb3")
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--n-models", type=int, default=2); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--name", default="e084")
    a = ap.parse_args()
    from e063_simfeat import SIM_FEATS
    E.SIM = True; feats = E.FEATS + SIM_FEATS
    out = dict(args=vars(a), splits={}); tot = np.zeros(3); t0 = time.time()
    for split in a.split:
        _, gt = E.gt_of(split)
        ms, mk = E.store(split, False)
        T = torch.tensor(DN.item_table(f"r10seed{split}"), device=DEV, dtype=torch.bfloat16)
        T = torch.cat([T, torch.zeros(1, T.shape[1], device=DEV, dtype=T.dtype)])
        res = {}; hs = np.zeros(3)
        for fold in E.fold_users():
            r = run_fold(split, fold, a, ms, mk, feats, T, gt); h = np.array(r.pop("_h")); hs += h; res[fold] = r
            log(json.dumps(dict(split=split, fold=fold, **r)))
        res["delta"] = float((hs[1] - hs[0]) / hs[2]); tot += hs
        out["splits"][str(split)] = res
        del ms, T; gc.collect(); torch.cuda.empty_cache()
    out["pooled_delta"] = float((tot[1] - tot[0]) / tot[2]); out["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(out, open(ROOT / "experiments" / f"v2_{a.name}.json", "w"), indent=1)
    log(json.dumps(out))


if __name__ == "__main__":
    main()
