"""E097 diagnostic: cEASE (fixed weights of the screen) as a candidate source on r101: hit density of its top-N pairs that are
outside the current candidate rows. Pre-set bar 0.9 hits per 1k new pairs (3 x the E043 best 0.31)."""
import sys, json; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, torch
src = (ROOT / "experiments" / "e097_cf_screen.py").read_text().rsplit("\nmain()", 1)[0]; exec(compile(src, str(ROOT / "experiments" / "e097_cf_screen.py"), "exec"))
fit, gt = E.gt_of(101); X = cf.to_csr(fit)
bg = np.load(PROC / "emb" / "bge.npy").astype(np.float32); bg -= bg.mean(0); bg /= np.linalg.norm(bg, axis=1, keepdims=True) + 1e-9
Fb = torch.tensor(bg, device=DEV); K = (Fb @ Fb.T) * 20.0; K += meta_gram() * 5.0; f = ease_scores(X, K); del K
ms, mk = E.store(101, False); cu, ci = np.asarray(ms.user_id[mk], np.int64), np.asarray(ms.item_id[mk], np.int64)
ck = np.sort(cu * N_ITEMS + ci); from src.split import random_split; from src.data import load_train
val = random_split(load_train(), 0.1, seed=101)[1]; vk = val.user_id.to_numpy().astype(np.int64) * N_ITEMS + val.item_id.to_numpy()
tops = []
for s0 in range(0, N_USERS, 1000):
    us = np.arange(s0, min(s0 + 1000, N_USERS)); M = f(us); xr = torch.tensor(X[us].toarray() > 0, device=DEV)
    tops.append(M.masked_fill(xr, -1e9).topk(200).indices.cpu().numpy())
T = np.concatenate(tops); out = {}
for n in (20, 50, 100, 200):
    k = (np.arange(N_USERS)[:, None] * N_ITEMS + T[:, :n]).ravel(); new = k[~np.isin(k, ck)]
    out[n] = dict(recall_val=float(np.isin(k, vk).sum() / len(vk)), new_per_user=len(new) / N_USERS, new_hits=int(np.isin(new, vk).sum()), per_1k=float(np.isin(new, vk).mean() * 1000) if len(new) else 0)
print(json.dumps(out)); json.dump(out, open(ROOT / "experiments/e097/cand.json", "w"), indent=1)
