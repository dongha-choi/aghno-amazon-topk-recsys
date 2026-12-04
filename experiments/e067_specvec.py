"""E067: spectral CF item vectors per store (extra frozen DIN input block, distinct from iALS).

C = D^-1/2 (X^T X - diag) D^-1/2 (binary store history, cosine co-occurrence as E063); V = U_k sqrt(S_k), k = 256
(torch.svd_lowrank on GPU). CF. Leak: only the store's own history (split fit / nested 80% hist / full train).
Output: cache/spec256_<tag>.npy  (tags as the iALS caches: r10seed101.., e030n101.., seed42, seed7, full)
  python experiments/e067_specvec.py --tags r10seed101 r10seed102 e030n101 e030n102
"""
import sys, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
import torch
from src.data import load_train, PROC, N_USERS, N_ITEMS
from src.split import random_split


def hist_of(tag, train):
    if tag.startswith("r10seed"):
        return random_split(train, 0.1, seed=int(tag[7:]))[0]
    if tag.startswith("e030n"):
        import e030_eval as E
        s = int(tag[5:8]); return E.nest_split(s, tag[8:])[1]
    if tag in ("seed42", "seed7"):
        return random_split(train, 0.2, seed=int(tag[4:]))[0]
    if tag == "full":
        return train
    raise ValueError(tag)


def build(tag, train, k=256):
    out = PROC / "cache" / f"spec{k}_{tag}.npy"
    if out.exists():
        print(tag, "exists"); return
    t = time.time(); h = hist_of(tag, train)
    u = torch.tensor(h.user_id.to_numpy(), device="cuda"); i = torch.tensor(h.item_id.to_numpy(), device="cuda")
    X = torch.sparse_coo_tensor(torch.stack([u, i]), torch.ones(len(h), device="cuda"), (N_USERS, N_ITEMS)).coalesce()
    X = torch.sparse_coo_tensor(X.indices(), torch.ones_like(X.values()), X.shape).to_dense()
    C = X.T @ X; del X
    deg = C.diagonal().clone(); C.fill_diagonal_(0)
    n = deg.clamp(min=1).rsqrt(); C = C * n[:, None] * n[None, :]
    torch.manual_seed(0)
    U, S, _ = torch.svd_lowrank(C, q=k, niter=6)
    V = (U * S.sqrt()[None]).cpu().numpy().astype(np.float32)
    np.save(out, V); del C, U; torch.cuda.empty_cache()
    print(f"{tag}: {len(h):,} pairs, top S {S[:3].tolist()}, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args(); tr = load_train()
    for tg in a.tags:
        build(tg, tr)
