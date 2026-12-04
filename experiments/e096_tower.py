"""E096 (idea 5): content-aware two-tower retriever trained on history only, aimed at tail items.

Item tower  = MLP([bge | CLIP] frozen, store emb, cat3 emb, pop-bucket emb, ID emb with dropout) -> 128, L2-normalised.
User tower  = attention + mean pooling over item-tower outputs of the history (cap 64) -> MLP -> 128, L2-normalised.
Training    = self-supervised on the store's hist only: every epoch each user's hist is split at random into
              input 80% / target 20% (mimics the random hold-out). Sampled softmax over in-batch targets with
              log-popularity correction; logits of the user's own input items are masked. No hold-out labels used.
Evaluation  = user vector from the full store hist, all items scored, hist excluded; R@20, R@200, tail (fit pop<=50)
              R@200 on the split hold-out, same numbers for iALS (cache npz) as reference.
Stages (pre-registered, docs/autopilot_log.md 2026-11-28):
  S1 r101 standalone: R@20 >= 0.030 and tail R@200 >= 1.2 x iALS tail R@200  -> S2, else close
  S2 r101 V2 rows: blend + g*z(tower dot), g chosen on one fold applied to the other: both folds >= +0.0003 -> S3
  S3 tower dot as LGB/DIN row feature, full V2 (2 splits x 2 reps) by 2026-12-02: +0.0006 and both splits > 0 -> final
  python experiments/e096_tower.py --split 101 [--smoke]
Artifact: not used (pure Content-based + CF).
"""
import sys, json, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from src.data import load_train, PROC, N_USERS
from src.split import random_split

N_ITEMS = 19547
DEV = "cuda"
OUT = ROOT / "experiments" / "e096"
CACHE = PROC / "cache"
LCAP = 64


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def item_inputs(hist):
    X = []
    for nm in ("bge", "clip"):
        E = np.load(PROC / "emb" / f"{nm}.npy").astype(np.float32)
        X.append(E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9))
    X = np.concatenate(X, 1)
    m = pd.read_parquet(PROC / "item_meta.parquet", columns=["item_id", "store", "categories"]).set_index("item_id").reindex(range(N_ITEMS))
    st = m.store.fillna("").astype(str)
    vc = st.value_counts(); st_id = st.map(lambda s: s if vc.get(s, 0) >= 5 and s else "").astype("category").cat.codes.to_numpy()
    c3 = m.categories.map(lambda c: " > ".join(list(c)[:3]) if c is not None and len(c) else "").astype("category").cat.codes.to_numpy()
    pop = np.bincount(hist.item_id.to_numpy(), minlength=N_ITEMS)
    pb = np.digitize(pop, [1, 5, 10, 20, 30, 50, 100, 200, 500])
    return X, st_id.astype(np.int64), c3.astype(np.int64), pb.astype(np.int64), pop


class Tower(nn.Module):
    def __init__(self, X, st, c3, pb, d=128, id_drop=0.5):
        super().__init__()
        self.X = torch.tensor(X, device=DEV); self.st = torch.tensor(st, device=DEV)
        self.c3 = torch.tensor(c3, device=DEV); self.pb = torch.tensor(pb, device=DEV)
        self.e_st = nn.Embedding(int(st.max()) + 1, 32); self.e_c3 = nn.Embedding(int(c3.max()) + 1, 16)
        self.e_pb = nn.Embedding(int(pb.max()) + 1, 8); self.e_id = nn.Embedding(N_ITEMS, 32)
        nn.init.zeros_(self.e_id.weight)
        self.id_drop = id_drop
        self.item = nn.Sequential(nn.Linear(X.shape[1] + 32 + 16 + 8 + 32, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, d))
        self.att = nn.Linear(d, 1)
        self.user = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, d))
        self.logtau = nn.Parameter(torch.tensor(np.log(0.07), dtype=torch.float32))

    def items(self, idx=None):
        idx = torch.arange(N_ITEMS, device=DEV) if idx is None else idx
        e_id = self.e_id(idx)
        if self.training:
            e_id = e_id * (torch.rand(len(idx), 1, device=DEV) > self.id_drop)
        h = torch.cat([self.X[idx], self.e_st(self.st[idx]), self.e_c3(self.c3[idx]), self.e_pb(self.pb[idx]), e_id], 1)
        return Fn.normalize(self.item(h), dim=-1)

    def users(self, H, IV):
        """H: (B, L) item ids, -1 pad; IV: item vectors (N_ITEMS, d)."""
        m = H >= 0; V = IV[H.clamp(min=0)]
        a = self.att(V).squeeze(-1).masked_fill(~m, -1e9).softmax(-1)
        att = (a.unsqueeze(-1) * V).sum(1)
        mean = (V * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        return Fn.normalize(self.user(torch.cat([att, mean], 1)), dim=-1)


def user_lists(hist):
    g = hist.groupby("user_id").item_id.apply(np.array)
    return [g.get(u, np.zeros(0, np.int64)) for u in range(N_USERS)]


def pad(lists, cap, rng):
    H = np.full((len(lists), cap), -1, np.int64)
    for k, x in enumerate(lists):
        if len(x) > cap:
            x = rng.choice(x, cap, replace=False)
        H[k, :len(x)] = x
    return H


def train(net, lists, pop, epochs, bs=512, lr=2e-3, seed=0, frac=0.2):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    logq = torch.tensor(np.log(pop + 1.0) - np.log(pop.sum()), device=DEV, dtype=torch.float32)
    users = np.array([u for u in range(N_USERS) if len(lists[u]) >= 3])
    for ep in range(epochs):
        net.train(); t0 = time.time(); tot = 0.0; nb = 0
        rng.shuffle(users)
        for b in range(0, len(users), bs):
            ub = users[b:b + bs]
            inp, tgt_u, tgt_i = [], [], []
            for k, u in enumerate(ub):
                x = rng.permutation(lists[u]); nt = max(1, int(round(frac * len(x))))
                inp.append(x[nt:]); tgt_i.extend(x[:nt]); tgt_u.extend([k] * nt)
            H = torch.tensor(pad(inp, LCAP, rng), device=DEV)
            tgt_i = torch.tensor(np.array(tgt_i), device=DEV); tgt_u = torch.tensor(np.array(tgt_u), device=DEV)
            cand = torch.unique(tgt_i)
            IV = net.items()
            U = net.users(H, IV)
            logits = (U @ IV[cand].T) / net.logtau.exp() - logq[cand]
            # mask the user's own input items among the candidates
            own = torch.zeros(len(ub), N_ITEMS, dtype=torch.bool, device=DEV)
            r, c = (H >= 0).nonzero(as_tuple=True); own[r, H[r, c]] = True
            logits = logits.masked_fill(own[:, cand], -1e4)
            pos = torch.searchsorted(cand, tgt_i)
            L = logits[tgt_u]                       # (n_targets, n_cand)
            # other targets of the same user are not negatives
            same = torch.zeros(len(ub), len(cand), dtype=torch.bool, device=DEV); same[tgt_u, pos] = True
            L = L.masked_fill(same[tgt_u], -1e4)
            L[torch.arange(len(pos), device=DEV), pos] = (logits[tgt_u, pos])
            loss = Fn.cross_entropy(L, pos)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        log(f"ep {ep}: loss {tot / nb:.4f} ({time.time() - t0:.0f}s)")
    return net


@torch.no_grad()
def embed(net, lists):
    net.eval(); IV = net.items(); rng = np.random.default_rng(123); Us = []
    for b in range(0, N_USERS, 4096):
        H = torch.tensor(pad(lists[b:b + 4096], LCAP, rng), device=DEV); Us.append(net.users(H, IV))
    return torch.cat(Us).float().cpu().numpy(), IV.float().cpu().numpy()


def evaluate(U, V, lists, val, pop, k=200, chunk=2048):
    gt = val.groupby("user_id").item_id.apply(set).to_dict()
    Vt = torch.tensor(V, device=DEV); tail = pop <= 50
    h20 = h200 = t200 = d20 = dt = 0
    for b in range(0, N_USERS, chunk):
        S = torch.tensor(U[b:b + chunk], device=DEV) @ Vt.T
        for j, u in enumerate(range(b, min(b + chunk, N_USERS))):
            if len(lists[u]): S[j, torch.tensor(lists[u], device=DEV)] = -1e9
        top = S.topk(k, dim=1).indices.cpu().numpy()
        for j, u in enumerate(range(b, min(b + chunk, N_USERS))):
            g = gt.get(u)
            if not g: continue
            t = top[j]; h20 += len(g & set(t[:20])); h200 += len(g & set(t)); d20 += min(len(g), 20)
            gt_t = {i for i in g if tail[i]}; dt += len(gt_t); t200 += len(gt_t & set(t))
    return dict(R20=h20 / d20, R200=h200 / d20, tail_R200=t200 / max(dt, 1), n_tail_gt=dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=101)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train_df = load_train()
    fit, val = random_split(train_df, 0.1, seed=a.split)
    X, st, c3, pb, pop = item_inputs(fit)
    lists = user_lists(fit)
    torch.manual_seed(0)
    net = Tower(X, st, c3, pb).to(DEV)
    net = train(net, lists, pop, 1 if a.smoke else a.epochs)
    U, V = embed(net, lists)
    res = dict(split=a.split, epochs=a.epochs, tower=evaluate(U, V, lists, val, pop))
    log("tower", res["tower"])
    Z = np.load(CACHE / f"ials_512_600_100_30_r10seed{a.split}.npz")
    if "U" in Z.files:
        res["ials"] = evaluate(Z["U"].astype(np.float32), Z["V"].astype(np.float32), lists, val, pop)
        log("ials", res["ials"])
    tag = "smoke" if a.smoke else f"r{a.split}"
    np.save(CACHE / f"e096_U_{tag}.npy", U.astype(np.float16)); np.save(CACHE / f"e096_V_{tag}.npy", V.astype(np.float16))
    torch.save(net.state_dict(), OUT / f"tower_{tag}.pt")
    if "ials" in res:
        res["S1_pass"] = bool(res["tower"]["R20"] >= 0.030 and res["tower"]["tail_R200"] >= 1.2 * res["ials"]["tail_R200"])
    json.dump(res, open(OUT / f"s1_{tag}.json", "w"), indent=1)
    log(json.dumps(res))


if __name__ == "__main__":
    main()
