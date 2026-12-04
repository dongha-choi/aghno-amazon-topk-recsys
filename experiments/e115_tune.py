"""E115 (r103 only): file-neighbour kernel tuning on top of own-profile ce3. N = sum_v d^-p x_v (|d|<=K) / (pop+sh)^a ; score z(ce3)+w z(N)"""
import sys; from e102_lib import *; from e106_feats import C3; from e108_feats import make_B
from src.rerank_v4 import review_sim; from src.artifact import file_user_order
def kernel(K, p):
    o = file_user_order(); O = [k for k in range(-K, K + 1) if k]; pm = sp.csr_matrix((np.ones(N_USERS), (o, np.arange(N_USERS))), shape=(N_USERS, N_USERS))
    return (pm @ sp.diags([abs(k) ** -p for k in O], O, shape=(N_USERS, N_USERS), format="csr") @ pm.T).astype(np.float32).tocsr()
def zt(S, x): m = (x <= 0).float(); n = m.sum(1, keepdim=True); mu = (S * m).sum(1, keepdim=True) / n; sd = (((S - mu) ** 2 * m).sum(1, keepdim=True) / n).sqrt(); return (S - mu) / (sd + 1e-9)
if __name__ == "__main__":
    ev = Eval(103); X = ev.X.astype(np.float32).tocsr(); X.sort_indices(); c3 = C3(); B = make_B(c3, X, c3.time_gram(ev.fit).cpu(), review_sim(ev.fit)); del c3; torch.cuda.empty_cache()
    pop = torch.tensor(np.asarray(X.sum(0)).ravel(), dtype=torch.float32, device=DEV); ws = (0.05, 0.1, 0.15, 0.2, 0.3); cache = {}
    def run(cfgs):
        R = np.zeros((len(cfgs), len(ws)))
        Ns = [(kernel(K, p) @ X).astype(np.float32).tocsr() for K, p, a, sh in cfgs]; Ps = [(pop + sh).pow(-a) for K, p, a, sh in cfgs]
        for s0 in range(0, N_USERS, 1000):
            us = np.arange(s0, min(s0 + 1000, N_USERS)); x = torch.tensor(X[us].toarray(), device=DEV); v = torch.tensor(ev.V[us].toarray(), device=DEV); b = zt(x @ B, x)
            for j, (N, P) in enumerate(zip(Ns, Ps)):
                n = zt(torch.tensor(N[us].toarray(), device=DEV) * P, x)
                for k, w in enumerate(ws): R[j, k] += v.gather(1, (b + w * n).masked_fill(x > 0, -1e9).topk(20).indices).sum().item()
        return R / ev.nv
    best = (0,)
    def step(cfgs):
        global best
        for q in range(0, len(cfgs), 4):
            for c, r in zip(cfgs[q:q + 4], run(cfgs[q:q + 4])):
                print(c, np.round(r, 5), flush=True); k = int(r.argmax())
                if r[k] > best[0]: best = (float(r[k]), c, ws[k])
    step([(K, p, 0.0, 10.0) for K in (5, 10, 20, 50) for p in (0.0, 0.25, 0.5, 0.75)])
    K, p = best[1][:2]; step([(K, p, a, sh) for a in (0.15, 0.3, 0.5) for sh in (5.0, 30.0)])
    print("BEST", best); json.dump(dict(r103=best[0], K=best[1][0], p=best[1][1], a=best[1][2], sh=best[1][3], w=best[2]), open(ROOT / "experiments/e115_best.json", "w"))
