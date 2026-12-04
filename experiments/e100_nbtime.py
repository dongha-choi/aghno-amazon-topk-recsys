"""E100: neighbour-review-time / neighbour-similarity / clusteredness features (artifact 2nd generation; off switch: do not pass --nbt).
For candidate (u, i): holders v = file neighbours (1 <= |d| <= 50) with i in the store's OWN history of v; t_vi = v's review time.
  nt_min10 / nt_min50   min |t_vi - median t_u| (years), holders within +-10 / +-50 (NaN if none)
  nt_k10 / nt_k50       sum (1/d) exp(-|t_vi - median t_u| / 1y)
  nt_act10 / nt_actk50  min over holders (+-10) of |t_vi - nearest own event of u| (y) ; sum (1/d) exp(-that / 60d)
  nv_max10 / nv_sum50   max iALS user cosine(u, v) over holders +-10 ; sum (1/d) max(cos, 0) over +-50
  na_away               item's adjacent-holder pairs (gap <= 5) away from u (+-200) over expectation, smoothed (log)
Leak: only the store's own history (its pairs, times) and the iALS factors fitted on it. Hold-out pairs/labels are never read.
  python experiments/e100_nbtime.py r101 n101 ...  -> cache/e100_nbt_<store>/
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, pandas as pd
from src.artifact import file_user_order
from src.data import PROC, N_USERS, N_ITEMS, load_train
from e063_simfeat import store_and_hist
CACHE = PROC / "cache"; W = 50; Y = 365.25 * 86400e3
NBT_FEATS = ["nt_min10", "nt_min50", "nt_k10", "nt_k50", "nt_act10", "nt_actk50", "nv_max10", "nv_sum50", "na_away"]


def ials_tag(name):
    if name in ("s42", "s7"): return {"s42": "seed42", "s7": "seed7"}[name]
    if name.startswith("r1"): return f"r10seed{name[1:]}"
    if name.startswith("n1"): return f"e030n{name[1:]}"
    return "full"


def build(name, train):
    d = CACHE / f"e100_nbt_{name}"
    if (d / "COMPLETE").exists(): return
    d.mkdir(parents=True, exist_ok=True); t0 = time.time()
    ms, hist = store_and_hist(name, train); hist = hist.sort_values(["user_id", "timestamp"])
    order = file_user_order(); pos = np.empty(N_USERS, np.int64); pos[order] = np.arange(N_USERS)
    hu, hi, ht = hist.user_id.to_numpy(np.int64), hist.item_id.to_numpy(np.int64), hist.timestamp.to_numpy(np.float64) / Y
    ptr = np.searchsorted(hu, np.arange(N_USERS + 1)); med = pd.Series(ht).groupby(hu).median().reindex(range(N_USERS)).to_numpy()
    tk = np.sort(hu * 1000.0 + ht)                                 # own events, per-user blocks (years since 1970 < 1000)
    U = np.load(CACHE / f"ials_512_600_100_30_{ials_tag(name)}.npz")["U"].astype(np.float32); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
    u_all, i_all = np.asarray(ms.user_id, np.int64), np.asarray(ms.item_id, np.int64); R = len(u_all)
    ub = np.searchsorted(u_all, np.arange(N_USERS + 1)); assert (np.diff(u_all) >= 0).all()
    O = {f: np.full(R, np.nan if f in ("nt_min10", "nt_min50", "nt_act10", "nv_max10") else 0.0, np.float32) for f in NBT_FEATS}
    offs = np.array([o for o in range(-W, W + 1) if o])
    for c0 in range(0, N_USERS, 1000):
        us = np.arange(c0, min(c0 + 1000, N_USERS)); uu = np.repeat(us, len(offs)); dd = np.tile(offs, len(us))
        q = pos[uu] + dd; ok = (q >= 0) & (q < N_USERS); uu, dd = uu[ok], dd[ok]; vv = order[q[ok]]
        n = ptr[vv + 1] - ptr[vv]; rep = np.repeat(np.arange(len(vv)), n)
        idx = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(ptr[vv], n)
        eu, ed, ei, et = uu[rep], np.abs(dd[rep]), hi[idx], ht[idx]
        cos = (U[uu] * U[vv]).sum(1)[rep]
        a, b = ub[us[0]], ub[us[-1] + 1]; rk = u_all[a:b] * N_ITEMS + i_all[a:b]
        so = np.argsort(rk); rks = rk[so]; ek = eu * N_ITEMS + ei; j = np.minimum(np.searchsorted(rks, ek), len(rks) - 1); hit = rks[j] == ek
        row = so[j[hit]]; eu, ed, et, cos = eu[hit], ed[hit], et[hit], cos[hit]
        dt = np.abs(et - med[eu]); x = eu * 1000.0 + et; jj = np.searchsorted(tk, x)
        lo = np.where(jj > 0, np.abs(x - tk[np.maximum(jj - 1, 0)]), 9e9); hi2 = np.abs(tk[np.minimum(jj, len(tk) - 1)] - x); act = np.minimum(lo, hi2)
        m10 = ed <= 10; L = b - a; w = 1.0 / ed
        def mn(v, m, out, f=np.minimum):
            z = np.full(L, np.inf); f.at(z, row[m], v[m]); z[np.isinf(z)] = np.nan; O[out][a:b] = z
        mn(dt, m10, "nt_min10"); mn(dt, np.ones(len(dt), bool), "nt_min50"); mn(act, m10, "nt_act10")
        z = np.full(L, -np.inf); np.maximum.at(z, row[m10], cos[m10]); z[np.isinf(z)] = np.nan; O["nv_max10"][a:b] = z
        bc = lambda v, m=slice(None): np.bincount(row[m], v[m], minlength=L)
        O["nt_k10"][a:b] = bc(w * np.exp(-dt), m10); O["nt_k50"][a:b] = bc(w * np.exp(-dt))
        O["nt_actk50"][a:b] = bc(w * np.exp(-act / (60 / 365.25))); O["nv_sum50"][a:b] = bc(w * np.maximum(cos, 0))
    # clusteredness away from u
    o = np.lexsort((pos[hu], hi)); fi, fp = hi[o], pos[hu][o]; adj = (fi[1:] == fi[:-1]) & (fp[1:] - fp[:-1] <= 5)
    pk = fi[:-1][adj] * N_USERS + fp[:-1][adj]; hk = fi * N_USERS + fp; pu = pos[u_all]
    cnt = lambda K, l, h: np.searchsorted(K, i_all * N_USERS + h, "right") - np.searchsorted(K, i_all * N_USERS + l, "left")
    lo, hi_ = np.maximum(pu - 200, 0), np.minimum(pu + 200, N_USERS - 1)
    pairs = cnt(pk, 0, N_USERS - 1) - cnt(pk, lo, hi_); nh = cnt(hk, 0, N_USERS - 1) - cnt(hk, lo, hi_)
    O["na_away"][:] = np.log((pairs + 0.5) / (np.maximum(nh - 1, 0) * 5.0 * nh / N_USERS + 0.5))
    for f, v in O.items(): np.save(d / f"{f}.npy", v.astype(np.float32))
    (d / "COMPLETE").touch(); print(name, f"{R:,} rows {time.time() - t0:.0f}s nan(nt_min10) {np.isnan(O['nt_min10']).mean():.3f} mean k50 {O['nt_k50'].mean():.4f}", flush=True)


if __name__ == "__main__":
    tr = load_train()
    for s in sys.argv[1:]: build(s, tr)
