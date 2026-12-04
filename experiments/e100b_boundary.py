"""E100b: boundary lift (blend rank 11-50, r101, as E092) of (1) item clusteredness measured away from the user's file position
(+-200 excluded), (2) nearest-in-time holder: min over holders within +-10 of |t_vi - median t_u|, (3) number of holders within 1y in time,
(4) sequence run: longest chain of holders around u with gaps <= 5 (run mass, extends past +-10).
PRE-REGISTERED: continue a feature only if pooled 11-50 MH lift >= 1.2 and CI low > 1 (same bar as E092). Cells: rank band x holder count
in +-10 (1,2,3,4+) x nearest distance (1,2-3,4-10). Leak: fit only; val is outcome."""
import sys, json; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np, pandas as pd
import e030_eval as E, v2_judge as VJ
from e092_lk10_lift import mh
from src.data import load_train, N_USERS, N_ITEMS
from src.split import random_split
from src.artifact import file_user_order
tr = load_train(); fit, val = random_split(tr, 0.1, seed=101)
order = file_user_order(); pos = np.empty(N_USERS, int); pos[order] = np.arange(N_USERS)
med = fit.groupby("user_id").timestamp.median().reindex(range(N_USERS)).to_numpy()
by = {}
F = fit.assign(p=pos[fit.user_id]).sort_values(["item_id", "p"])
st = np.searchsorted(F.item_id.to_numpy(), np.arange(N_ITEMS + 1)); Fp, Ft = F.p.to_numpy(), F.timestamp.to_numpy()
parts = []
for f in ("AB", "BA"):
    k = pd.read_parquet(E.SC / f"lgb_fix_pnqw_s101_r1_{f}.parquet", columns=["user_id", "item_id"])
    k["b"] = VJ.comp(k, "lgb_fix_pnqw", 101, f, [1, 2]) + VJ.comp(k, "dine070sim_nb3", 101, f, [1, 2])
    k["r"] = k.groupby("user_id").b.rank(ascending=False, method="first"); parts.append(k[(k.r > 10) & (k.r <= 50)])
H = pd.concat(parts, ignore_index=True); vk = set((val.user_id.astype(np.int64) * N_ITEMS + val.item_id).tolist())
H["y"] = [int(x in vk) for x in (H.user_id.astype(np.int64) * N_ITEMS + H.item_id)]
n = len(H); cnt = np.zeros(n, int); dmin = np.full(n, 999); away = np.zeros(n); tm = np.zeros(n); near1 = np.zeros(n); run = np.zeros(n); far = np.zeros(n)
for q, (u, i) in enumerate(zip(H.user_id.to_numpy(), H.item_id.to_numpy())):
    a, b = st[i], st[i + 1]; p = Fp[a:b]; d = p - pos[u]; ad = np.abs(d); w = (ad <= 10) & (ad > 0); cnt[q] = w.sum()
    if not cnt[q]: continue
    dmin[q] = ad[w].min(); dt = np.abs(Ft[a:b][w] - med[u]) / 86400e3; tm[q] = -dt.min(); near1[q] = (dt < 365).sum()
    o = p[ad > 200]; g = np.diff(o); ng = len(o)
    away[q] = ((g <= 5).sum() + 0.5) / (max(ng - 1, 0) * 5 * max(ng, 1) / N_USERS + 0.5)
    j = np.searchsorted(p, pos[u]); L = j
    while L > 0 and (p[L] if L < len(p) and L != j else pos[u]) - p[L - 1] <= 5: L -= 1
    R = j
    while R < len(p) and p[R] - (p[R - 1] if R > j else pos[u]) <= 5: R += 1
    run[q] = R - L; far[q] = ((ad > 10) & (ad <= 50)).sum()
H["cnt"], H["dmin"] = cnt, dmin
for c, x in (("away", away), ("time", tm), ("near1y", near1), ("run", run), ("far11_50", far)): H[c] = x
print("rows", n, "holder rows", (cnt > 0).sum(), "hits", H.y[cnt > 0].sum(), "of", H.y.sum())
H = H[H.cnt > 0].copy(); H["band"] = pd.cut(H.r, [10, 20, 30, 50]); H["cc"] = H.cnt.clip(upper=4); H["dd"] = pd.cut(H.dmin, [0, 1, 3, 10])
res = {}
for c in ("away", "time", "near1y", "run", "far11_50"):
    res[c] = {"all": mh(H, c, ["band", "cc", "dd"]), **{str(b): mh(G, c, ["cc", "dd"]) for b, G in H.groupby("band", observed=True)}}
    for k, v in res[c].items(): print(f"{c:9s} {k:10s} lift {v['lift']:.2f} CI {v['ci95'][0]:.2f}-{v['ci95'][1]:.2f} hits {v['ht']}/{v['hb']}")
(ROOT / "experiments" / "e100").mkdir(exist_ok=True); json.dump(res, open(ROOT / "experiments" / "e100" / "lift.json", "w"), indent=1, default=float)
