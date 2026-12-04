"""E012: two quick base-model ideas (no ranker). Random split seed 42, all users, standalone R@20 / R@200.

(1) smooth  : artifact-smoothed CF. User profile x_u + beta * sum_{1<=|d|<=W} (1/|d|) x_v over file-order
              neighbours v (fit data only); seen filter = own history only.
              EASE(500): score = (x_u + beta*sum w x_v) B = s_u + beta*sum w s_v  (linear, so neighbour SCORES are
              smoothed); iALS: (p_u + beta*sum w p_v) V^T = s_u + beta*sum w s_v as well.
              Grid beta in {0.1, 0.3, 1.0} x W in {10, 20, 50}; beta = 0 is the no-artifact baseline.
(2) content : review-text content model. Item document = all review titles + texts of the item (locally ONLY the
              reviews of fit pairs: held-out pairs' reviews are never used). TF-IDF over item documents; user profile
              = mean of history item vectors; score = profile . item vector (ranking = cosine up to a per-user
              constant). Also: extra coverage vs the title TF-IDF candidates (E009 "content" source, top-50) and vs
              the whole E009 candidate union.
Run: python experiments/e012_quick.py smooth | content | all   [--ngram 1 2]
"""
import sys, json, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import scipy.sparse as sp
import importlib.util

from src.data import load_train, load_reviews, PROC, N_USERS, N_ITEMS
from src.split import random_split, to_gt
from src.metrics import recall_at_k
from src import cf, artifact as A, rerank as RR, rerank_v2 as R2

OUT = ROOT / "experiments" / "e012"
OUT.mkdir(exist_ok=True)
log = RR.log
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
train = load_train()
fit, val = random_split(train, 0.2, seed=42)
gt = to_gt(val)
X = cf.to_csr(fit)
BETAS, WS = [0.1, 0.3, 1.0], [10, 20, 50]


def evaluate(top, users=None):
    users = np.arange(N_USERS) if users is None else users
    p = {int(u): top[j].tolist() for j, u in enumerate(users) if u in gt}
    return recall_at_k(p, gt, 20), recall_at_k(p, gt, 200)


def topk_rows(S, k=200):
    part = np.argpartition(-S, k, axis=1)[:, :k]
    o = np.argsort(-np.take_along_axis(S, part, 1), axis=1, kind="stable")
    return np.take_along_axis(part, o, 1).astype(np.int32)


def smooth(rows, models=("ease", "ials")):
    order = A.file_user_order()
    Xo = X[order].tocsr()
    for model in models:
        t0 = time.time()
        S = np.empty((N_USERS, N_ITEMS), dtype=np.float32)  # rows in FILE ORDER
        if model == "ease":
            m = cf.EASE(500).fit(X)
            for s in range(0, N_USERS, 2048):
                S[s:s + 2048] = m.score(Xo[s:s + 2048], order[s:s + 2048])
            del m
        else:
            U, V = e5.ials_factors("seed42", fit)
            for s in range(0, N_USERS, 2048):
                S[s:s + 2048] = U[order[s:s + 2048]] @ V.T
        gc.collect()
        log(f"{model}: base scores ({time.time() - t0:.0f}s)")
        cfgs = [(0.0, 0)] + [(b, w) for w in WS for b in BETAS]
        tops = {c: np.empty((N_USERS, 200), dtype=np.int32) for c in cfgs}
        blk, Wmax = 1024, max(WS)
        for s in range(0, N_USERS, blk):
            e = min(N_USERS, s + blk)
            base = S[s:e]
            r, c = Xo[s:e].nonzero()
            sc = base.copy(); sc[r, c] = -np.inf
            tops[(0.0, 0)][s:e] = topk_rows(sc)
            acc = np.zeros_like(base)
            for d in range(1, Wmax + 1):
                for lo in (s - d, s + d):  # neighbours at distance d on the left / right of each row
                    a, b = max(lo, 0), min(lo + (e - s), N_USERS)
                    if b > a:
                        acc[a - lo:b - lo] += S[a:b] / d
                if d in WS:
                    for beta in BETAS:
                        sc = base + beta * acc
                        sc[r, c] = -np.inf
                        tops[(beta, d)][s:e] = topk_rows(sc)
        inv = np.empty(N_USERS, dtype=np.int64); inv[order] = np.arange(N_USERS)
        for (beta, w), T in tops.items():
            r20, r200 = evaluate(T[inv])  # back to user-id order
            rows.append(dict(part="smooth", model=model, beta=beta, W=w, r20=r20, r200=r200))
            log(json.dumps(rows[-1]))
        del S, tops; gc.collect()
        log(f"{model}: {(time.time() - t0) / 60:.1f} min")


def content(rows, ngram):
    t0 = time.time()
    from sklearn.feature_extraction.text import TfidfVectorizer
    rv = load_reviews(columns=["user_id", "item_id", "title", "text"])
    fk = set((fit.user_id.astype(np.int64) * N_ITEMS + fit.item_id).tolist())
    keep = np.isin(rv.user_id.to_numpy().astype(np.int64) * N_ITEMS + rv.item_id.to_numpy(), list(fk))
    vk = set((val.user_id.astype(np.int64) * N_ITEMS + val.item_id).tolist())
    leak = np.isin(rv.user_id.to_numpy()[keep].astype(np.int64) * N_ITEMS + rv.item_id.to_numpy()[keep], list(vk)).sum()
    assert leak == 0
    rv = rv[keep]
    log(f"reviews used: {len(rv):,} of {len(keep):,} (fit pairs only; held-out reviews used: {leak})")
    doc = (rv.title.fillna("") + " . " + rv.text.fillna("")).groupby(rv.item_id).agg(" ".join)
    docs = doc.reindex(np.arange(N_ITEMS)).fillna("").to_numpy()
    vec = TfidfVectorizer(sublinear_tf=True, min_df=3, max_df=0.5, stop_words="english", max_features=200_000,
                          ngram_range=tuple(ngram), dtype=np.float32)
    T = vec.fit_transform(docs).tocsr()
    log(f"TF-IDF {T.shape}, nnz {T.nnz:,}, items with no fit review {(T.getnnz(1) == 0).sum()} "
        f"({time.time() - t0:.0f}s)")
    Sim = np.empty((N_ITEMS, N_ITEMS), dtype=np.float32)
    TT = T.T.tocsc()
    for s in range(0, N_ITEMS, 1000):
        Sim[s:s + 1000] = (T[s:s + 1000] @ TT).toarray()
    del TT; gc.collect()
    log(f"item-item cosine ({time.time() - t0:.0f}s)")
    top = np.empty((N_USERS, 200), dtype=np.int32)
    for s in range(0, N_USERS, 2048):
        ub = np.arange(s, min(N_USERS, s + 2048))
        Sc = np.asarray(X[ub] @ Sim, dtype=np.float32)
        r, c = X[ub].nonzero(); Sc[r, c] = -np.inf
        top[ub] = topk_rows(Sc)
    del Sim; gc.collect()
    r20, r200 = evaluate(top)
    rows.append(dict(part="content", model=f"review TF-IDF ngram{tuple(ngram)}", r20=r20, r200=r200))
    log(json.dumps(rows[-1]))
    # title TF-IDF (E009 content source) for comparison and extra coverage
    tt = R2.content_topk(fit, R2.title_tfidf(), 200)
    r20t, r200t = evaluate(tt)
    rows.append(dict(part="content", model="title TF-IDF (E009 content source)", r20=r20t, r200=r200t))
    log(json.dumps(rows[-1]))
    n_val = len(val)
    vkeys = np.array(sorted(vk), dtype=np.int64)
    keys = lambda arr, k: (np.repeat(np.arange(N_USERS, dtype=np.int64), k) * N_ITEMS + arr[:, :k].ravel())
    title50 = keys(tt, 50)
    st = R2.ColStore(PROC / "cache" / "e009_local")
    union = st.user_id.to_numpy().astype(np.int64) * N_ITEMS + st.item_id.to_numpy()
    for k in (50, 200):
        rk = keys(top, k)
        hit = np.isin(rk, vkeys)
        extra_t = (hit & ~np.isin(rk, title50)).sum() / n_val
        new_u = ~np.isin(rk, union)
        extra_u = (hit & new_u).sum() / n_val
        rows.append(dict(part="content", model=f"review top-{k} coverage", r20=np.nan, r200=np.nan,
                         recall_at_k=hit.sum() / n_val, extra_vs_title50=extra_t, extra_vs_e009_union=extra_u,
                         new_pairs_per_user=new_u.sum() / N_USERS, new_pair_precision=(hit & new_u).sum() / new_u.sum()))
        log(json.dumps({k_: (round(v, 5) if isinstance(v, float) else v) for k_, v in rows[-1].items()}))
    log(f"content: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["smooth", "content", "all"])
    ap.add_argument("--ngram", type=int, nargs=2, default=[1, 1])
    ap.add_argument("--models", nargs="+", default=["ease", "ials"])
    ap.add_argument("--betas", type=float, nargs="+", default=BETAS)
    ap.add_argument("--ws", type=int, nargs="+", default=WS)
    a = ap.parse_args()
    BETAS[:], WS[:] = a.betas, a.ws
    rows = []
    t = time.time()
    if a.part in ("smooth", "all"):
        smooth(rows, a.models)
        sfx = "" if (a.betas == [0.1, 0.3, 1.0] and a.ws == [10, 20, 50]) else "_" + "_".join(
            [*a.models, "b" + "-".join(map(str, a.betas)), "w" + "-".join(map(str, a.ws))])
        pd.DataFrame(rows).to_csv(OUT / f"e012_smooth{sfx}.csv", index=False)
    if a.part in ("content", "all"):
        n0 = len(rows)
        content(rows, a.ngram)
        pd.DataFrame(rows[n0:]).to_csv(OUT / f"e012_content_ngram{a.ngram[0]}{a.ngram[1]}.csv", index=False)
    log(f"total {(time.time() - t) / 60:.1f} min")
