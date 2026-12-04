"""E015: E014 integrated pipeline (src/rerank_v4.py) + E013 embedding signals (item_meta pretrained encoders).

Differences from rerank_v4 (rerank_v4.py itself is unchanged):
  candidates : + bge knn10_c top-100 (BIT_BGE)
               + clip knn20_c top-50 (BIT_CLIP) only if its extra coverage over (E009 + UserKNN + review + bge)
                 on the local scope is >= CLIP_MIN_EXTRA; the local decision is reused for the full scope
  features   : EMB_FEATS replace E014's emb_<name>_cos/max/mean (which are NOT computed here)
                 emb_bge_knn20     item-kNN score: sum over history of centred-cosine sims, K=20 neighbours per item
                 emb_clip_knn20    same with CLIP image embeddings (items without an image: zero row)
                 emb_bge_meanc_cos cosine(mean of centred history embeddings, centred item embedding)
  Embeddings come from item_meta only (experiments/e013_embed.py, data/processed/emb/{bge,clip}.npy), so local and
  full scopes use the same item matrices; only the user histories differ (fit pairs vs whole train).
Store: data/processed/cache/e015_<scope>/ (same layout as rerank_v4, MergedStore reused).
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import cf, rerank as RR, rerank_v2 as R2, rerank_v3 as R3, rerank_v4 as R4, ranker as RK
from .artifact import file_user_order
from .data import N_USERS, N_ITEMS, PROC

log = RR.log
EMB_DIR = PROC / "emb"
BIT_UKNN, BIT_REVIEW = R4.BIT_UKNN, R4.BIT_REVIEW
BIT_BGE = BIT_REVIEW << 1
BIT_CLIP = BIT_REVIEW << 2
EMB_BITS = BIT_BGE | BIT_CLIP
ART_BITS = R4.ART_BITS
EMB_FEATS = ["emb_bge_knn20", "emb_clip_knn20", "emb_bge_meanc_cos"]
BGE_CAND = dict(name="bge", K=10, n=100)
CLIP_CAND = dict(name="clip", K=20, n=50)
CLIP_MIN_EXTRA = 0.003
MergedStore = R4.MergedStore


# ---------------------------------------------------------------- embeddings (GPU)
class Emb:
    """Centred item embeddings + item-kNN weight matrices on the GPU (E013 'knnK_c' / 'mean_c')."""

    def __init__(self, hist):
        import torch
        self.torch, self.dev = torch, "cuda"
        assert torch.cuda.is_available(), "E015 embedding features need CUDA (computed on the GPU)"
        X = cf.to_csr(hist).tocoo()
        self.ut = torch.tensor(X.row, device=self.dev, dtype=torch.int64)
        self.it = torch.tensor(X.col, device=self.dev, dtype=torch.int64)
        self.Ec, self.W = {}, {}

    def centred(self, name):
        if name not in self.Ec:
            F = self.torch.nn.functional
            E = self.torch.tensor(np.load(EMB_DIR / f"{name}.npy"), device=self.dev)
            has = E.norm(dim=1) > 0
            self.Ec[name] = F.normalize(self.torch.where(has[:, None], E - E[has].mean(0), 0), dim=1)
        return self.Ec[name]

    def knn(self, name, K):
        if (name, K) not in self.W:
            M = self.centred(name)
            S = M @ M.T
            S.fill_diagonal_(0)
            v, ix = self.torch.topk(S, K, dim=1)
            del S
            self.W[(name, K)] = self.torch.zeros(N_ITEMS, N_ITEMS, device=self.dev).scatter_(1, ix, v.clamp_min(0))
        return self.W[(name, K)]

    def _batches(self, users, batch=2048):
        for s in range(0, len(users), batch):
            ub = users[s:s + batch]
            lo, hi = int(ub[0]), int(ub[-1]) + 1
            m = (self.ut >= lo) & (self.ut < hi)
            pos = self.torch.full((hi - lo,), -1, dtype=self.torch.int64, device=self.dev)
            pos[self.torch.tensor(ub - lo, device=self.dev)] = self.torch.arange(len(ub), device=self.dev)
            r = pos[self.ut[m] - lo]; keep = r >= 0
            yield ub, r[keep], self.it[m][keep]

    def knn_scores(self, name, K, users):
        """Yields (users batch, dense score tensor, seen rows, seen cols); users sorted."""
        W = self.knn(name, K)
        for ub, r, c in self._batches(users):
            Xb = self.torch.sparse_coo_tensor(self.torch.stack([r, c]), self.torch.ones(len(r), device=self.dev),
                                              (len(ub), N_ITEMS))
            yield ub, self.torch.sparse.mm(Xb, W), r, c

    def topk(self, name, K, n, users):
        out = np.empty((len(users), n), dtype=np.int32)
        s = 0
        for ub, S, r, c in self.knn_scores(name, K, users):
            S[r, c] = -self.torch.inf
            out[s:s + len(ub)] = self.torch.topk(S, n, dim=1).indices.cpu().numpy()
            s += len(ub)
        return out

    def row_feats(self, uu, ii, users):
        """EMB_FEATS for merged rows (uu sorted by user, every uu in users)."""
        torch = self.torch
        out = {f: np.zeros(len(uu), np.float32) for f in EMB_FEATS}
        bounds = np.searchsorted(uu, np.arange(N_USERS + 1))

        def rows(ub):
            a, b = bounds[ub[0]], bounds[ub[-1] + 1]
            return a, b, torch.tensor(np.searchsorted(ub, uu[a:b]), device=self.dev), \
                torch.tensor(ii[a:b].astype(np.int64), device=self.dev)

        for name, f in (("bge", "emb_bge_knn20"), ("clip", "emb_clip_knn20")):
            for ub, S, _, _ in self.knn_scores(name, 20, users):
                a, b, lu, li = rows(ub)
                out[f][a:b] = S[lu, li].cpu().numpy()
        Ec = self.centred("bge")
        for ub, r, c in self._batches(users):
            P = torch.zeros(len(ub), Ec.shape[1], device=self.dev).index_add_(0, r, Ec[c])
            P = torch.nn.functional.normalize(P, dim=1)
            a, b, lu, li = rows(ub)
            out["emb_bge_meanc_cos"][a:b] = (P[lu] * Ec[li]).sum(1).cpu().numpy()
        return out

    def free(self):
        self.Ec.clear(); self.W.clear()
        self.torch.cuda.empty_cache()


def _keys(users, arr):
    return np.repeat(users.astype(np.int64), arr.shape[1]) * N_ITEMS + arr.ravel()


# ---------------------------------------------------------------- build (rerank_v4.build_scope + embedding sources)
def build_scope(out, hist, users, base_path, ials_UV, scale, val=None, include_clip=None):
    """Merged candidates + features for `users` (sorted). val: held-out pairs (local scope) for labels and the CLIP
    candidate decision. include_clip: None = decide here (needs val), True/False = reuse a decision."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X = cf.to_csr(hist)
    order = file_user_order()
    rank = np.empty(N_USERS, dtype=np.int64); rank[order] = np.arange(N_USERS)
    B = R2.ColStore(base_path)
    bu = B.user_id.to_numpy(); b = np.searchsorted(bu, np.arange(N_USERS + 1))
    bidx = np.concatenate([np.arange(b[u], b[u + 1]) for u in users])
    bkey = bu[bidx].astype(np.int64) * N_ITEMS + B.item_id.to_numpy()[bidx]
    log(f"[{out.name}] base rows {len(bidx):,} ({len(bidx) / len(users):.0f}/user)")

    # ---- new candidates
    Sim = R4.review_sim(hist)
    emb = Emb(hist)
    cand = {}
    t = time.time()
    cand[BIT_UKNN] = R3.uknn_topk(X, users, RK.UKNN_K, RK.UKNN_N)
    cand[BIT_REVIEW] = R4.review_topk(X, Sim, users)
    cand[BIT_BGE] = emb.topk(BGE_CAND["name"], BGE_CAND["K"], BGE_CAND["n"], users)
    clip = emb.topk(CLIP_CAND["name"], CLIP_CAND["K"], CLIP_CAND["n"], users)
    emb.W.pop((BGE_CAND["name"], BGE_CAND["K"]), None)  # GPU memory: K=10 matrix only for candidates
    log(f"  candidate lists uknn/review/bge/clip ({time.time() - t:.0f}s)")
    decision = {}
    if val is not None:
        vk = np.unique(val.user_id.to_numpy().astype(np.int64) * N_ITEMS + val.item_id.to_numpy())
        n_val = int(np.isin(val.user_id.to_numpy(), users).sum())
        prev = bkey
        for name, bit in (("uknn", BIT_UKNN), ("review", BIT_REVIEW), ("bge", BIT_BGE)):
            k = _keys(users, cand[bit])
            decision[f"extra_{name}"] = float((np.isin(k, vk) & ~np.isin(k, prev)).sum() / n_val)
            decision[f"new_per_user_{name}"] = float((~np.isin(k, prev)).sum() / len(users))
            prev = np.union1d(prev, k)
        ck = _keys(users, clip)
        bk = _keys(users, cand[BIT_BGE])
        decision.update(
            clip_in_bge=float(np.isin(ck, bk).mean()),                    # share of clip candidates already in bge top-100
            clip_extra_vs_bge_only=float((np.isin(ck, vk) & ~np.isin(ck, bk)).sum() / n_val),
            clip_extra=float((np.isin(ck, vk) & ~np.isin(ck, prev)).sum() / n_val),
            clip_new_per_user=float((~np.isin(ck, prev)).sum() / len(users)),
            coverage_before_clip=float(np.isin(prev, vk).sum() / n_val), n_val=n_val, threshold=CLIP_MIN_EXTRA)
        if include_clip is None:
            include_clip = decision["clip_extra"] >= CLIP_MIN_EXTRA
    assert include_clip is not None, "full scope: pass the local CLIP decision"
    decision["include_clip"] = bool(include_clip)
    (out / "cand_decision.json").write_text(json.dumps(decision, indent=1))
    log(f"  candidate decision: {json.dumps(decision)}")
    if include_clip:
        cand[BIT_CLIP] = clip
    keys, bits = [], []
    for bit, arr in cand.items():
        keys.append(_keys(users, arr))
        bits.append(np.full(arr.size, bit, np.int32))
    keys = np.concatenate(keys); bits = np.concatenate(bits)
    o = np.argsort(keys, kind="stable"); keys, bits = keys[o], bits[o]
    uk, st = np.unique(keys, return_index=True); ubits = np.bitwise_or.reduceat(bits, st)
    in_base = np.isin(uk, bkey)
    log(f"  new candidates: uknn+review+emb {len(uk):,}, not in base {(~in_base).sum():,} "
        f"({(~in_base).sum() / len(users):.1f}/user)")
    del keys, bits, cand, clip; gc.collect()
    src_b = B.src.to_numpy()[bidx].astype(np.int32)
    pos = np.searchsorted(bkey, uk[in_base]); src_b[pos] |= ubits[in_base]
    nkey = uk[~in_base]; nsrc = ubits[~in_base]
    mkey = np.concatenate([bkey, nkey])
    o = np.argsort(mkey, kind="stable")
    M = {"user_id": (mkey[o] // N_ITEMS).astype(np.int32), "item_id": (mkey[o] % N_ITEMS).astype(np.int32),
         "src": np.concatenate([src_b, nsrc])[o],
         "base_idx": np.concatenate([bidx, np.full(len(nkey), -1)])[o].astype(np.int64),
         "new_idx": np.concatenate([np.full(len(bidx), -1), np.arange(len(nkey))])[o].astype(np.int64)}
    for k, v in M.items():
        np.save(out / f"{k}.npy", v)
    uu, ii = M["user_id"], M["item_id"]
    P = pd.DataFrame({"user_id": (nkey // N_ITEMS).astype(np.int32), "item_id": (nkey % N_ITEMS).astype(np.int32)})
    pu, pi = P.user_id.to_numpy(), P.item_id.to_numpy(); p_users = np.unique(pu)
    if val is not None:
        lab = np.isin(mkey[o], vk).astype(np.int8)
        np.save(out / "label.npy", lab)
        log(f"  labels: {lab.sum():,} positives in merged rows")
    del mkey, o; gc.collect()

    # ---- CF features: E009 rank/z for new pairs; smoothed EASE / iALS rank/z for all merged rows (as rerank_v4)
    for name, mk in RR.cf_models(ials_UV).items():
        t = time.time()
        if name in R4.SMOOTH:
            S_o = R4.file_order_scores(name, X, order, ials_UV)
            P[f"{name}_rank"], P[f"{name}_z"] = R3.score_features(R4.score_gen(S_o, rank, X, p_users), pu, pi, p_users)
            beta, W = R4.SMOOTH[name]
            r_, z_ = R3.score_features(R4.score_gen(S_o, rank, X, users, beta, W), uu, ii, users)
            np.save(out / f"s{name}_rank.npy", r_); np.save(out / f"s{name}_z.npy", z_)
            del S_o, r_, z_
        else:
            m = mk(X)
            P[f"{name}_rank"], P[f"{name}_z"] = R3.score_features(R3.cf_model_scores(m, X, p_users), pu, pi, p_users)
            del m
        gc.collect()
        log(f"  {name}: rank/z (new pairs){' + smoothed (all rows)' if name in R4.SMOOTH else ''} ({time.time() - t:.0f}s)")
    RR.add_artifact_features(P, hist, order, scale)
    RR.add_item_content_user_features(P, hist, scale)
    R2.add_vector_features(P, hist, order, ials_UV)
    R2.add_dup_partner(P, hist, R2.dup_text_pairs())
    for c in R4.E009_COLS:
        np.save(out / f"new__{c}.npy", P[c].to_numpy().astype(np.float32))
    del P; gc.collect()

    # ---- merged-row features
    t = time.time()
    for c, v in R3.time_features(uu, ii, hist).items():
        np.save(out / f"{c}.npy", v)
    r_, z_ = R3.score_features(R3.uknn_scores(X, users, RK.UKNN_K), uu, ii, users)
    np.save(out / "uknn_rank.npy", r_); np.save(out / "uknn_z.npy", z_)
    hist_items = hist.groupby("user_id")["item_id"].apply(np.array)
    for c, v in zip(R4.REVIEW_FEATS, R4.profile_feats(uu, ii, hist_items, Sim, lambda h, c: Sim[np.ix_(h, c)])):
        np.save(out / f"{c}.npy", v)
    del Sim; gc.collect()
    te = time.time()
    for c, v in emb.row_feats(uu, ii, users).items():
        np.save(out / f"{c}.npy", v)
    emb.free()
    log(f"  embedding features {EMB_FEATS} ({time.time() - te:.0f}s)")
    ms = MergedStore(out, base_path)
    nbc = ms.frame(["nb_cos"]).nb_cos.to_numpy()
    np.save(out / "nb_pct.npy", R3.within_user_pct(uu, nbc))
    (out / "COMPLETE").write_text(f"{len(uu)} rows, {len(users)} users\n")
    log(f"  merged-row features ({time.time() - t:.0f}s); [{out.name}] done: {len(uu):,} rows ({time.time() - t0:.0f}s)")
    return MergedStore(out, base_path)


# ---------------------------------------------------------------- configs
def feature_sets(no_artifact=False, no_emb=False):
    """baseline = E011 (b); e015 = + review + smoothed CF (E014) + embeddings (E013) unless no_emb."""
    base = list(RK.DEFAULT_FEATS)
    full = base + R4.REVIEW_FEATS + R4.SMOOTH_FEATS + ([] if no_emb else EMB_FEATS)
    if no_artifact:
        base = [f for f in base if f not in R4.ARTIFACT_FEATS]
        full = [f for f in full if f not in R4.ARTIFACT_FEATS]
    return base, full


def row_mask(src, config, no_artifact=False, no_emb=False):
    m = np.ones(len(src), bool)
    if config == "baseline":
        m &= (src & ~(BIT_REVIEW | EMB_BITS)) != 0   # E009 + UserKNN rows only
    elif no_emb:
        m &= (src & ~EMB_BITS) != 0                  # = E014 candidate set
    if no_artifact:
        m &= (src & ~ART_BITS) != 0
    return m
