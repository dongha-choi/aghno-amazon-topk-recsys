"""E004: deeper Ordering Artifact analysis (train_reviews.jsonl row order).

(a) block-boundary effect: does user A's LAST item (in file order) appear in the NEXT user B's items more often
    than A's other items? and B's FIRST item in A?
(b) within-block item order: Spearman correlation of position-in-block with item_id, timestamp, rating, popularity,
    and whether the item is shared with the previous / next user.
(c) runs: maximal stretches of consecutive users (file order) that all contain one common item; length distribution
    vs a random user order, and whether "gap filling" (item held by both left and right neighbours) recovers
    held-out items of the random local split.
(d) item_id assignment order vs popularity, time, category, Date First Available, first appearance in the file.
Run: python experiments/e004_artifact_deep.py
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

from src.data import load_train, load_reviews, load_item_meta, N_USERS, N_ITEMS
from src.split import random_split
from src.cf import to_csr

rng = np.random.default_rng(0)
train = load_train()
rv = load_reviews(columns=["user_id", "item_id"]).merge(train, on=["user_id", "item_id"], how="left")
assert rv.rating.notna().all()
pop = np.bincount(train.item_id, minlength=N_ITEMS)
rv["pop"] = pop[rv.item_id]

# user blocks (run = maximal stretch of identical user_id). 4 users are split in 2 runs; use runs as blocks.
rv["block"] = (rv.user_id != rv.user_id.shift()).cumsum() - 1
rv["pos"] = rv.groupby("block").cumcount()
rv["blen"] = rv.groupby("block")["item_id"].transform("size")
blocks = rv.groupby("block").agg(user=("user_id", "first"))
user_items = train.groupby("user_id")["item_id"].apply(set).to_dict()
blk_items = rv.groupby("block")["item_id"].apply(list).to_dict()
blk_user = blocks.user.to_numpy()
nb = len(blk_user)


def h(t):
    print("\n" + "=" * 8, t, "=" * 8)


# ---------------------------------------------------------------- (a) boundary
h("(a) block boundary")
res = {k: [] for k in ["last_in_next", "other_in_next", "first_in_prev", "other_in_prev", "rand_last_in_next"]}
perm = rng.permutation(nb)
for b in range(nb - 1):
    A, B = blk_items[b], blk_items[b + 1]
    if blk_user[b] == blk_user[b + 1]:
        continue
    SA, SB = set(A), user_items[blk_user[b + 1]]
    res["last_in_next"].append(A[-1] in SB)
    res["other_in_next"].extend(x in SB for x in A[:-1])
    res["first_in_prev"].append(B[0] in SA)
    res["other_in_prev"].extend(x in SA for x in B[1:])
    # null: last item of a random block vs the next block
    R = blk_items[perm[b]]
    res["rand_last_in_next"].append(R[-1] in SB)
for k, v in res.items():
    print(f"{k:18s} {np.mean(v):.4f}  (n={len(v)})")
# position profile: P(item at relative position p of A is in next user's items), and in prev user's items
prof = []
for b in range(1, nb - 1):
    A = blk_items[b]
    if blk_user[b] in (blk_user[b - 1], blk_user[b + 1]):
        continue
    SN, SP = user_items[blk_user[b + 1]], user_items[blk_user[b - 1]]
    L = len(A)
    for i, x in enumerate(A):
        prof.append((i, L - 1 - i, x in SN, x in SP))
prof = pd.DataFrame(prof, columns=["from_start", "from_end", "in_next", "in_prev"])
print("P(in next user) by distance from block END:",
      prof.groupby(prof.from_end.clip(upper=5))["in_next"].mean().round(4).to_dict())
print("P(in prev user) by distance from block START:",
      prof.groupby(prof.from_start.clip(upper=5))["in_prev"].mean().round(4).to_dict())

# ---------------------------------------------------------------- (b) within-block order
h("(b) within-block order")
rv["rel"] = rv.pos / (rv.blen - 1)
prev_items = {b: user_items[blk_user[b - 1]] if b > 0 else set() for b in range(nb)}
next_items = {b: user_items[blk_user[b + 1]] if b < nb - 1 else set() for b in range(nb)}
rv["in_prev"] = [i in prev_items[b] for b, i in zip(rv.block, rv.item_id)]
rv["in_next"] = [i in next_items[b] for b, i in zip(rv.block, rv.item_id)]


def within_corr(col):
    # mean of per-block Spearman(pos, col) over blocks with >= 5 rows and non-constant col
    r = []
    for _, g in rv.groupby("block"):
        if len(g) >= 5 and g[col].nunique() > 1:
            r.append(spearmanr(g.pos, g[col]).statistic)
    r = np.array(r)
    return np.nanmean(r), np.nanmean(r > 0), len(r)


for col in ["item_id", "timestamp", "rating", "pop", "in_prev", "in_next"]:
    m, fpos, n = within_corr(col)
    print(f"pos vs {col:9s}: mean per-block Spearman {m:+.4f} | share of blocks with rho>0 {fpos:.3f} | n={n}")
# is the block sorted by any key? fraction of blocks fully monotone
for col in ["item_id", "timestamp"]:
    mono = rv.groupby("block")[col].apply(lambda s: s.is_monotonic_increasing or s.is_monotonic_decreasing)
    print(f"blocks monotone in {col}: {mono.mean():.4f}")

# ---------------------------------------------------------------- (c) runs of a common item
h("(c) runs of consecutive users sharing one item")
first = rv.groupby("user_id")["file_pos"].min().sort_values()
file_order = first.index.to_numpy()
X = to_csr(train)


def run_lengths(order):
    Xo = X[order].tocsc()
    lens = []
    for j in range(N_ITEMS):
        r = np.sort(Xo.indices[Xo.indptr[j]:Xo.indptr[j + 1]])
        if len(r) < 2:
            continue
        brk = np.flatnonzero(np.diff(r) != 1)
        seg = np.diff(np.concatenate([[0], brk + 1, [len(r)]]))
        lens.extend(seg[seg >= 2])
    return np.array(lens)


for name, order in {"file": file_order, "random": rng.permutation(N_USERS)}.items():
    L = run_lengths(order)
    vc = pd.Series(L).value_counts().sort_index()
    print(f"{name:6s} #runs(len>=2)={len(L):6d}  len2={vc.get(2,0)} len3={vc.get(3,0)} len4={vc.get(4,0)} "
          f"len5+={int((L>=5).sum())}  max={L.max() if len(L) else 0}")

# gap filling on the random local split: user u lacks item i in fit, but some user within w on the left AND some
# user within w on the right (file order) have i in fit -> predict i for u.
fit, val = random_split(train, 0.2, seed=42)
def shift(M, s):
    """row r of result = row r-s of M (s>0: neighbour on the left/earlier), zero padded."""
    Z = sp.csr_matrix((abs(s), N_ITEMS), dtype=np.float32)
    return sp.vstack([Z, M[:-s]]).tocsr() if s > 0 else sp.vstack([M[-s:], Z]).tocsr()


def binar(M):
    M = M.tocsr(); M.data[:] = 1; M.eliminate_zeros(); return M


def drop_seen(G, F):
    G = binar(G); G = G - G.multiply(F); G.eliminate_zeros(); return binar(G)


def gap_fill(order, w):
    F = to_csr(fit)[order].tocsr(); V = to_csr(val)[order].tocsr()
    left = binar(sum(shift(F, s) for s in range(1, w + 1)))
    right = binar(sum(shift(F, -s) for s in range(1, w + 1)))
    gap = drop_seen(left.multiply(right), F)
    one = drop_seen(shift(F, 1) + shift(F, -1), F)
    return gap, one, V


fit, val = random_split(train, 0.2, seed=42)
n_val = len(val)
for name, order in {"file": file_order, "random": rng.permutation(N_USERS)}.items():
    for w in ([1, 2, 3, 5] if name == "file" else [1, 3]):
        gap, one, V = gap_fill(order, w)
        hit = gap.multiply(V).sum()
        print(f"[{name:6s}] gap-fill w={w}: cand/user {gap.sum()/N_USERS:.3f} | precision {hit/max(gap.sum(),1):.4f} | "
              f"recall(held-out) {hit/n_val:.4f} | users with >=1 cand {np.mean(np.diff(gap.indptr)>0):.3f}")
    print(f"[{name:6s}] one-sided w=1 (left OR right): cand/user {one.sum()/N_USERS:.2f} | "
          f"precision {one.multiply(V).sum()/one.sum():.4f} | recall {one.multiply(V).sum()/n_val:.4f}")
# precision of gap-fill by run context: item held by k consecutive users on each side (w=1 only, file order)
F = to_csr(fit)[file_order].tocsr(); V = to_csr(val)[file_order].tocsr()
L2 = binar(shift(F, 1).multiply(shift(F, 2))); R2 = binar(shift(F, -1).multiply(shift(F, -2)))
for nm, G in {"L1&R1": shift(F, 1).multiply(shift(F, -1)), "L2&R2 (both sides 2 deep)": L2.multiply(R2),
              "L1&R1 but not L2/R2": binar(shift(F, 1).multiply(shift(F, -1))) - binar(shift(F, 1).multiply(shift(F, -1))).multiply(binar(L2 + R2))}.items():
    G = drop_seen(G, F)
    print(f"  {nm:28s}: cand/user {G.sum()/N_USERS:.4f} precision {G.multiply(V).sum()/max(G.sum(),1):.4f}")

# ---------------------------------------------------------------- (d) item_id order
h("(d) item_id assignment order")
meta = load_item_meta(columns=["item_id", "categories", "details", "store", "price", "rating_number"])
it = pd.DataFrame({"item_id": np.arange(N_ITEMS), "pop": pop})
g = train.groupby("item_id")["timestamp"]
it["t_first"] = g.min().reindex(it.item_id).to_numpy()
it["t_median"] = g.median().reindex(it.item_id).to_numpy()
it["file_first"] = rv.groupby("item_id")["file_pos"].min().reindex(it.item_id).to_numpy()
it = it.merge(meta, on="item_id")
it["dfa"] = pd.to_datetime(it.details.apply(lambda s: json.loads(s).get("Date First Available") if s else None),
                           format="%B %d, %Y", errors="coerce")
it["dfa"] = it.dfa.astype("int64").where(it.dfa.notna())
it["cat2"] = it.categories.apply(lambda s: (json.loads(s) + [None, None])[1])
for col in ["pop", "rating_number", "t_first", "t_median", "dfa", "price", "file_first"]:
    s = it[["item_id", col]].dropna()
    print(f"Spearman(item_id, {col:13s}) = {spearmanr(s.item_id, s[col]).statistic:+.4f}  (n={len(s)})")
print("mean item_id by top-level category (uniform would be ~9773):")
print(it.groupby("cat2")["item_id"].agg(["mean", "size"]).sort_values("size", ascending=False).head(8).round(0).to_string())
# store clustering: are items of the same store close in id? mean |id diff| between same-store item pairs vs random
st = it.dropna(subset=["store"]).groupby("store")["item_id"].apply(list)
st = st[st.str.len() >= 2]
d_same = np.mean([np.mean(np.abs(np.diff(sorted(l)))) for l in st])
print(f"store: mean gap between sorted ids of same-store items {d_same:.0f} (random expectation ~ N/(size+1))")
exp = np.mean([N_ITEMS / (len(l) + 1) for l in st])
print(f"       random expectation {exp:.0f}")
# user_id vs user features
h("(d') user_id assignment order")
u = train.groupby("user_id").agg(n=("item_id", "size"), t_first=("timestamp", "min"), t_med=("timestamp", "median"))
u["file_rank"] = pd.Series(np.arange(N_USERS), index=file_order).reindex(u.index)
for col in u.columns:
    print(f"Spearman(user_id, {col:9s}) = {spearmanr(u.index, u[col]).statistic:+.4f}")
# what orders the file? correlation of file rank with user features
for col in ["n", "t_first", "t_med"]:
    print(f"Spearman(file_rank, {col:7s}) = {spearmanr(u.file_rank, u[col]).statistic:+.4f}")
