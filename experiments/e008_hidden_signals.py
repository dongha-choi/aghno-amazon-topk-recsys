"""E008: hidden-signal audit. Each check is compared with a random baseline.

(a) sample_submission.csv item lists: random? popularity? a model's output? any overlap with the user / neighbours?
(b) item_meta.jsonl row order vs item_id (checked separately: identical -> no extra information)
(c) train.csv row order inside each user: random? (vs timestamp, item_id, rating, reviews-file position, popularity)
(d) the 4 users split into two blocks in train_reviews.jsonl: why?
(e) identical / near-identical review texts or titles across different users; item sharing of those user pairs and
    whether the partner's items recover held-out items (random split seed 42).
Run: python experiments/e008_hidden_signals.py
"""
import sys, re, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data import load_train, load_reviews, RAW, N_USERS, N_ITEMS
from src.split import random_split
from src import artifact as A, cf

rng = np.random.default_rng(0)
train = load_train()
pop = np.bincount(train.item_id, minlength=N_ITEMS)
user_items = train.groupby("user_id")["item_id"].apply(set).to_dict()
order = A.file_user_order()
rank = np.empty(N_USERS, dtype=int); rank[order] = np.arange(N_USERS)


def h(t):
    print("\n" + "=" * 8, t, "=" * 8, flush=True)


# ---------------------------------------------------------------- (a) sample_submission
h("(a) sample_submission.csv")
ss = pd.read_csv(RAW / "sample_submission.csv")
L = ss.item_id.str.split(" ").apply(lambda l: [int(x) for x in l])
flat = np.concatenate(L.to_numpy())
cnt = np.bincount(flat, minlength=N_ITEMS)
print(f"distinct items used {np.count_nonzero(cnt)} / {N_ITEMS}; max per-item count {cnt.max()}, "
      f"expected max under uniform ~{np.percentile(rng.multinomial(len(flat), np.ones(N_ITEMS) / N_ITEMS), 100):.0f}")
print(f"Spearman(item count in sample, train popularity) = {spearmanr(cnt, pop).statistic:+.4f}")
seen = np.mean([len(set(l) & user_items[u]) for u, l in zip(ss.user_id, L)])
print(f"mean #items per row already in that user's train: {seen:.3f} (uniform random expectation "
      f"{np.mean([len(user_items[u]) for u in ss.user_id]) * 20 / N_ITEMS:.3f})")
# same list for every user? row-to-row overlap
ov = np.mean([len(set(L[i]) & set(L[i + 1])) for i in range(0, len(L) - 1, 7)])
print(f"mean overlap between consecutive rows: {ov:.3f} (uniform ~{20 * 20 / N_ITEMS:.3f})")
# overlap with a model (iALS full) and with file-order neighbours' items
U, V = np.load(ROOT / "data/processed/cache/ials_512_600_100_30_full.npz").values()
ials20 = cf.topk_array(type("M", (), {"score": lambda self, Xb, ub: U[ub] @ V.T})(), cf.to_csr(train),
                       np.arange(N_USERS), 20)
ov_ials = np.mean([len(set(l) & set(ials20[u])) for u, l in zip(ss.user_id, L)])
popn20 = set(np.argsort(-pop)[:20])
ov_pop = np.mean([len(set(l) & popn20) for l in L])
nb = []
for u, l in zip(ss.user_id[:5000], L[:5000]):
    r = rank[u]
    N = set().union(*[user_items[order[x]] for x in range(max(0, r - 5), min(N_USERS, r + 6)) if x != r])
    nb.append(len(set(l) & N) / 20)
nb_base = np.mean([len(set().union(*[user_items[order[x]] for x in range(max(0, rank[u] - 5), min(N_USERS, rank[u] + 6))
                                       if x != rank[u]])) / N_ITEMS for u in ss.user_id[:5000]])
print(f"overlap with iALS(full) top-20: {ov_ials:.3f} | with global top-20 popular: {ov_pop:.3f} | "
      f"share in +-5 file neighbours' items: {np.mean(nb):.4f} (random expectation {nb_base:.4f})")
# is it a seeded numpy/random permutation? check whether rows are sorted / contiguous
print("first row:", L[0][:10], "| any row sorted:", np.mean([l == sorted(l) for l in L]))

# ---------------------------------------------------------------- (c) train.csv inner order
h("(c) train.csv row order inside each user")
rv = load_reviews(columns=["user_id", "item_id"])
rv["bpos"] = rv.groupby("user_id")["file_pos"].rank(method="first") - 1
t = train.copy()
t["row"] = np.arange(len(t))
t["pos"] = t.groupby("user_id").cumcount()
t = t.merge(rv[["user_id", "item_id", "bpos"]], on=["user_id", "item_id"])
t["pop"] = pop[t.item_id]
assert (t.groupby("user_id").row.apply(lambda r: r.is_monotonic_increasing)).all()
for col in ["timestamp", "item_id", "rating", "bpos", "pop"]:
    r = [spearmanr(g.pos, g[col]).statistic for _, g in t.groupby("user_id") if g[col].nunique() > 1]
    print(f"pos vs {col:9s}: mean per-user Spearman {np.nanmean(r):+.4f}, share rho>0 {np.nanmean(np.array(r) > 0):.3f}")
# first / last row special? e.g. first row = most recent / highest rating
for nm, sel in [("first row", t.pos == 0), ("last row", t.pos == t.groupby("user_id").pos.transform("max"))]:
    s = t[sel]
    ts_rank = t.groupby("user_id").timestamp.rank(pct=True)[sel]
    print(f"{nm}: mean timestamp pct-rank within user {ts_rank.mean():.3f} (random 0.5+), mean rating {s.rating.mean():.3f} "
          f"(all {t.rating.mean():.3f})")

# ---------------------------------------------------------------- (d) the 4 split users
h("(d) users split into two blocks in train_reviews.jsonl")
rv2 = load_reviews(columns=["user_id", "item_id"]).merge(train, on=["user_id", "item_id"])
rv2["run"] = (rv2.user_id != rv2.user_id.shift()).cumsum()
runs = rv2.groupby("run").agg(user=("user_id", "first"), start=("file_pos", "min"), end=("file_pos", "max"),
                             n=("item_id", "size"), t_max=("timestamp", "max"), t_min=("timestamp", "min"))
split_users = runs.user.value_counts()
split_users = split_users[split_users > 1].index
for u in split_users:
    R = runs[runs.user == u]
    print(f"user {u}: n_total={len(user_items[u])}")
    for _, r in R.iterrows():
        between = runs[(runs.start > R.start.min()) & (runs.end < R.end.max()) & (runs.user != u)]
        print(f"   block file_pos {r.start}-{r.end} n={r.n} t_max={pd.to_datetime(r.t_max, unit='ms').date()} "
              f"t_min={pd.to_datetime(r.t_min, unit='ms').date()}")
    print(f"   users between the blocks: {len(between)}; items shared with them: "
          f"{[len(user_items[x] & user_items[u]) for x in between.user.head(10)]}")
    # is time order continuous across the split? (block1 min ts >= block2 max ts?)
    b = R.sort_values("start")
    print(f"   time-continuous across blocks (desc): {bool(b.t_min.iloc[0] >= b.t_max.iloc[1])}")

# ---------------------------------------------------------------- (e) duplicate texts across users
h("(e) identical / near-identical review texts and titles across users")
rvt = load_reviews(columns=["user_id", "item_id", "title", "text"])


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", str(s).lower())).strip()


fit, val = random_split(train, 0.2, seed=42)
fit_items = fit.groupby("user_id")["item_id"].apply(set).to_dict()
VAL = set(zip(val.user_id, val.item_id))
for field, minlen in [("text", 60), ("title", 25), ("text_near", 60)]:
    if field == "text_near":
        # near-identical: first 60 normalized chars equal
        key = rvt.text.map(norm).str[:60]
    else:
        key = rvt[field].map(norm)
    ok = key.str.len() >= minlen
    d = pd.DataFrame({"u": rvt.user_id[ok], "i": rvt.item_id[ok], "k": key[ok]})
    g = d.groupby("k")["u"].nunique()
    dup_keys = g[g >= 2].index
    dd = d[d.k.isin(dup_keys)]
    pairs = set()
    same_item = 0
    for k, grp in dd.groupby("k"):
        us = grp.u.unique()
        if len(us) > 10:  # boilerplate text used by many users: skip
            continue
        for a in range(len(us)):
            for b in range(a + 1, len(us)):
                pairs.add((min(us[a], us[b]), max(us[a], us[b])))
        same_item += grp.groupby("i").u.nunique().gt(1).sum()
    pairs = list(pairs)
    if not pairs:
        print(f"{field}: no duplicate keys (len>={minlen})")
        continue
    jac = [len(user_items[a] & user_items[b]) / len(user_items[a] | user_items[b]) for a, b in pairs]
    share = np.mean([len(user_items[a] & user_items[b]) > 0 for a, b in pairs])
    rp = [(rng.integers(N_USERS), rng.integers(N_USERS)) for _ in range(20000)]
    share_r = np.mean([len(user_items[a] & user_items[b]) > 0 for a, b in rp if a != b])
    fd = np.median([abs(rank[a] - rank[b]) for a, b in pairs])
    # holdout recovery: partner's fit items as candidates
    n_c = hit = 0
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):
            c = fit_items.get(y, set()) - fit_items.get(x, set())
            n_c += len(c); hit += sum((x, i) in VAL for i in c)
    print(f"{field:9s}: dup keys {len(dup_keys)}, user pairs {len(pairs)}, same item under same text {same_item} | "
          f"P(share item) {share:.3f} (random {share_r:.3f}), mean Jaccard {np.mean(jac):.4f} | "
          f"median file distance {fd:.0f} | partner-item candidates {n_c} precision {hit / max(n_c, 1):.4f} "
          f"recall {hit / len(val):.5f}")
    if field == "text":
        ex = dd.groupby("k").u.nunique().sort_values(ascending=False)
        print("   most repeated texts (#users):", [(k[:50], n) for k, n in ex.head(3).items()])
