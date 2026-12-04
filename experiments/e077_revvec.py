"""E077: review-text item vectors per store (extra frozen DIN input block = Content-based from reviews).

Item document = title + text of the reviews of the store's OWN history pairs only (hold-out / label pairs never enter),
TF-IDF uni+bigram (as rerank_v4.review_sim; no pretrained model on review text, Rules 4) -> TruncatedSVD 256.
Output: cache/rev256_<tag>.npy (tags as the iALS caches). Items without reviews in the store -> zero vector.
  python experiments/e077_revvec.py --tags r10seed101 r10seed102 e030n101 e030n102
"""
import sys, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from src.data import load_train, load_reviews, PROC, N_ITEMS
from e067_specvec import hist_of


def build(tag, train, rv, k=256):
    out = PROC / "cache" / f"rev{k}_{tag}.npy"
    if out.exists():
        print(tag, "exists", flush=True); return
    t = time.time(); h = hist_of(tag, train)
    hk = np.unique(h.user_id.to_numpy().astype(np.int64) * N_ITEMS + h.item_id.to_numpy())
    keep = np.isin(rv.user_id.to_numpy().astype(np.int64) * N_ITEMS + rv.item_id.to_numpy(), hk)
    r = rv[keep]
    doc = (r.title.fillna("") + " . " + r.text.fillna("")).groupby(r.item_id).agg(" ".join)
    docs = doc.reindex(np.arange(N_ITEMS)).fillna("").to_numpy()
    T = TfidfVectorizer(sublinear_tf=True, min_df=3, max_df=0.5, stop_words="english", max_features=200_000,
                        ngram_range=(1, 2), dtype=np.float32).fit_transform(docs)
    V = TruncatedSVD(k, algorithm="randomized", n_iter=5, random_state=0).fit_transform(T).astype(np.float32)
    np.save(out, V)
    print(f"{tag}: {keep.sum():,} reviews (hist {len(h):,}), tfidf {T.shape}, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args(); tr = load_train()
    rv = load_reviews(columns=["user_id", "item_id", "title", "text"])
    for tg in a.tags:
        build(tg, tr, rv)
