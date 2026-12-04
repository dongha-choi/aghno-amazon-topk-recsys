"""Rebuild data/processed from data/raw on a new machine.

1. checks data/raw against the SHA-256 sums of the files used for every result in docs/
2. parquet caches: train.parquet, train_reviews.parquet, item_meta.parquet
3. iALS factor caches (f=512, reg=600, alpha=100, 30 iters; E003 best) used by E005-E009:
     seed42 = fit part of random_split(seed 42)   (local validation, E005-E009)
     seed7  = fit part of random_split(seed 7)    (E005/E005b seed check)
     full   = whole train                         (submissions)
Larger caches (e007_*.parquet, e009_local/, e009_full/) are built by the experiment scripts themselves on first run.

Run: python tools/build_cache.py                 (all)
     python tools/build_cache.py seed42 full     (only these iALS caches)
"""
import sys, hashlib, time, importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import RAW, load_train, load_reviews, load_item_meta
from src.split import random_split

RAW_SHA256 = {
    "train.csv": "183de854f15b440ebbdf332dfa5c4b9a13812009fc637a043e09dc18f378d800",
    "train_reviews.jsonl": "033c56b09376255539d801f7f9cb6eac59fa1e55d0f64cb4e1477d02caeb1611",
    "item_meta.jsonl": "fa504996c52ecb12f9d69f2319281b93cd09d31c61515ea9eef05134dd93524d",
    "test.csv": "89b84c5e8b4f1f566aa8b84e67618b7dc4cfc55024d9d7a7ad7851f2e64d26ff",
    "sample_submission.csv": "77246c366d7d410cf78c2344cbba3cb597117558b949b04939ef7deb5113eba0",
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(tags):
    bad = [n for n, s in RAW_SHA256.items() if not (RAW / n).exists() or sha256(RAW / n) != s]
    if bad:
        sys.exit(f"data/raw mismatch or missing: {bad} (see docs/setup.md, step 3)")
    print("data/raw: 5 files OK (sha256)", flush=True)

    t = time.time()
    train = load_train(); load_reviews(); load_item_meta()
    print(f"parquet caches OK ({time.time() - t:.0f}s)", flush=True)

    spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
    e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
    for tag in tags:
        t = time.time()
        hist = train if tag == "full" else random_split(train, 0.2, seed=int(tag[4:]))[0]
        U, V = e5.ials_factors(tag, hist)
        print(f"iALS {tag}: U{U.shape} V{V.shape} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["seed42", "seed7", "full"])
