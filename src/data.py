"""Data loading. Raw files in data/raw are never modified; parquet caches go to data/processed."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

N_USERS = 36043
N_ITEMS = 19547


def load_train() -> pd.DataFrame:
    """train.csv: user_id, item_id, rating, timestamp(ms)."""
    p = PROC / "train.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = pd.read_csv(RAW / "train.csv")
    PROC.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p)
    return df


def load_reviews(columns=None) -> pd.DataFrame:
    """train_reviews.jsonl in original file order (row order carries the Ordering Artifact).

    Adds `file_pos` (0-based line index). Same (user,item) pairs as train.csv but a DIFFERENT row order.
    """
    p = PROC / "train_reviews.parquet"
    if not p.exists():
        df = pd.read_json(RAW / "train_reviews.jsonl", lines=True)
        PROC.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p)
    df = pd.read_parquet(p, columns=columns)
    df["file_pos"] = range(len(df))
    return df


def load_test_users() -> pd.Series:
    return pd.read_csv(RAW / "test.csv")["user_id"]


def load_item_meta(columns=None) -> pd.DataFrame:
    p = PROC / "item_meta.parquet"
    if not p.exists():
        df = pd.read_json(RAW / "item_meta.jsonl", lines=True)
        # nested columns -> keep as JSON strings for parquet safety
        import json
        for c in ["categories", "features", "description", "images", "details"]:
            if c in df:
                df[c] = df[c].apply(lambda v: json.dumps(v, ensure_ascii=False))
        PROC.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p)
    return pd.read_parquet(p, columns=columns)
