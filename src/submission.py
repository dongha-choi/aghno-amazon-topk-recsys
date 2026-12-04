"""Write and validate submission files against sample_submission.csv format."""
from pathlib import Path

import pandas as pd

from .data import RAW, N_ITEMS

K = 20


def validate(sub: pd.DataFrame, train: pd.DataFrame | None = None) -> None:
    sample = pd.read_csv(RAW / "sample_submission.csv")
    test = pd.read_csv(RAW / "test.csv")
    assert list(sub.columns) == ["user_id", "item_id"], f"columns {list(sub.columns)}"
    assert len(sub) == len(sample) == len(test), f"rows {len(sub)} vs {len(test)}"
    assert sub["user_id"].is_unique, "duplicate user rows"
    assert set(sub["user_id"]) == set(test["user_id"]), "user set mismatch with test.csv"
    lists = sub["item_id"].astype(str).str.split(" ")
    assert (lists.str.len() == K).all(), "each row must have exactly 20 items"
    assert lists.apply(lambda l: len(set(l)) == K).all(), "duplicate items within a row"
    flat = lists.explode()
    assert flat.str.fullmatch(r"\d+").all(), "non-integer item id"
    ints = flat.astype(int)
    assert ints.between(0, N_ITEMS - 1).all(), "item id out of range"
    if train is not None:
        seen = set(zip(train.user_id, train.item_id))
        n_seen = sum((u, int(i)) in seen for u, l in zip(sub.user_id, lists) for i in l)
        assert n_seen == 0, f"{n_seen} recommended (user,item) pairs already in train"


LOCAL_SCORES = Path(__file__).resolve().parents[1] / "experiments" / "local_scores.csv"


def register_local(fname: str, local_r20: float, note: str = "") -> None:
    """Record the local (random split, seed 42) Recall@20 of a submission file; read by tools/sync_submissions.py."""
    df = pd.read_csv(LOCAL_SCORES) if LOCAL_SCORES.exists() else pd.DataFrame(columns=["file", "local_r20", "note"])
    df = df[df.file != fname]
    df = pd.concat([df, pd.DataFrame([{"file": fname, "local_r20": local_r20, "note": note}])], ignore_index=True)
    df.sort_values("file").to_csv(LOCAL_SCORES, index=False)


def write(preds: dict, path: str | Path, train: pd.DataFrame | None = None, local_r20: float | None = None,
          note: str = "") -> pd.DataFrame:
    test = pd.read_csv(RAW / "test.csv")
    sub = pd.DataFrame({
        "user_id": test["user_id"],
        "item_id": [" ".join(map(str, list(preds[u])[:K])) for u in test["user_id"]],
    })
    validate(sub, train)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    if local_r20 is not None:
        register_local(Path(path).name, local_r20, note)
    return sub
