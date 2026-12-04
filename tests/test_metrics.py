import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import recall_at_k, recall_macro, recall_both


def _example():
    # u0: GT {1,2,3}, top20 hits 1,3 -> 2 hits, denom 3
    # u1: GT 25 items, top20 hits 10 -> denom capped to 20
    # u2: GT {99}, no hit -> denom 1
    preds = {0: [1, 5, 3] + list(range(100, 117)), 1: list(range(10)) + list(range(1000, 1010)),
             2: [x + 500 for x in range(20)]}
    gt = {0: [1, 2, 3], 1: list(range(25)), 2: [99]}
    return preds, gt


def test_hand_example():
    preds, gt = _example()
    # micro: hits = 2 + 10 + 0 = 12 ; denom = 3 + 20 + 1 = 24
    assert abs(recall_at_k(preds, gt) - 12 / 24) < 1e-12


def test_macro_differs():
    preds, gt = _example()
    # macro: (2/3 + 10/20 + 0/1) / 3 = 0.3888...
    assert abs(recall_macro(preds, gt) - (2 / 3 + 0.5 + 0.0) / 3) < 1e-12
    b = recall_both(preds, gt)
    assert b["micro"] == 0.5 and abs(b["macro"] - 0.38888888) < 1e-6


def test_only_top20_counted():
    preds = {0: list(range(21))}
    gt = {0: [20]}
    assert recall_at_k(preds, gt) == 0.0 and recall_macro(preds, gt) == 0.0


def test_missing_user_is_zero():
    assert recall_at_k({}, {0: [1, 2]}) == 0.0


if __name__ == "__main__":
    test_hand_example(); test_macro_differs(); test_only_top20_counted(); test_missing_user_is_zero(); print("ok")
