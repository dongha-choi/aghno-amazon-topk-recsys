"""E033: E023/E028 candidate expansion (+ bge centred-mean top-100, + file neighbours +-10, both from the store's own
hist only) for the V2 split stores and the final training/serving stores.
  build --store r101|r102|r103|r104|s7|full   -> cache/e033_ext_<store> (extended store, old store only read)
                                                 + cache/e033_fix_<store> (E026 leak-fixed columns on the new rows)
s42 already exists: cache/e023_local_ext + cache/e028_fix_s42ext.
Leak check: the new lists use hist (= the store's fit) only; labels are only written as the label column.
"""
import sys, json, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import importlib.util

from src.data import load_train, PROC, N_USERS
from src.split import random_split
from src import rerank_v5 as R5, rerank_v7 as R7, rerank_v11 as R11, rerank_v13 as R13

CACHE = PROC / "cache"
log = R11.log
spec = importlib.util.spec_from_file_location("e5", ROOT / "experiments" / "e005_gapfill.py")
e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)


def spec_of(name, train):
    if name.startswith("r1"):
        s = int(name[1:]); fit, val = random_split(train, 0.1, seed=s); p, b = R7.split_paths(s, 0.1)
        return fit, val, p, b, R7.scale_of(0.1), f"r10seed{s}"
    if name == "s7":
        fit, val = random_split(train, 0.2, seed=7)
        return fit, val, CACHE / "e016_s7", CACHE / "e009_local_s7", 1.25, "seed7"
    if name == "full":
        return train, train.iloc[:0], CACHE / "e015_full", CACHE / "e009_full", 1.0, "full"
    raise ValueError(name)


def cmd_build(a):
    t = time.time()
    train = load_train()
    fit, val, p, b, sc, tag = spec_of(a.store, train)
    out, fixd = CACHE / f"e033_ext_{a.store}", CACHE / f"e033_fix_{a.store}"
    UV = e5.ials_factors(tag, fit)
    if not (out / "COMPLETE").exists():
        L = R11.meanc_topk(fit, 100)
        k_meanc = R11.list_keys(np.arange(N_USERS), L)
        k_nb = R11.file_nb_keys(fit, 10)
        st = R11.extend_store(p, b, out, fit, UV, sc, val, {R11.BIT_MEANC: k_meanc, R11.BIT_NB10: k_nb})
        log(json.dumps(st))
    ms = R5.MergedStore(out, b)
    if not (fixd / "COMPLETE").exists():
        R13.save_fixed(fixd, ms, fit, sc)
    mk = R11.row_mask(ms.src)
    res = dict(store=a.store, rows=int(len(ms.user_id)), cands_per_user=float(mk.sum() / N_USERS),
               minutes=round((time.time() - t) / 60, 1))
    if len(val):
        res["coverage"] = float(ms.label[mk].sum() / len(val))
    json.dump(res, open(ROOT / "experiments" / "e033" / f"build_{a.store}.json", "w"), indent=1)
    log(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--store", required=True)
    a = ap.parse_args()
    cmd_build(a)


if __name__ == "__main__":
    main()
