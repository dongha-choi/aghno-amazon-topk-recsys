"""E036: k-way z blends on the V2 evaluation (scores in data/processed/scores/e030). Prints pooled / per-split R@20 and
delta vs the E029 blend (lgb_fix + nn_train)."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, experiments.e030_eval as E
from src import ranker as RK


def blend_hits(split, members):
    _, gt = E.gt_of(split); hits = {}
    for f, (tr, ev) in E.fold_users().items():
        k = f.replace("->", "")
        L = pd.read_parquet(E.SC / f"{members[0][0]}_s{split}_r1_{k}.parquet"); z = members[0][1] * E.zscore(L)
        for name, w in members[1:]:
            N = L[["user_id", "item_id"]].merge(pd.read_parquet(E.SC / f"{name}_s{split}_r1_{k}.parquet"), on=["user_id", "item_id"], how="left")
            assert N.score.notna().all(); z = z + w * E.zscore(N)
        hits[f] = RK.hits(RK.top20(L.user_id.to_numpy(), L.item_id.to_numpy(), z), gt, ev)
    return np.concatenate([hits[f][0] for f in E.FOLDS]), np.concatenate([hits[f][1] for f in E.FOLDS])


if __name__ == "__main__":
    splits = [int(x) for x in sys.argv[1].split(",")]
    cfgs = [c for c in sys.argv[2:]]   # each: name:w,name:w,...
    base = {s: E.load_hits(f"blend_train_s{s}_r1") for s in splits}
    for c in cfgs:
        mem = [(x.split(":")[0], float(x.split(":")[1])) for x in c.split(",")]
        out = []; H = []; Dd = []; B = []
        for s in splits:
            h, d = blend_hits(s, mem); H.append(h); Dd.append(d); B.append(base[s][0])
            out.append(f"s{s} {h.sum() / d.sum():.5f} (Δ {(h - base[s][0]).sum() / d.sum():+.5f})")
        h = np.concatenate(H); d = np.concatenate(Dd); b = np.concatenate(B); dh = h - b
        print(c, "|", " | ".join(out), f"| pooled Δ {dh.sum() / d.sum():+.5f} SE {np.sqrt(len(dh)) * dh.std() / d.sum():.5f}")
