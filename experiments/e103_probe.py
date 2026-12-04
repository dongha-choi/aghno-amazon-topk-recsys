"""E103a: candidates-outside-store hits on r103 (upper bound of candidate expansion)."""
import sys; from e102_lib import *; from e101_feats import CE; from src import rerank_v7 as R7, rerank_v5 as R5
ev = Eval(103); C = Content(); X = ev.X; P = lambda f: json.load(open(ROOT / "experiments/e102" / f"best_{f}.json"))["p"]
p, b = R7.split_paths(103, .1); ms = R5.MergedStore(p, b); mk = R5.row_mask(ms.src, "e015", False)
ck = np.sort(np.asarray(ms.user_id[mk], np.int64) * N_ITEMS + np.asarray(ms.item_id[mk])); vk = ev.val.user_id.to_numpy(np.int64) * N_ITEMS + ev.val.item_id.to_numpy()
print("val", len(vk), "in cands", np.isin(vk, ck).mean(), "in cands hits top20 proxy n/a", flush=True)
def top(gen, n=200): return np.concatenate([o.masked_fill(torch.tensor(X[us].toarray(), device=DEV) > 0, -1e9).topk(n).indices.cpu().numpy() for us, o in gen])
T = {}
B = CE().fit(ev.fit)[2]; T["cease"] = top(ev.gen_B(B)); del B; torch.cuda.empty_cache()
q = P("ials2"); U, V = ials(X, q, C.feats(dict(bge=q["wb"], clip=q["wc"], store=q["ws"], cat=q["wk"], title=q["wt"]))); T["ials"] = top(ev.gen_UV(U, V)); del U, V; torch.cuda.empty_cache()
B = knn_B(X, P("knn"), C.gram); T["knn"] = top(ev.gen_B(B)); del B
for n in (20, 50, 100):
    ks = {m: (np.arange(N_USERS)[:, None] * N_ITEMS + t[:, :n]).ravel() for m, t in T.items()}; ks["union"] = np.unique(np.concatenate(list(ks.values())))
    for m, k in ks.items():
        new = np.unique(k[~np.isin(k, ck)]); h = np.isin(new, vk).sum(); print(m, n, f"new/user {len(new) / N_USERS:.1f} new hits {h} per1k {1e3 * h / len(new):.2f} coverage +{h / len(vk):.4f}", flush=True)
