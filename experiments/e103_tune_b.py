"""E103b: extra side grams for tuned cEASE (r103 only): reviews of r103-fit pairs, description, features, details, nonlinear bge."""
import sys; from e102_lib import *; from e101_feats import CE
from src.rerank_v4 import review_sim
ev = Eval(103); X = ev.X; ce = CE(); p = dict(ce.p); Q = load_item_meta(["item_id", "description", "features", "details"]).set_index("item_id").reindex(range(N_ITEMS))
def tg(col):
    T = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.3, sublinear_tf=True, stop_words="english", max_features=150000).fit_transform(Q[col].fillna("").astype(str)).astype(np.float32).tocsr()
    return torch.tensor((T @ T.T).toarray()).half()
Gs = {"rev": torch.tensor(review_sim(ev.fit)).half(), "desc": tg("description"), "feat": tg("features"), "det": tg("details")}
e = np.load(PROC / "emb" / "bge.npy").astype(np.float32); e -= e.mean(0); e /= np.linalg.norm(e, axis=1, keepdims=True); b = torch.tensor(e @ e.T).clamp(min=0); Gs["bge3"] = (b ** 3).half(); del b
base = ce.side.clone(); Cx = torch.tensor((X.T @ X).toarray().astype(np.float32))
ni = torch.tensor(np.asarray(X.sum(0)).ravel(), dtype=torch.float32, device=DEV).clamp(min=1); di = (ni / ni.mean()).pow(-p["b"])
def score(w, lam):
    G = Cx.to(DEV); G *= di[:, None] * di[None]; dg = G.diagonal().clone(); G += base.to(DEV)
    for k, v in w.items():
        if v: G.add_(Gs[k].to(DEV).float(), alpha=v)
    G.diagonal().add_(lam + p["drop"] / (1 - p["drop"]) * dg)
    P = torch.cholesky_inverse(torch.linalg.cholesky(G)); del G
    B = -P / P.diagonal()[None]; B.diagonal().zero_(); del P; B *= di[:, None]; B /= di[None]
    r = 0
    for us, o in ev.gen_B(B):
        x = torch.tensor(X[us].toarray(), device=DEV) > 0; r += torch.tensor(ev.V[us].toarray(), device=DEV).gather(1, o.masked_fill(x, -1e9).topk(20).indices).sum().item()
    del B; torch.cuda.empty_cache(); return r / ev.nv
w = {k: 0.0 for k in Gs}; w.update(rev=20.0, feat=2.0); best = score(w, 1000.0); lam = 1000.0; print("base", round(best, 5), flush=True)
for k, vs in (("rev", (30.0, 50.0, 80.0, 130.0)), ("feat", (1.0, 3.0)), ("rev", (25.0, 40.0, 65.0))):
    for v in vs:
        r = score({**w, k: v}, lam); print(k, v, round(r, 5), "*" if r > best else "", flush=True)
        if r > best: best, w = r, {**w, k: v}
for l in (800.0, 1300.0, 1800.0, 2500.0):
    r = score(w, l); print("lam", l, round(r, 5), "*" if r > best else "", flush=True)
    if r > best: best, lam = r, l
json.dump(dict(w=w, lam=lam, r103=best), open(ROOT / "experiments/e103_best.json", "w")); print(w, lam, best)
