"""E102 tuning, coordinate search on r103.  python experiments/e102_tune.py knn|uknn|ials   -> experiments/e102/best_<fam>.json"""
import sys; from e102_lib import *
from e101_feats import CE
fam = sys.argv[1]; C = Content(); ev = Eval(103); X = ev.X
B = CE().fit(ev.fit)[2]; ev.base(B); del B; torch.cuda.empty_cache()
t0 = time.time(); hist = []
def search(p, grid, run, obj):
    best, res = None, None
    def go(q):
        torch.cuda.empty_cache(); r, b = run(q); return r, b
    r, b = go(p); best = obj(r, b); print("start", round(r, 5), b.round(5), flush=True); st = (r, b)
    for k, vs in grid:
        for v in vs:
            if v == p[k]: continue
            try: r, b = go({**p, k: v})
            except Exception as e: print(k, v, "fail", str(e)[:90], flush=True); torch.cuda.empty_cache(); continue
            o = obj(r, b); hist.append((k, v, r, b.tolist())); print(f"  {k}={v} alone {r:.5f} blend {b.round(5)} {'*' if o > best else ''} {time.time() - t0:.0f}s", flush=True)
            if o > best: best, p, st = o, {**p, k: v}, (r, b)
        json.dump(dict(p=p, alone=st[0], blend=st[1].tolist()), open(ROOT / "experiments" / "e102" / f"best_{fam}.json", "w"), default=float)
    print("BEST", p, st); return p
alone = lambda r, b: r
if fam == "knn":
    cache = {}
    def side(k):
        if k not in cache: cache[k] = C.gram(k).cpu().half()
        return cache[k].to(DEV).float()
    run = lambda p: ev.rec(ev.gen_B(knn_B(X, p, side)))
    p0 = dict(a=0.25, pi=0.25, pj=0.2, sh=0.0, pw=1.0, cp=2.0, title=0.0, bge=0.0, clip=0.0, store=0.0, cat=0.0)
    grid = [("a", [0.5, 0.75, 1.0]), ("pi", [0.1, 0.4, 0.6, 0.8]), ("pj", [0.1, 0.3, 0.4, 0.5]), ("sh", [5.0, 20.0, 50.0]), ("title", [0.5, 1.0, 2.0, 4.0]), ("bge", [1.0, 2.0, 5.0, 10.0]), ("clip", [0.5, 1.0, 3.0]), ("store", [0.1, 0.3, 0.6]), ("cat", [0.05, 0.2, 0.5]), ("cp", [1.0, 3.0, 4.0]), ("pw", [0.7, 0.85, 1.3]), ("a", [0.25, 0.5, 0.75, 1.0]), ("pi", [0.2, 0.3, 0.5, 0.7]), ("pj", [0.2, 0.35, 0.5, 0.6]), ("sh", [0.0, 5.0, 10.0, 30.0, 100.0]), ("title", [0.25, 1.0, 3.0, 6.0]), ("bge", [0.5, 3.0, 8.0, 15.0])]
    search(p0, grid, run, alone)
elif fam == "uknn":
    cache = {}
    def prof(w): 
        w = (w["wb"], w["wcl"])
        if w not in cache: cache.clear(); cache[w] = user_profile(X, C, dict(bge=w[0], clip=w[1]))
        return cache[w]
    run = lambda p: ev.rec(uknn_scores(X, p, prof(p) if p["wc"] else None))
    p0 = dict(b=0.0, bj=0.0, pu=0.5, pv=0.5, sh=0.0, K=200, pw=1.0, wc=0.0, wb=1.0, wcl=0.5)
    grid = [("b", [0.3, 0.5, 0.75]), ("K", [400, 800, 1600]), ("wc", [0.3, 1.0, 3.0]), ("pv", [0.3, 0.7]), ("sh", [5.0, 20.0]), ("pw", [1.5, 2.0, 3.0]), ("bj", [0.1, 0.2, 0.3]), ("wcl", [0.0, 1.0]), ("K", [100, 400, 800, 3000]), ("wc", [0.1, 0.5, 2.0, 5.0]), ("b", [0.2, 0.4, 0.6])]
    search(p0, grid, run, alone)
elif fam == "ials2":
    Fc = {}
    def run(p):
        k = tuple(p[x] for x in ("wb", "wc", "ws", "wk", "wt"))
        if k not in Fc: Fc.clear(); Fc[k] = C.feats(dict(bge=k[0], clip=k[1], store=k[2], cat=k[3], title=k[4]))
        U, V = ials(X, p, Fc[k]); r = ev.rec(ev.gen_UV(U, V)); del U, V; return r
    p0 = dict(f=384, a0=0.01, lam=6.0, nu=1.0, pr=0.5, ridge=1.0, wb=1.0, wc=0.7, ws=0.5, wk=0.5, wt=1.0)
    grid = [("pr", [0.3, 0.7]), ("ws", [0.2, 1.0, 2.0]), ("wk", [0.2, 1.0, 2.0]), ("wt", [0.5, 2.0, 4.0]), ("wb", [0.5, 2.0]), ("wc", [0.3, 1.5]), ("a0", [0.007, 0.015]), ("lam", [5.0, 7.0]), ("pr", [0.4, 0.6]), ("ridge", [0.3, 3.0])]
    search(p0, grid, run, alone)
else:
    Fc = {}
    def run(p):
        F = None
        if p["pr"]:
            if "F" not in Fc: Fc["F"] = C.feats(dict(bge=1.0, clip=0.7, store=0.5, cat=0.5, title=1.0))
            F = Fc["F"]
        U, V = ials(X, p, F); r = ev.rec(ev.gen_UV(U, V)); del U, V; return r
    # start ~ implicit (f=512, reg=600, alpha=100): weights 1 + 100*x -> a0 = 0.01 after rescaling, reg 6 flat (nu 0)
    p0 = dict(f=256, a0=0.01, lam=6.0, nu=1.0, pr=1.0, ridge=10.0)
    grid = [("pr", [0.5]), ("ridge", [1.0, 100.0, 1000.0]), ("lam", [3.0, 9.0, 14.0]), ("a0", [0.005, 0.02]), ("nu", [0.5, 0.75]), ("lam", [4.5, 7.5, 18.0]), ("ridge", [0.1, 30.0, 300.0]), ("f", [512, 768])]
    search(p0, grid, run, alone)
