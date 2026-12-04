"""E013: pretrained embeddings of item_meta (Kaggle Rules 4: public pretrained models on the PROVIDED METADATA only;
review text is never fed to a pretrained model).

Item document = title + features + description + categories + store (item_meta only).
Text models : sentence-transformers/all-MiniLM-L6-v2, BAAI/bge-base-en-v1.5
Image model : sentence-transformers/clip-ViT-B-32 on one representative image per item (images field, MAIN variant,
              'large' URL), downloaded to data/processed/img/ (failures allowed and counted).
Embeddings  : L2-normalised float32, row i = item_id i, saved to data/processed/emb/<name>.npy (+ <name>.json info).

Evaluation (random split seed 42, all users, no ranker, no artifact):
  profile = mean of history item embeddings ("mean"), or recency-weighted mean ("recent": weight 0.5^(r/H),
  r = 0 for the user's latest fit item, H = 5 items); score = cosine(profile, item); seen items removed.
  Added after the first run (mean profiles were weak): "_c" = embeddings mean-centred + re-normalised,
  "knnK_c" = item-kNN on centred cosine (K neighbours per item, score = sum over the user's history). See VARIANTS.
  Standalone R@20 / R@200, and extra coverage of top-50 / top-100 over the E009 candidate union (e009_local).
Run: python experiments/e013_embed.py embed minilm bge     (text embeddings, GPU)
     python experiments/e013_embed.py images               (download images, then CLIP embeddings)
     python experiments/e013_embed.py eval minilm bge clip (evaluation -> experiments/e013/e013_results.csv)
"""
import sys, json, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.data import load_train, load_item_meta, PROC, N_USERS, N_ITEMS
from src.split import random_split, to_gt
from src.metrics import recall_at_k

EMB = PROC / "emb"
IMG = PROC / "img"
OUT = ROOT / "experiments" / "e013"
MODELS = {"minilm": "sentence-transformers/all-MiniLM-L6-v2",
          "bge": "BAAI/bge-base-en-v1.5",
          "clip": "sentence-transformers/clip-ViT-B-32"}
LICENSES = {"minilm": "Apache-2.0", "bge": "MIT", "clip": "MIT (OpenAI CLIP weights)"}
HALF_LIFE = 5.0
# mean / recent: profile = (recency-weighted) mean of history embeddings, cosine to items (as requested)
# *_c: embeddings mean-centred and re-normalised first; knnK_c: item-kNN on centred cosine, K neighbours per item
VARIANTS = ["mean", "recent", "mean_c", "knn10_c", "knn20_c", "knn40_c", "knn20_c_recent"]
SEED = 42


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _lst(s):
    try:
        v = json.loads(s) if isinstance(s, str) and s else []
    except json.JSONDecodeError:
        return s
    return " ".join(map(str, v)) if isinstance(v, list) else str(v)


def documents():
    m = load_item_meta(columns=["item_id", "title", "features", "description", "categories", "store"])
    m = m.set_index("item_id").reindex(np.arange(N_ITEMS))
    parts = [m.title.fillna(""), m.features.map(_lst).fillna(""), m.description.map(_lst).fillna(""),
             "Categories: " + m.categories.map(_lst).fillna(""), "Store: " + m.store.fillna("")]
    return [" . ".join(p for p in ps if p.strip()) for ps in zip(*parts)]


def model_info(name, model):
    import torch, sentence_transformers, transformers
    rev = None
    try:
        from huggingface_hub import HfApi
        rev = HfApi().model_info(MODELS[name]).sha
    except Exception as e:  # offline: leave unknown
        rev = f"unknown ({type(e).__name__})"
    return dict(name=name, model=MODELS[name], revision=rev, license=LICENSES[name],
                max_seq_length=getattr(model, "max_seq_length", None), dim=model.get_embedding_dimension(),
                torch=torch.__version__, cuda=torch.version.cuda, sentence_transformers=sentence_transformers.__version__,
                transformers=transformers.__version__, device=torch.cuda.get_device_name(0))


def embed_text(names):
    import torch
    from sentence_transformers import SentenceTransformer
    assert torch.cuda.is_available(), "CUDA not available"
    EMB.mkdir(parents=True, exist_ok=True)
    docs = documents()
    log(f"{len(docs)} item documents, mean {np.mean([len(d) for d in docs]):.0f} chars")
    for name in names:
        t = time.time()
        torch.manual_seed(SEED)
        model = SentenceTransformer(MODELS[name], device="cuda")
        E = model.encode(docs, batch_size=128, normalize_embeddings=True, convert_to_numpy=True,
                         show_progress_bar=False).astype(np.float32)
        info = model_info(name, model) | dict(seconds=round(time.time() - t, 1),
                                              peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20))
        np.save(EMB / f"{name}.npy", E)
        (EMB / f"{name}.json").write_text(json.dumps(info, indent=1))
        log(json.dumps(info))
        del model; torch.cuda.empty_cache()


def image_urls():
    m = load_item_meta(columns=["item_id", "images"]).set_index("item_id").reindex(np.arange(N_ITEMS))
    urls = []
    for s in m.images:
        try:
            v = json.loads(s) if isinstance(s, str) and s else []
        except json.JSONDecodeError:
            v = []
        v = [x for x in v if isinstance(x, dict)]
        main = [x for x in v if x.get("variant") == "MAIN"] or v
        urls.append(next((x.get(k) for x in main for k in ("large", "hi_res", "thumb") if x.get(k)), None))
    return urls


def download_images(workers=32):
    import requests
    from concurrent.futures import ThreadPoolExecutor
    IMG.mkdir(parents=True, exist_ok=True)
    urls = image_urls()
    sess = requests.Session()

    def get(i):
        p = IMG / f"{i}.jpg"
        if p.exists() and p.stat().st_size > 0:
            return "cached"
        if not urls[i]:
            return "no_url"
        for _ in range(2):
            try:
                r = sess.get(urls[i], timeout=15)
                if r.status_code == 200 and r.content:
                    p.write_bytes(r.content)
                    return "ok"
                err = f"http_{r.status_code}"
            except Exception as e:
                err = type(e).__name__
        return err

    t = time.time()
    with ThreadPoolExecutor(workers) as ex:
        st = list(ex.map(get, range(N_ITEMS)))
    s = pd.Series(st).value_counts().to_dict()
    log(f"images: {s} ({time.time() - t:.0f}s)")
    return st


def embed_images():
    import torch
    from PIL import Image
    from sentence_transformers import SentenceTransformer
    st = download_images()
    model = SentenceTransformer(MODELS["clip"], device="cuda")
    t = time.time()
    E = np.zeros((N_ITEMS, model.get_embedding_dimension()), dtype=np.float32)
    ok = np.zeros(N_ITEMS, bool)
    for s in range(0, N_ITEMS, 256):
        idx, ims = [], []
        for i in range(s, min(N_ITEMS, s + 256)):
            try:
                ims.append(Image.open(IMG / f"{i}.jpg").convert("RGB")); idx.append(i)
            except Exception:
                pass
        if ims:
            E[idx] = model.encode(ims, batch_size=128, normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=False)
            ok[idx] = True
    fails = pd.Series([x for x, o in zip(st, ok) if not o]).value_counts().to_dict()
    info = model_info("clip", model) | dict(seconds=round(time.time() - t, 1), items_with_image=int(ok.sum()),
                                            download_fail_rate=round(1 - ok.mean(), 5), failures=fails,
                                            url_field="images[variant=MAIN].large")
    np.save(EMB / "clip.npy", E)
    (EMB / "clip.json").write_text(json.dumps(info, indent=1))
    log(json.dumps(info))


def evaluate(names):
    import torch
    OUT.mkdir(exist_ok=True)
    dev = "cuda"
    train = load_train()
    fit, val = random_split(train, 0.2, seed=SEED)
    gt = to_gt(val)
    n_val = len(val)
    vkeys = torch.tensor(np.unique(val.user_id.to_numpy().astype(np.int64) * N_ITEMS + val.item_id.to_numpy()))
    f = fit.sort_values(["user_id", "timestamp"], kind="stable")
    u = f.user_id.to_numpy(); it = f.item_id.to_numpy()
    cnt = np.bincount(u, minlength=N_USERS)
    end = np.cumsum(cnt)
    r = end[u] - 1 - np.arange(len(u))  # 0 = latest fit item of the user
    from src.rerank_v2 import ColStore
    st = ColStore(PROC / "cache" / "e009_local")
    union = torch.tensor(np.unique(st.user_id.to_numpy().astype(np.int64) * N_ITEMS + st.item_id.to_numpy()))
    log(f"E009 union: {len(union) / N_USERS:.1f} pairs/user, recall {torch.isin(union, vkeys).sum().item() / n_val:.4f}")
    ut, itt = torch.tensor(u, device=dev), torch.tensor(it, device=dev)
    rows = []
    w_recent = torch.tensor((0.5 ** (r / HALF_LIFE)).astype(np.float32), device=dev)
    w_one = torch.ones(len(u), device=dev)
    F = torch.nn.functional
    for name in names:
        E = torch.tensor(np.load(EMB / f"{name}.npy"), device=dev)
        has = E.norm(dim=1) > 0  # CLIP: items without an image are zero rows and contribute nothing
        Ec = F.normalize(torch.where(has[:, None], E - E[has].mean(0), 0), dim=1)  # mean-centred (anisotropy fix)
        for var in VARIANTS:
            wt = w_recent if "recent" in var else w_one
            M = Ec if "_c" in var else E
            if var.startswith("knn"):
                # item-kNN: keep the K most similar items of every item (centred cosine), score = sum over history
                K = int(var[3:].split("_")[0])
                Sim = M @ M.T
                Sim.fill_diagonal_(0)
                v, ix = torch.topk(Sim, K, dim=1)
                del Sim
                W = torch.zeros(N_ITEMS, N_ITEMS, device=dev).scatter_(1, ix, v.clamp_min(0))
            else:
                P = F.normalize(torch.zeros(N_USERS, M.shape[1], device=dev).index_add_(0, ut, M[itt] * wt[:, None]), dim=1)
            top = torch.empty(N_USERS, 200, dtype=torch.int64)
            for s in range(0, N_USERS, 4096):
                e = min(N_USERS, s + 4096)
                m = (ut >= s) & (ut < e)
                if var.startswith("knn"):
                    Xb = torch.sparse_coo_tensor(torch.stack([ut[m] - s, itt[m]]), wt[m], (e - s, N_ITEMS))
                    S = torch.sparse.mm(Xb, W)
                else:
                    S = P[s:e] @ M.T
                S[ut[m] - s, itt[m]] = -torch.inf
                top[s:e] = torch.topk(S, 200, dim=1).indices.cpu()
            if var.startswith("knn"):
                del W; torch.cuda.empty_cache()
            pred = {int(x): top[x].tolist() for x in gt}
            row = dict(model=name, profile=var, r20=recall_at_k(pred, gt, 20), r200=recall_at_k(pred, gt, 200))
            for k in (50, 100):
                keys = torch.arange(N_USERS, dtype=torch.int64).repeat_interleave(k) * N_ITEMS + top[:, :k].reshape(-1)
                hit = torch.isin(keys, vkeys); new = ~torch.isin(keys, union)
                row |= {f"top{k}_recall": hit.sum().item() / n_val,
                        f"top{k}_extra_vs_e009": (hit & new).sum().item() / n_val,
                        f"top{k}_new_per_user": new.sum().item() / N_USERS,
                        f"top{k}_new_precision": (hit & new).sum().item() / max(1, new.sum().item())}
            rows.append(row)
            log(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}))
    df = pd.DataFrame(rows)
    p = OUT / "e013_results.csv"
    if p.exists():
        old = pd.read_csv(p)
        df = pd.concat([old[~old.model.isin(names)], df], ignore_index=True)
    df.to_csv(p, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "images", "eval"])
    ap.add_argument("names", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "embed":
        embed_text(a.names or ["minilm", "bge"])
    elif a.cmd == "images":
        embed_images()
    else:
        evaluate(a.names or ["minilm", "bge"])
