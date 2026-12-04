"""E117: stronger public pretrained embeddings of item_meta (Kaggle Rules 4; item_meta only, never reviews). Same documents as E013.
  bgel  BAAI/bge-large-en-v1.5 (MIT) ; qwen Qwen/Qwen3-Embedding-0.6B (Apache-2.0) ; clipl sentence-transformers/clip-ViT-L-14 (MIT, images of data/processed/img)"""
import sys, e013_embed as E13; from e013_embed import *
E13.MODELS.update(bgel="BAAI/bge-large-en-v1.5", qwen="Qwen/Qwen3-Embedding-0.6B", clipl="sentence-transformers/clip-ViT-L-14"); E13.LICENSES.update(bgel="MIT", qwen="Apache-2.0", clipl="MIT (OpenAI CLIP weights)")
import torch; from sentence_transformers import SentenceTransformer
def text(name, bs):
    docs = documents(); t = time.time(); torch.manual_seed(SEED); m = SentenceTransformer(E13.MODELS[name], device="cuda", model_kwargs={"torch_dtype": torch.float16}); m.max_seq_length = min(m.max_seq_length or 512, 512)
    X = m.encode(docs, batch_size=bs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32); assert np.isfinite(X).all() and len(X) == N_ITEMS
    np.save(EMB / f"{name}.npy", X); info = model_info(name, m) | dict(seconds=round(time.time() - t, 1), dtype="float16"); (EMB / f"{name}.json").write_text(json.dumps(info, indent=1)); log(json.dumps(info))
def image(name):
    from PIL import Image
    m = SentenceTransformer(E13.MODELS[name], device="cuda", model_kwargs={"torch_dtype": torch.float16}); t = time.time(); X = np.zeros((N_ITEMS, 768), np.float32); ok = np.zeros(N_ITEMS, bool)
    for s in range(0, N_ITEMS, 256):
        idx, ims = [], []
        for i in range(s, min(N_ITEMS, s + 256)):
            try: ims.append(Image.open(IMG / f"{i}.jpg").convert("RGB")); idx.append(i)
            except Exception: pass
        if ims: X[idx] = m.encode(ims, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False); ok[idx] = True
    assert np.isfinite(X).all(); np.save(EMB / f"{name}.npy", X); info = dict(name=name, model=E13.MODELS[name], license=E13.LICENSES[name], dim=768, items_with_image=int(ok.sum()), seconds=round(time.time() - t, 1))
    from huggingface_hub import HfApi
    info["revision"] = HfApi().model_info(E13.MODELS[name]).sha; (EMB / f"{name}.json").write_text(json.dumps(info, indent=1)); log(json.dumps(info))
for n in sys.argv[1:]: image(n) if n == "clipl" else text(n, 64 if n == "bgel" else 32)
