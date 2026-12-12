import json

import numpy as np
from sentence_transformers import SentenceTransformer

from teach_me.embed_docs import CACHE_DIR, MODEL_NAME


def cosine_one(a: np.ndarray, b: np.ndarray) -> float:
    """Textbook cosine for two vectors. Used only to check the fast version."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def normalize(m: np.ndarray) -> np.ndarray:
    """Scale vectors to length 1. Works on one vector or a matrix of rows."""
    # axis=-1: length of each row; keepdims keeps shape (n, 1) so division broadcasts
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


def load_index() -> tuple[np.ndarray, np.ndarray, list[dict]]:
    raw = np.load(CACHE_DIR / "embeddings.npy")
    chunks = json.loads((CACHE_DIR / "chunks.json").read_text(encoding="utf-8"))
    # Stale-cache guard: rows and chunks must line up one-to-one
    if len(raw) != len(chunks):
        raise RuntimeError("cache out of sync: re-run embed_docs")
    return raw, normalize(raw), chunks


def search(query: str, model, emb: np.ndarray, chunks: list[dict], k: int = 5):
    q = normalize(model.encode(query))
    scores = emb @ q                       # all cosines in one multiply
    top = np.argsort(scores)[::-1][:k]     # argsort is ascending; reverse, take k
    return [(float(scores[i]), chunks[i]) for i in top]


if __name__ == "__main__":
    model = SentenceTransformer(MODEL_NAME)
    raw, emb, chunks = load_index()

    # Check the fast path against the textbook formula on one chunk
    q = model.encode("test")
    print("check:", np.isclose(cosine_one(q, raw[0]), (emb @ normalize(q))[0]))

    while True:
        query = input("\nsearch> ")
        if query.strip().lower() in ("quit", "exit"):
            break
        for score, chunk in search(query, model, emb, chunks):
            print(f"{score:.3f}  {chunk['path']}  |  {chunk['heading'][:70]}")