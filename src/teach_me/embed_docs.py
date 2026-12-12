import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from teach_me.chunk_docs import chunk_docs
from teach_me.load_docs import load_docs

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_DIR = Path("cache")


def main() -> None:
    chunks = chunk_docs(load_docs())
    texts = [c["text"] for c in chunks]

    # First run downloads the model from Hugging Face (I think ~90 MB), then it's cached
    model = SentenceTransformer(MODEL_NAME)
    limit = model.max_seq_length
    print(f"model input limit: {limit} tokens")

    # Count REAL tokens with the model's own tokenizer (includes [CLS]/[SEP] markers)
    token_counts = [len(ids) for ids in model.tokenizer(texts)["input_ids"]]
    truncated = sum(n > limit for n in token_counts)
    print(f"tokens: avg {sum(token_counts) // len(token_counts)}, max {max(token_counts)}")
    print(f"truncated chunks: {truncated} of {len(chunks)}")

    # encode() batches the texts through the model; returns a numpy array
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)
    print(f"embeddings: shape {embeddings.shape}, dtype {embeddings.dtype}")

    CACHE_DIR.mkdir(exist_ok=True)
    np.save(CACHE_DIR / "embeddings.npy", embeddings)
    (CACHE_DIR / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    print(f"saved to {CACHE_DIR}/")


if __name__ == "__main__":
    main()