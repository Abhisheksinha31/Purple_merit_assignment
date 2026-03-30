"""
pipeline/embed.py
-----------------
Embeds all chunks using sentence-transformers/all-MiniLM-L6-v2
and stores them in a FAISS index with cosine similarity.

Why all-MiniLM-L6-v2?
  - Free, runs locally, no API cost
  - 384-dim dense embeddings; fast at inference
  - Strong semantic retrieval for factual academic text
  - Avoids OpenAI API dependency for the embedding step

Why FAISS IndexFlatIP after L2 normalisation?
  - L2-normalised inner product == cosine similarity
  - IndexFlatIP is exact (no approximation errors)
  - Simple, lightweight, no server required

Usage:
    python pipeline/embed.py

Requires:
    data/processed/chunks.json  (output of chunk.py)

Output:
    vectorstore/index.faiss
    vectorstore/metadata.json
"""

import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

os.makedirs("vectorstore", exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def build_index():
    chunks_path = "data/processed/chunks.json"
    if not os.path.exists(chunks_path):
        raise FileNotFoundError(
            "data/processed/chunks.json not found. Run pipeline/chunk.py first."
        )

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    texts = [c["text"] for c in chunks]
    print(f"Embedding {len(texts)} chunks...")

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,   # L2-normalise in-place → cosine via inner product
    )
    embeddings = embeddings.astype("float32")

    dim = embeddings.shape[1]
    print(f"Embedding dimension: {dim}")

    # Build FAISS flat index with inner product (= cosine after normalisation)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # Save index
    faiss.write_index(index, "vectorstore/index.faiss")

    # Save metadata separately (chunk dicts without text for fast lookup)
    metadata = [
        {
            "chunk_id": c["chunk_id"],
            "doc_id": c["doc_id"],
            "source_title": c["source_title"],
            "source_url": c["source_url"],
            "doc_type": c["doc_type"],
            "course_code": c.get("course_code"),
            "retrieval_group": c.get("retrieval_group", "core"),
            "text": c["text"],
        }
        for c in chunks
    ]
    with open("vectorstore/metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*50}")
    print(f"Index built successfully.")
    print(f"Total vectors: {index.ntotal}")
    print(f"Index saved to: vectorstore/index.faiss")
    print(f"Metadata saved to: vectorstore/metadata.json")


if __name__ == "__main__":
    build_index()
