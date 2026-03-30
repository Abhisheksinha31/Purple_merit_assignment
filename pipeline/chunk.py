"""
pipeline/chunk.py
-----------------
Splits ingested documents into overlapping chunks suitable for RAG retrieval.

Chunking strategy:
  - chunk_size   = 400 tokens  → large enough to hold a full prerequisite statement + context
  - chunk_overlap = 80 tokens  → ensures prerequisite chains spanning paragraph boundaries
                                  are not silently split
  - separators   = section-aware → split on headings/blank lines first, then sentences,
                                    then words. Keeps "Prerequisites:" labels intact.

Usage:
    python pipeline/chunk.py

Requires:
    data/processed/docs.json   (output of ingest.py)

Output:
    data/processed/chunks.json — list of chunk dicts with metadata
"""

import os
import json
import tiktoken
from langchain.text_splitter import RecursiveCharacterTextSplitter

os.makedirs("data/processed", exist_ok=True)

# Use cl100k_base tokenizer (same as GPT-4 / text-embedding-ada) to count tokens accurately
TOKENIZER = tiktoken.get_encoding("cl100k_base")


def token_length(text: str) -> int:
    return len(TOKENIZER.encode(text))


def chunk_documents():
    input_path = "data/processed/docs.json"
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "data/processed/docs.json not found. Run pipeline/ingest.py first."
        )

    with open(input_path, "r", encoding="utf-8") as f:
        docs = json.load(f)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80,
        length_function=token_length,
        separators=[
            # Section-aware: split on these first to keep semantic units together
            "\n\n\n",
            "\n\n",
            "\nPrerequisites:",
            "\nRequired:",
            "\nCorequisites:",
            "\nCredit Restrictions:",
            "\nRepeat rules:",
            "\nGrading",
            "\nUnits:",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    chunks = []
    for doc in docs:
        splits = splitter.split_text(doc["text"])
        for i, split_text in enumerate(splits):
            chunk = {
                "chunk_id": f"{doc['id']}_chunk_{i:04d}",
                "doc_id": doc["id"],
                "source_title": doc["title"],
                "source_url": doc["url"],
                "doc_type": doc["type"],
                    "text": split_text,
                    "course_code": doc.get("course_code"),
                    "retrieval_group": doc.get("retrieval_group", "core"),
                "token_count": token_length(split_text),
            }
            chunks.append(chunk)

    output_path = "data/processed/chunks.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    # Stats
    avg_tokens = sum(c["token_count"] for c in chunks) / len(chunks) if chunks else 0
    by_type = {}
    for c in chunks:
        t = c["doc_type"]
        by_type[t] = by_type.get(t, 0) + 1

    print(f"{'='*50}")
    print(f"Chunking complete.")
    print(f"Total chunks: {len(chunks)}")
    print(f"Average tokens/chunk: {avg_tokens:.0f}")
    print(f"Chunks by type: {by_type}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    chunk_documents()
