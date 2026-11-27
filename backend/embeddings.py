
from pathlib import Path
import json
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "documentation" / "knowledge_base"
    / "processed_documents.json"
)

OUTPUT_FILE = (
    BASE_DIR / "documentation" / "knowledge_base"
    / "document_embeddings.json"
)

MODEL_NAME = "all-MiniLM-L6-v2"


def generate_embeddings():
    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    texts = [doc["content"] for doc in documents]

    vectors = model.encode(texts, normalize_embeddings=True)

    for doc, vector in zip(documents, vectors):
        doc["embedding"] = vector.tolist()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(documents, file, indent=4)

    print(f"Embeddings generated: {len(documents)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    generate_embeddings()
