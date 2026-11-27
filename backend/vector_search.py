import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
EMBEDDINGS_FILE = BASE_DIR / "documentation" / "knowledge_base" / "document_embeddings.json"

_model = None
_cached_embeddings = None
_cached_metadata = None
_last_modified = None


def get_model():
    global _model

    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")

    return _model


def load_embeddings():
    global _cached_embeddings, _cached_metadata, _last_modified

    if not EMBEDDINGS_FILE.exists():
        return np.array([]), []

    modified = EMBEDDINGS_FILE.stat().st_mtime

    if _cached_embeddings is not None and modified == _last_modified:
        return _cached_embeddings, _cached_metadata

    with open(EMBEDDINGS_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    metadata = []
    vectors = []

    for document in documents:
        if "embedding" not in document:
            continue

        metadata.append({
            "source": document.get("source", "Unknown"),
            "content": document.get("content", ""),
            "access_level": document.get("access_level", "employee")
        })

        vectors.append(document["embedding"])

    _cached_embeddings = (
        np.array(vectors, dtype=np.float32)
        if vectors else np.array([])
    )
    _cached_metadata = metadata
    _last_modified = modified

    return _cached_embeddings, _cached_metadata


def search(query, top_k=3, role="employee"):
    embeddings, metadata = load_embeddings()

    if len(embeddings) == 0:
        return []

    # Filter permissions BEFORE ranking results.
    allowed_documents = []

    for index, document in enumerate(metadata):
        access = document["access_level"]

        if role == "admin" or access == "employee":
            allowed_documents.append((index, document))

    if not allowed_documents:
        return []

    model = get_model()

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )[0]

    results = []

    for index, document in allowed_documents:
        score = float(np.dot(query_embedding, embeddings[index]))

        results.append({
            "source": document["source"],
            "content": document["content"],
            "score": score
        })

    results.sort(key=lambda item: item["score"], reverse=True)

    return results[:top_k]