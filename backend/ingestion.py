import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = BASE_DIR / "documentation" / "knowledge_base"

PROCESSED_FILE = DOCUMENTS_DIR / "processed_documents.json"
EMBEDDINGS_FILE = DOCUMENTS_DIR / "document_embeddings.json"
ACCESS_FILE = DOCUMENTS_DIR / "document_access.json"

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80

_model = None


def get_model():
    global _model

    if _model is None:
        print("Loading embedding model...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")

    return _model


def load_access_levels():
    if not ACCESS_FILE.exists():
        return {}

    try:
        with open(ACCESS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return {}


def extract_text(file_path):
    extension = file_path.suffix.lower()

    if extension == ".txt":
        return file_path.read_text(encoding="utf-8", errors="ignore")

    if extension == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    if extension == ".docx":
        from docx import Document

        document = Document(str(file_path))
        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    return ""


def split_into_chunks(text):
    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def save_json(file_path, data):
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def ingest_documents():
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    access_levels = load_access_levels()

    processed_documents = []
    embedding_documents = []

    ignored_files = {
        "document_access.json",
        "company_policy.json",
        "processed_documents.json",
        "document_embeddings.json"
    }

    model = get_model()

    for file_path in DOCUMENTS_DIR.iterdir():

        if not file_path.is_file():
            continue

        if file_path.name in ignored_files:
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        print(f"Processing: {file_path.name}")

        try:
            text = extract_text(file_path)

            if not text.strip():
                print(f"Skipping empty document: {file_path.name}")
                continue

            chunks = split_into_chunks(text)

            access_level = access_levels.get(
                file_path.name,
                "employee"
            )

            if access_level not in {"employee", "admin"}:
                access_level = "employee"

            processed_documents.append({
                "filename": file_path.name,
                "access_level": access_level,
                "chunk_count": len(chunks),
                "content": text
            })

            embeddings = model.encode(
                chunks,
                normalize_embeddings=True
            )

            for index, chunk in enumerate(chunks):
                embedding_documents.append({
                    "source": file_path.name,
                    "content": chunk,
                    "access_level": access_level,
                    "embedding": embeddings[index].tolist()
                })

            print(
                f"Processed {file_path.name}: "
                f"{len(chunks)} chunks"
            )

        except Exception as error:
            print(
                f"Error processing {file_path.name}: {error}"
            )

    save_json(PROCESSED_FILE, processed_documents)
    save_json(EMBEDDINGS_FILE, embedding_documents)

    print("\nDocument ingestion completed.")
    print(f"Documents processed: {len(processed_documents)}")
    print(f"Chunks created: {len(embedding_documents)}")

    return {
        "documents_processed": len(processed_documents),
        "chunks_created": len(embedding_documents)
    }


if __name__ == "__main__":
    ingest_documents()