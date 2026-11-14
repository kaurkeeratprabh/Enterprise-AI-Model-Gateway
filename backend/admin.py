import json
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from .auth import require_admin
from .ingestion import ingest_documents

router = APIRouter(prefix="/admin", tags=["Admin"])

DOCUMENTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "documentation"
    / "knowledge_base"
)

ACCESS_FILE = DOCUMENTS_DIR / "document_access.json"
POLICY_FILE = DOCUMENTS_DIR / "company_policy.json"

ALLOWED_EXTENSIONS = {".txt", ".pdf", ".docx"}


def load_access_levels():
    if not ACCESS_FILE.exists():
        return {}

    try:
        with open(ACCESS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return {}


def save_access_levels(access_levels):
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(ACCESS_FILE, "w", encoding="utf-8") as file:
        json.dump(access_levels, file, indent=4)


@router.get("/documents")
def list_documents(user=Depends(require_admin)):
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    access_levels = load_access_levels()
    documents = []

    ignored_files = {
        "document_access.json",
        "company_policy.json",
        "processed_documents.json",
        "document_embeddings.json"
    }

    for file_path in DOCUMENTS_DIR.iterdir():
        if not file_path.is_file():
            continue

        if file_path.name in ignored_files:
            continue

        if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

        documents.append({
            "filename": file_path.name,
            "access_level": access_levels.get(
                file_path.name, "employee"
            ),
            "size": file_path.stat().st_size
        })

    return documents


@router.post("/upload")
def upload_document(
    file: UploadFile = File(...),
    access_level: str = Form("employee"),
    user=Depends(require_admin)
):
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    if access_level not in {"employee", "admin"}:
        raise HTTPException(
            status_code=400,
            detail="Access level must be employee or admin."
        )

    filename = Path(file.filename or "").name

    if not filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename."
        )

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only TXT, PDF and DOCX files are supported."
        )

    destination = DOCUMENTS_DIR / filename

    if destination.exists():
        raise HTTPException(
            status_code=409,
            detail="A document with this filename already exists."
        )

    try:
        content = file.file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty."
            )

        destination.write_bytes(content)

        access_levels = load_access_levels()
        access_levels[filename] = access_level
        save_access_levels(access_levels)

        ingest_documents()

        return {
            "message": f"{filename} uploaded and processed successfully.",
            "filename": filename,
            "access_level": access_level
        }

    except HTTPException:
        raise

    except Exception as error:
        if destination.exists():
            destination.unlink()

        access_levels = load_access_levels()
        access_levels.pop(filename, None)
        save_access_levels(access_levels)

        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(error)}"
        )

    finally:
        file.file.close()


class PolicyUpdate(BaseModel):
    content: str


@router.get("/policy")
def get_policy(user=Depends(require_admin)):
    if not POLICY_FILE.exists():
        return {"content": ""}

    try:
        with open(POLICY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            return {"content": data.get("content", "")}

        return {"content": str(data)}

    except json.JSONDecodeError:
        with open(POLICY_FILE, "r", encoding="utf-8") as file:
            return {"content": file.read()}


@router.post("/policy")
def update_policy(
    policy: PolicyUpdate,
    user=Depends(require_admin)
):
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        with open(POLICY_FILE, "w", encoding="utf-8") as file:
            json.dump(
                {"content": policy.content},
                file,
                indent=4
            )

        return {"message": "Company policy updated successfully."}

    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save policy: {str(error)}"
        )