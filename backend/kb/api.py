"""FastAPI router for Phase 1 ingestion, mounted at ``/admin/kb`` (admin-only).

Compatibility with the existing API: every existing route (``/``, ``/login``, ``/me``, ``/health``, ``/models``,
``/generate``, ``/search``, ``/ask``, ``/admin/documents``, ``/admin/upload``, ``/admin/policy``) is left exactly as
it is. All new routes live under the new ``/admin/kb`` prefix, so nothing is overwritten, and they reuse the
existing ``require_admin`` dependency from ``backend/auth.py``.

The router is deliberately thin: it adapts HTTP <-> ``KnowledgeBase`` calls and maps ``KBError`` to HTTP errors
``{"detail": {"code": ..., "message": ...}}``. Unexpected exceptions return a generic 500 (details go to the log only).
"""
from __future__ import annotations

import logging
import re
import threading
from typing import Callable, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field

from ..auth import require_admin
from .errors import KBError, PayloadTooLargeError
from .pipeline import KnowledgeBase

log = logging.getLogger("gateway.kb.api")
router = APIRouter(prefix="/admin/kb", tags=["Knowledge base (Phase 1)"])

_kb: Optional[KnowledgeBase] = None
_kb_lock = threading.Lock()


def get_kb() -> KnowledgeBase:
    """Process-wide KnowledgeBase built from the environment. Tests override it via ``dependency_overrides``."""
    global _kb
    with _kb_lock:
        if _kb is None:
            _kb = KnowledgeBase()
        return _kb


def to_http_error(exc: BaseException) -> HTTPException:
    """Pure mapping (unit-tested without FastAPI running)."""
    if isinstance(exc, KBError):
        return HTTPException(status_code=exc.status_code, detail=exc.to_dict())
    log.exception("unhandled error in knowledge-base API")
    return HTTPException(status_code=500, detail={"code": "internal_error", "message": "Internal error; see the server log."})


def _call(fn: Callable, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except HTTPException:
        raise
    except Exception as exc:
        raise to_http_error(exc)


# ---- request models ----------------------------------------------------------------------
class IngestDirectoryRequest(BaseModel):
    subdir: str = Field("", max_length=300, description="Sub-folder of the server's KB_CORPUS_DIR ('' = the root)")
    recursive: bool = True
    access_level: Optional[str] = Field(None, description="employee | admin; omit to derive from front-matter classification")
    allow_duplicate_content: bool = False


class AccessUpdateRequest(BaseModel):
    access_level: str = Field(..., description="employee | admin")


class RebuildRequest(BaseModel):
    rechunk: bool = Field(False, description="Also re-parse/re-chunk every stored document with the current chunking config")


def _doc(info) -> dict:
    return info.to_dict()


# ---- documents ---------------------------------------------------------------------------
@router.post("/documents", summary="Upload and ingest one Markdown document")
def upload_document(
    response: Response,
    file: UploadFile = File(...),
    access_level: Optional[str] = Form(None),
    allow_duplicate_content: bool = Form(False),
    force: bool = Form(False),
    user=Depends(require_admin),
    kb: KnowledgeBase = Depends(get_kb),
):
    def run():
        filename = re.split(r"[\\/]", file.filename or "")[-1]
        limit = kb.config.max_bytes
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise PayloadTooLargeError(f"document exceeds the {limit}-byte limit", limit=limit)
        res = kb.ingest_bytes(data, filename, access_level=access_level or None, actor=user.get("username", "unknown"),
                              allow_duplicate_content=allow_duplicate_content, force=force)
        if res.action in ("added", "restored"):
            response.status_code = 201
        return res.to_dict()
    try:
        return _call(run)
    finally:
        file.file.close()


@router.post("/ingest-directory", summary="Ingest a folder under the server's KB_CORPUS_DIR")
def ingest_directory(body: IngestDirectoryRequest, user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    return _call(lambda: kb.ingest_corpus_path(
        body.subdir, recursive=body.recursive, access_level=body.access_level or None,
        actor=user.get("username", "unknown"), allow_duplicate_content=body.allow_duplicate_content).to_dict())


@router.get("/documents", summary="List documents")
def list_documents(include_deleted: bool = False, department: Optional[str] = None, status: Optional[str] = None,
                   limit: int = Query(500, ge=1, le=1000), offset: int = Query(0, ge=0),
                   user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    def run():
        docs = [d for d in kb.list_documents(include_deleted=include_deleted)
                if (department is None or d.department == department) and (status is None or d.status == status)]
        return {"total": len(docs), "offset": offset, "limit": limit, "documents": [_doc(d) for d in docs[offset:offset + limit]]}
    return _call(run)


@router.get("/documents/{doc_id}", summary="One document (metadata + revision history)")
def get_document(doc_id: str, user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    def run():
        d = _doc(kb.get_document(doc_id))
        d["front_matter"] = kb.get_front_matter(doc_id)
        d["revisions"] = kb.get_revisions(doc_id)
        return d
    return _call(run)


@router.get("/documents/{doc_id}/chunks", summary="Chunks of the current revision")
def get_chunks(doc_id: str, include_text: bool = False, user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    def run():
        out = []
        for c in kb.get_chunks(doc_id):
            d = {k: getattr(c, k) for k in ("chunk_id", "doc_id", "title", "section", "heading_path", "part_index",
                                            "n_parts", "char_len", "content_hash", "metadata")}
            if include_text:
                d["text"] = c.text
            out.append(d)
        return {"doc_id": doc_id, "count": len(out), "chunks": out}
    return _call(run)


@router.get("/documents/{doc_id}/source", summary="Stored (normalised) Markdown source of a revision")
def get_source(doc_id: str, revision: Optional[int] = Query(None, ge=1), user=Depends(require_admin),
               kb: KnowledgeBase = Depends(get_kb)):
    return _call(lambda: {"doc_id": doc_id, "revision": revision, "text": kb.get_source_text(doc_id, revision)})


@router.patch("/documents/{doc_id}", summary="Change a document's access level (no re-embedding needed)")
def update_access(doc_id: str, body: AccessUpdateRequest, user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    return _call(lambda: kb.set_access_level(doc_id, body.access_level, actor=user.get("username", "unknown")).to_dict())


@router.delete("/documents/{doc_id}", summary="Delete a document (soft by default; purge=true removes all history)")
def delete_document(doc_id: str, purge: bool = False, user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    return _call(lambda: kb.delete_document(doc_id, purge=purge, actor=user.get("username", "unknown")))


@router.post("/documents/{doc_id}/reindex", summary="Re-parse and re-chunk the stored source, then sync vectors")
def reindex_document(doc_id: str, user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    return _call(lambda: kb.reindex_document(doc_id, actor=user.get("username", "unknown")).to_dict())


# ---- index / maintenance -----------------------------------------------------------------
@router.get("/index/status", summary="Vector index status")
def index_status(user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    return _call(kb.index_status)


@router.post("/index/sync", summary="Embed missing chunks / drop orphaned vectors")
def index_sync(user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    return _call(kb.sync_index)


@router.post("/index/rebuild", summary="Recompute ALL vectors (optionally re-chunk everything first)")
def index_rebuild(body: RebuildRequest = RebuildRequest(), user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    return _call(lambda: kb.rebuild_index(rechunk=body.rechunk, actor=user.get("username", "unknown")))


@router.get("/stats", summary="Counts by department / access level / status")
def stats(user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    return _call(kb.stats)


@router.get("/verify", summary="Integrity check (read-only)")
def verify(user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    return _call(kb.verify)


@router.get("/audit", summary="Recent audit events")
def audit(limit: int = Query(100, ge=1, le=1000), user=Depends(require_admin), kb: KnowledgeBase = Depends(get_kb)):
    return _call(lambda: {"events": kb.audit_log(limit)})
