"""THE PHASE 1 -> PHASE 2 CONTRACT.

Phase 2 (retrieval wiring) must depend only on the names in this module (plus ``backend.chunking.Chunk`` and
``backend.retrieval.HybridIndex``, which already exist). Everything here is covered by
``tests/kb/test_interface_contract.py``, which pins names, signatures and field sets, so an accidental
change fails CI. Full prose spec: ``docs_phase1/PHASE2_INTERFACE.md``.

Guarantees Phase 2 may rely on
------------------------------
* ``KnowledgeBaseReader.generation()`` increases on EVERY committed change (ingest, update, delete, access
  change, re-chunk). Cache a ``HybridIndex`` keyed on ``IndexSnapshot.fingerprint`` or ``generation``.
* ``snapshot()`` never returns chunks of deleted documents, and never mixes access tiers when collapsing shared
  chunks; every chunk carries ``metadata['access_level']`` ('employee' | 'admin') so that role filtering can be
  applied BEFORE ranking via ``HybridIndex.search(..., filters=role_filters(role))``.
* ``snapshot().chunks[i]`` corresponds to ``snapshot().matrix[i]`` (when vectors are present), and
  ``IndexSnapshot.embedder(fallback)`` lets ``HybridIndex`` be built without re-embedding the corpus.
* Chunk IDs are unique within a snapshot. Document business status (``metadata['status']``), department,
  version and effective date are present in ``chunk.metadata`` when the document's front matter has them;
  Phase 2 owns the policy of filtering on them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from ..chunking import Chunk
from .errors import IndexUnavailableError
from .ids import embed_key
from .vectors import EmbedderLike, StoredVectorEmbedder

# --------------------------------------------------------------------------------------
# Roles (mirrors backend/vector_search.py: admin sees everything, any other role sees 'employee' only)
# --------------------------------------------------------------------------------------
ACCESS_BY_ROLE: Dict[str, List[str]] = {"admin": ["employee", "admin"], "employee": ["employee"]}


def allowed_access_levels(role: Optional[str]) -> List[str]:
    """Access levels a role may read. Unknown/None roles get the least privilege ('employee')."""
    return list(ACCESS_BY_ROLE.get(role or "", ["employee"]))


def role_filters(role: Optional[str]) -> Dict[str, List[str]]:
    """Filter dict for ``HybridIndex.search(filters=...)``; applied before ranking by retrieval.py."""
    return {"access_level": allowed_access_levels(role)}


# --------------------------------------------------------------------------------------
# Data objects
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DocumentInfo:
    doc_id: str
    title: str
    lifecycle: str                 # 'active' | 'deleted'   (storage lifecycle - NOT the business status)
    revision: int                  # 1, 2, 3 ... increments on each content change
    content_hash: str
    version: str                   # front-matter 'version' ("1.0")
    status: str                    # front-matter 'status' ("active", ...) - business status
    department: str
    classification: str
    effective_date: str
    access_level: str              # 'employee' | 'admin'
    access_level_source: str       # 'explicit' | 'classification' | 'default'
    source_path: str
    size_bytes: int
    chunk_count: int
    chunking_fingerprint: str
    created_at: str
    updated_at: str
    deleted_at: str = ""
    warnings: tuple = ()

    @classmethod
    def from_record(cls, r: dict) -> "DocumentInfo":
        return cls(
            doc_id=r["doc_id"], title=r["title"], lifecycle=r["lifecycle"], revision=r["revision"],
            content_hash=r["content_hash"], version=r.get("version", ""), status=r.get("status", ""),
            department=r.get("department", ""), classification=r.get("classification", ""),
            effective_date=r.get("effective_date", ""), access_level=r["access_level"],
            access_level_source=r.get("access_level_source", ""), source_path=r.get("source_path", ""),
            size_bytes=r.get("size_bytes", 0), chunk_count=r.get("chunk_count", 0),
            chunking_fingerprint=r.get("chunking_fingerprint", ""), created_at=r["created_at"],
            updated_at=r["updated_at"], deleted_at=r.get("deleted_at", ""), warnings=tuple(r.get("warnings", ())))

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["warnings"] = list(self.warnings)
        return d


@dataclass
class IndexSnapshot:
    """An immutable-by-convention view of the searchable corpus at one ``generation``."""
    generation: int
    dedupe: str                                # 'flag' | 'collapse'
    chunks: List[Chunk]
    matrix: Optional[np.ndarray]               # float32 (len(chunks), dim), row i == chunks[i]; None if vectors absent
    embedder_model: Optional[str]
    dim: Optional[int]
    fingerprint: str                           # changes iff the chunk set, texts, dedupe mode or model change
    stats: Dict[str, int] = field(default_factory=dict)

    def chunk_by_id(self) -> Dict[str, Chunk]:
        return {c.chunk_id: c for c in self.chunks}

    def embedder(self, fallback: Optional[EmbedderLike] = None) -> StoredVectorEmbedder:
        """Embedder to pass as ``HybridIndex(self.chunks, self.embedder(fallback))``.

        Chunk texts are served from the stored matrix; only text not in the snapshot (queries) goes to ``fallback``,
        which MUST be the same model as ``embedder_model``.
        """
        if self.matrix is None or self.dim is None:
            raise IndexUnavailableError("snapshot has no vectors; call KnowledgeBase.sync_index() first")
        vectors = {embed_key(c.embed_text): self.matrix[i] for i, c in enumerate(self.chunks)}
        return StoredVectorEmbedder(vectors, self.embedder_model or "unknown", self.dim, fallback)


@dataclass
class IngestResult:
    doc_id: str
    action: str                    # added | updated | restored | unchanged | metadata_updated | reindexed
    revision: int
    content_hash: str
    access_level: str
    chunk_count: int
    chunks_added: int = 0
    chunks_removed: int = 0
    chunks_unchanged: int = 0
    warnings: List[str] = field(default_factory=list)
    operation_id: str = ""
    source_path: str = ""
    index: dict = field(default_factory=dict)      # index status after the call (empty for batch members)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class BatchItem:
    source_path: str
    outcome: str                   # an IngestResult.action, or 'failed' | 'skipped'
    doc_id: str = ""
    error_code: str = ""
    error: str = ""
    warnings: List[str] = field(default_factory=list)


@dataclass
class BatchReport:
    operation_id: str
    items: List[BatchItem] = field(default_factory=list)
    index: dict = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for i in self.items:
            out[i.outcome] = out.get(i.outcome, 0) + 1
        return out

    def to_dict(self) -> dict:
        return {"operation_id": self.operation_id, "counts": self.counts(),
                "items": [i.__dict__ for i in self.items], "notes": self.notes, "index": self.index}


# --------------------------------------------------------------------------------------
# The reader protocol Phase 2 codes against
# --------------------------------------------------------------------------------------
@runtime_checkable
class KnowledgeBaseReader(Protocol):
    def generation(self) -> int: ...

    def snapshot(self, dedupe: Optional[str] = None, require_vectors: bool = True) -> IndexSnapshot: ...

    def list_documents(self, include_deleted: bool = False, role: Optional[str] = None) -> List[DocumentInfo]: ...

    def get_document(self, doc_id: str) -> DocumentInfo: ...

    def get_chunks(self, doc_id: str) -> List[Chunk]: ...

    def get_chunk(self, chunk_id: str, dedupe: Optional[str] = None) -> Optional[Chunk]: ...

    def index_status(self) -> dict: ...
