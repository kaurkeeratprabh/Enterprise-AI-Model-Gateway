"""``KnowledgeBase``: the Phase 1 service (ingest -> parse -> chunk -> persist -> index).

Uses, unchanged: ``backend.chunking`` (parse_front_matter, chunk_document, annotate_shared, collapse_shared) and
the ``backend.retrieval`` embedder classes. It does NOT import ``backend.ingestion``/``vector_search`` and never
touches ``documentation/knowledge_base``.

Semantics (see README "Duplicate handling"):
  same doc_id + same content            -> 'unchanged' (no write, no new revision)
  same doc_id + different content       -> 'updated'   (revision + 1, old revision kept in history)
  same doc_id after soft delete         -> 'restored'  (revision + 1)
  different doc_id + identical body     -> DuplicateContentError (409) unless allow_duplicate_content=True
  two files in one batch, same doc_id   -> both 'failed' (document_id_conflict); nothing is silently overwritten
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..chunking import Chunk, ChunkingConfig, annotate_shared, chunk_document, collapse_shared
from .config import ACCESS_LEVELS, KBConfig
from .errors import (DocumentIdConflictError, DocumentNotFoundError, DuplicateContentError, InvalidArgumentError,
                     IndexUnavailableError, KBError, ParseError, PathNotAllowedError, StorageError)
from .ids import chunk_file_token, embed_key
from .interfaces import (BatchItem, BatchReport, DocumentInfo, IndexSnapshot, IngestResult, allowed_access_levels)
from .parsing import ParsedDocument, check_extension, parse_document, resolve_access_level
from .store import Catalog, FileKBStore, utcnow
from .vectors import VectorStore, make_embedder

log = logging.getLogger("gateway.kb")
CHUNKER_REV = "phase0-section-aware-v1"          # bump if backend/chunking.py behaviour is ever changed
_UNSET = object()


def _op_id() -> str:
    return uuid.uuid4().hex[:12]


def chunking_fingerprint(cfg: ChunkingConfig) -> str:
    payload = json.dumps([CHUNKER_REV, cfg.max_chars, cfg.contextual_header], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _version_tuple(v: str):
    try:
        return tuple(int(p) for p in v.strip().split("."))
    except ValueError:
        return None


class KnowledgeBase:
    def __init__(self, config: Optional[KBConfig] = None, embedder=_UNSET, store: Optional[FileKBStore] = None):
        self.config = config or KBConfig.from_env()
        self.store = store or FileKBStore(self.config.data_dir, self.config.lock_timeout_s, self.config.lock_stale_s)
        self.vectors = VectorStore(self.store, self.config.embed_batch_size)
        self._embedder = embedder
        self._embedder_error = ""
        self._emb_lock = threading.Lock()

    # ==================================================================================
    # embedder (lazy; a failure to load the model never blocks ingestion)
    # ==================================================================================
    def _get_embedder(self):
        with self._emb_lock:
            if self._embedder is _UNSET:
                try:
                    self._embedder = make_embedder(self.config.embedder)
                except Exception as exc:                      # missing package, no model files, no memory ...
                    self._embedder, self._embedder_error = None, f"{type(exc).__name__}: {exc}"
                    log.error("embedder %r unavailable: %s", self.config.embedder, self._embedder_error)
            return self._embedder

    def reset_embedder(self) -> None:
        with self._emb_lock:
            self._embedder, self._embedder_error = _UNSET, ""

    # ==================================================================================
    # ingestion
    # ==================================================================================
    def ingest_bytes(self, data, filename: str, *, source_path: Optional[str] = None, access_level: Optional[str] = None,
                     actor: str = "system", allow_duplicate_content: bool = False, force: bool = False,
                     sync_index: bool = True) -> IngestResult:
        op, sp = _op_id(), source_path or filename
        try:
            parsed = parse_document(data, sp, self.config)
            res = self._ingest_parsed(parsed, access_level, actor, allow_duplicate_content, force, op)
        except KBError as exc:
            log.warning("ingest op=%s file=%s failed code=%s msg=%s", op, sp[:120], exc.code, exc.message)
            self._audit(op, "ingest", actor, outcome="failed", source_path=sp[:200], error_code=exc.code)
            raise
        except Exception:
            log.exception("ingest op=%s file=%s crashed", op, sp[:120])
            self._audit(op, "ingest", actor, outcome="failed", source_path=sp[:200], error_code="internal_error")
            raise
        if sync_index:
            res.index = self.sync_index()
        return res

    def ingest_file(self, path, **kw) -> IngestResult:
        p = Path(path)
        check_extension(p.name, self.config.extensions)
        if p.stat().st_size > self.config.max_bytes:
            from .errors import PayloadTooLargeError
            raise PayloadTooLargeError(f"document is {p.stat().st_size} bytes; limit is {self.config.max_bytes}")
        return self.ingest_bytes(p.read_bytes(), p.name, **kw)

    def ingest_directory(self, root, *, recursive: bool = True, access_level: Optional[str] = None, actor: str = "system",
                         allow_duplicate_content: bool = False, sync_index: bool = True) -> BatchReport:
        root = Path(root)
        if not root.is_dir():
            raise InvalidArgumentError("not a directory", path=root.name)
        op = _op_id()
        report = BatchReport(operation_id=op)
        candidates = sorted(p for p in (root.rglob("*") if recursive else root.glob("*"))
                            if p.is_file() and p.suffix.lower() in self.config.extensions)
        parsed_ok: List[ParsedDocument] = []
        for p in candidates:
            rel = p.relative_to(root).as_posix()
            if p.is_symlink() or any(part.startswith(".") for part in p.relative_to(root).parts):
                report.items.append(BatchItem(rel, "skipped", error_code="skipped", error="hidden file or symlink"))
                continue
            try:
                if p.stat().st_size > self.config.max_bytes:
                    from .errors import PayloadTooLargeError
                    raise PayloadTooLargeError(f"document is {p.stat().st_size} bytes; limit is {self.config.max_bytes}")
                parsed_ok.append(parse_document(p.read_bytes(), rel, self.config))
            except KBError as exc:
                report.items.append(BatchItem(rel, "failed", error_code=exc.code, error=exc.message))
                log.warning("batch op=%s file=%s failed code=%s msg=%s", op, rel[:120], exc.code, exc.message)
            except OSError as exc:
                report.items.append(BatchItem(rel, "failed", error_code="io_error", error=exc.strerror or "read error"))

        by_id: Dict[str, List[ParsedDocument]] = {}
        for d in parsed_ok:
            by_id.setdefault(d.doc_id, []).append(d)
        for doc_id, docs in by_id.items():
            if len(docs) > 1:
                err = DocumentIdConflictError(f"{len(docs)} files in this batch claim document ID {doc_id}",
                                              files=[d.source_path for d in docs])
                for d in docs:
                    report.items.append(BatchItem(d.source_path, "failed", doc_id, err.code, err.message))
                log.warning("batch op=%s doc_id conflict %s files=%s", op, doc_id, [d.source_path for d in docs])
        for d in parsed_ok:
            if len(by_id[d.doc_id]) > 1:
                continue
            try:
                r = self._ingest_parsed(d, access_level, actor, allow_duplicate_content, False, op)
                report.items.append(BatchItem(d.source_path, r.action, r.doc_id, warnings=r.warnings))
            except KBError as exc:
                report.items.append(BatchItem(d.source_path, "failed", d.doc_id, exc.code, exc.message))
                self._audit(op, "ingest", actor, outcome="failed", source_path=d.source_path, doc_id=d.doc_id, error_code=exc.code)
                log.warning("batch op=%s doc=%s failed code=%s msg=%s", op, d.doc_id, exc.code, exc.message)
            except Exception as exc:                                  # isolate unexpected faults to one file
                log.exception("batch op=%s doc=%s crashed", op, d.doc_id)
                report.items.append(BatchItem(d.source_path, "failed", d.doc_id, "internal_error", type(exc).__name__))
        report.notes.extend(self._check_manifest(root, parsed_ok))
        log.info("batch op=%s root=%s counts=%s", op, root.name, report.counts())
        self._audit(op, "ingest_directory", actor, outcome="ok", counts=report.counts())
        if sync_index:
            report.index = self.sync_index()
        return report

    def ingest_corpus_path(self, subdir: str = "", **kw) -> BatchReport:
        """Server-side directory ingest, confined to ``KBConfig.corpus_root``."""
        root = self.config.corpus_root
        if root is None:
            raise InvalidArgumentError("server-side directory ingest is disabled: set KB_CORPUS_DIR")
        base = Path(root).resolve()
        target = (base / (subdir or "")).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            raise PathNotAllowedError("path is outside the configured corpus directory") from None
        return self.ingest_directory(target, **kw)

    # ----------------------------------------------------------------------------------
    def _ingest_parsed(self, parsed: ParsedDocument, access_level, actor, allow_dup, force, op) -> IngestResult:
        cfg = self.config
        fp = chunking_fingerprint(cfg.chunking)
        with self.store.catalog_lock():
            cat = self.store.read_catalog()
            self._check_case_collision(cat, parsed.doc_id)
            existing = cat.documents.get(parsed.doc_id)
            warnings = list(parsed.warnings)

            access, source = resolve_access_level(access_level, parsed.classification, cfg)
            if access_level in (None, "") and existing and existing.get("access_level_source") == "explicit":
                kept = existing["access_level"]                      # an admin's explicit decision is sticky ...
                if kept != access and "admin" in (kept, access):     # ... but never loosened below the classification
                    kept = "admin"
                    warnings.append("classification requires 'admin'; explicit 'employee' setting was tightened")
                access, source = kept, "explicit"

            if not allow_dup:
                for other in cat.documents.values():
                    if (other["lifecycle"] == "active" and other["doc_id"] != parsed.doc_id
                            and other.get("body_hash") == parsed.body_hash):
                        raise DuplicateContentError(
                            f"body is identical to existing document {other['doc_id']}", existing_doc_id=other["doc_id"])

            if existing is None:
                action, revision = "added", 1
            elif existing["lifecycle"] == "deleted":
                action, revision = "restored", existing["revision"] + 1
            elif existing["content_hash"] == parsed.content_hash:
                if force:
                    action, revision = "reindexed", existing["revision"]
                elif access != existing["access_level"]:
                    action, revision = "metadata_updated", existing["revision"]
                else:
                    log.info("ingest op=%s doc=%s unchanged rev=%s", op, parsed.doc_id, existing["revision"])
                    return IngestResult(parsed.doc_id, "unchanged", existing["revision"], parsed.content_hash, access,
                                        existing["chunk_count"], chunks_unchanged=existing["chunk_count"],
                                        warnings=warnings, operation_id=op, source_path=existing.get("source_path", ""))
            else:
                action, revision = "updated", existing["revision"] + 1
                old_v, new_v = existing.get("version", ""), parsed.version
                if old_v and old_v == new_v:
                    warnings.append(f"content changed but front-matter version is still '{new_v}'")
                elif _version_tuple(old_v) and _version_tuple(new_v) and _version_tuple(new_v) < _version_tuple(old_v):
                    warnings.append(f"front-matter version went backwards ({old_v} -> {new_v})")

            chunks = chunk_document(parsed.text, parsed.source_path, cfg.chunking)
            if not chunks:
                raise ParseError("document produced no indexable chunks")
            wrong = sorted({c.doc_id for c in chunks if c.doc_id != parsed.doc_id})
            if wrong:                                                 # defensive: IDs must never disagree
                raise ParseError("chunker produced a different document ID", got=wrong[:3], expected=parsed.doc_id)
            for c in chunks:
                c.metadata["access_level"] = access
                c.metadata["doc_revision"] = str(revision)
            ids = [c.chunk_id for c in chunks]
            if len(set(ids)) != len(ids):
                raise ParseError("chunker produced duplicate chunk IDs")

            old_file = existing.get("chunk_file", "") if existing and existing["lifecycle"] == "active" else ""
            old_keys = set()
            if old_file:
                try:
                    old_keys = {(d["chunk_id"], d["content_hash"]) for d in self.store.read_chunks(old_file)}
                except StorageError:
                    log.warning("op=%s doc=%s previous chunk file unreadable; diff skipped", op, parsed.doc_id)
            new_keys = {(c.chunk_id, c.content_hash) for c in chunks}

            token = chunk_file_token(parsed.content_hash, fp, access, revision)
            chunk_file = self.store.chunk_file_name(parsed.doc_id, token)
            now = utcnow()
            rec = {
                "doc_id": parsed.doc_id, "title": parsed.title, "lifecycle": "active", "revision": revision,
                "content_hash": parsed.content_hash, "body_hash": parsed.body_hash, "version": parsed.version,
                "status": parsed.status, "department": parsed.department, "classification": parsed.classification,
                "effective_date": parsed.effective_date, "access_level": access, "access_level_source": source,
                "source_path": parsed.source_path, "size_bytes": parsed.size_bytes, "chunk_count": len(chunks),
                "chunk_file": chunk_file, "chunking_fingerprint": fp, "front_matter": parsed.front_matter,
                "warnings": warnings, "created_at": existing["created_at"] if existing else now, "updated_at": now,
                "revisions": list(existing.get("revisions", [])) if existing else [],
            }
            if action in ("added", "updated", "restored"):
                rec["revisions"].append({
                    "revision": revision, "content_hash": parsed.content_hash, "version": parsed.version, "change": action,
                    "ingested_at": now, "actor": actor, "size_bytes": parsed.size_bytes, "chunk_count": len(chunks),
                    "source_path": parsed.source_path})
            blob_is_new = not self.store.has_blob(parsed.content_hash)
            try:
                self.store.write_blob(parsed.content_hash, parsed.text)
                self.store.write_chunks(chunk_file, [c.to_dict() for c in chunks])
                cat.documents[parsed.doc_id] = rec
                self.store.write_catalog(cat)                         # commit point
            except BaseException:
                if chunk_file != old_file:
                    self.store.delete_chunk_file(chunk_file)
                if blob_is_new:
                    self.store.delete_blob(parsed.content_hash)
                raise
            if old_file and old_file != chunk_file:
                self.store.delete_chunk_file(old_file)

        res = IngestResult(parsed.doc_id, action, revision, parsed.content_hash, access, len(chunks),
                           chunks_added=len(new_keys - old_keys), chunks_removed=len(old_keys - new_keys),
                           chunks_unchanged=len(new_keys & old_keys), warnings=warnings, operation_id=op,
                           source_path=parsed.source_path)
        log.info("ingest op=%s doc=%s action=%s rev=%d chunks=%d +%d -%d warnings=%d", op, res.doc_id, action, revision,
                 len(chunks), res.chunks_added, res.chunks_removed, len(warnings))
        self._audit(op, "ingest", actor, outcome="ok", doc_id=res.doc_id, action=action, revision=revision,
                    content_hash=res.content_hash, access_level=access)
        return res

    @staticmethod
    def _check_case_collision(cat: Catalog, doc_id: str) -> None:
        for other in cat.documents:
            if other != doc_id and other.casefold() == doc_id.casefold():
                raise DocumentIdConflictError(f"document ID '{doc_id}' differs only by case from existing '{other}'")

    def _check_manifest(self, root: Path, docs: List[ParsedDocument]) -> List[str]:
        """Advisory cross-check against corpus_manifest.csv (front matter stays the source of truth)."""
        mp = root / "corpus_manifest.csv"
        if not mp.is_file():
            return []
        notes: List[str] = []
        try:
            with open(mp, encoding="utf-8-sig", newline="") as fh:
                rows = {r.get("document_id", "").strip().upper(): r for r in csv.DictReader(fh)}
        except (OSError, csv.Error, UnicodeDecodeError) as exc:
            return [f"corpus_manifest.csv could not be read: {type(exc).__name__}"]
        seen = set()
        for d in docs:
            row = rows.get(d.doc_id.upper())
            seen.add(d.doc_id.upper())
            if row is None:
                notes.append(f"{d.doc_id}: not listed in corpus_manifest.csv")
                continue
            for key in ("department", "title", "version", "status", "classification", "effective_date"):
                if key in row and str(row[key]).strip() != str(d.front_matter.get(key, "")).strip():
                    notes.append(f"{d.doc_id}: manifest {key}='{row[key]}' != front matter '{d.front_matter.get(key, '')}'")
        notes.extend(f"{k}: listed in corpus_manifest.csv but no matching file ingested" for k in sorted(set(rows) - seen) if k)
        return notes

    # ==================================================================================
    # lifecycle: delete / re-index / access
    # ==================================================================================
    def delete_document(self, doc_id: str, *, purge: bool = False, actor: str = "system", sync_index: bool = True) -> dict:
        op = _op_id()
        with self.store.catalog_lock():
            cat = self.store.read_catalog()
            rec = cat.documents.get(doc_id)
            if rec is None:
                raise DocumentNotFoundError(f"document {doc_id} not found", doc_id=doc_id)
            if rec["lifecycle"] == "deleted" and not purge:
                return {"doc_id": doc_id, "action": "unchanged", "operation_id": op, "index": {}}
            old_file = rec.get("chunk_file", "")
            if purge:
                del cat.documents[doc_id]
                action = "purged"
            else:
                now = utcnow()
                rec.update(lifecycle="deleted", deleted_at=now, updated_at=now, chunk_file="", chunk_count=0)
                action = "deleted"
            self.store.write_catalog(cat)
            if old_file:
                self.store.delete_chunk_file(old_file)
            if purge:
                self.store.collect_garbage(cat)                       # drops now-unreferenced blobs / chunk files
        log.info("delete op=%s doc=%s action=%s", op, doc_id, action)
        self._audit(op, "delete", actor, outcome="ok", doc_id=doc_id, action=action)
        return {"doc_id": doc_id, "action": action, "operation_id": op, "index": self.sync_index() if sync_index else {}}

    def reindex_document(self, doc_id: str, *, actor: str = "system", sync_index: bool = True) -> IngestResult:
        """Re-parse and re-chunk the STORED source of the current revision (e.g. after a chunking-config change)."""
        op = _op_id()
        rec = self._active_record(doc_id)
        text = self.store.read_blob(rec["content_hash"])
        parsed = parse_document(text, rec["source_path"] or f"{doc_id}.md", self.config)
        res = self._ingest_parsed(parsed, None, actor, True, True, op)
        if sync_index:
            res.index = self.sync_index()
        return res

    def reindex_all(self, *, actor: str = "system", sync_index: bool = True) -> BatchReport:
        op = _op_id()
        report = BatchReport(operation_id=op)
        for info in self.list_documents():
            try:
                r = self.reindex_document(info.doc_id, actor=actor, sync_index=False)
                report.items.append(BatchItem(r.source_path, r.action, r.doc_id, warnings=r.warnings))
            except KBError as exc:
                report.items.append(BatchItem(info.source_path, "failed", info.doc_id, exc.code, exc.message))
        if sync_index:
            report.index = self.sync_index()
        return report

    def set_access_level(self, doc_id: str, access_level: str, *, actor: str = "system", sync_index: bool = True) -> IngestResult:
        if access_level not in ACCESS_LEVELS:
            raise InvalidArgumentError(f"access_level must be one of {ACCESS_LEVELS}")
        op = _op_id()
        rec = self._active_record(doc_id)
        text = self.store.read_blob(rec["content_hash"])
        parsed = parse_document(text, rec["source_path"] or f"{doc_id}.md", self.config)
        res = self._ingest_parsed(parsed, access_level, actor, True, False, op)
        if sync_index:
            res.index = self.sync_index()
        return res

    def _active_record(self, doc_id: str) -> dict:
        rec = self.store.read_catalog().documents.get(doc_id)
        if rec is None or rec["lifecycle"] != "active":
            raise DocumentNotFoundError(f"document {doc_id} not found", doc_id=doc_id)
        return rec

    # ==================================================================================
    # index
    # ==================================================================================
    def _active_chunks(self, cat: Catalog) -> List[Chunk]:
        out: List[Chunk] = []
        for doc_id in sorted(cat.documents):
            rec = cat.documents[doc_id]
            if rec["lifecycle"] == "active" and rec.get("chunk_file"):
                out.extend(self._load_chunks(rec["chunk_file"]))
        return out

    def _load_chunks(self, chunk_file: str) -> List[Chunk]:
        try:
            return [Chunk(**d) for d in self.store.read_chunks(chunk_file)]
        except TypeError as exc:
            raise StorageError(f"chunk file {chunk_file} does not match the Chunk schema") from exc

    def _view(self, chunks: List[Chunk], dedupe: str) -> List[Chunk]:
        """Corpus-level shared-text handling, done at READ time so persistence stays per-document.

        Chunks are partitioned by (access_level, status) BEFORE shared-text detection, so a shared chunk can never
        reveal a restricted document's ID to an employee-level reader or inherit another document's status.
        """
        if dedupe not in ("flag", "collapse"):
            raise InvalidArgumentError("dedupe must be 'flag' or 'collapse'")
        parts: Dict[tuple, List[Chunk]] = {}
        for c in chunks:
            parts.setdefault((c.metadata.get("access_level", ""), c.metadata.get("status", "")), []).append(c)
        out: List[Chunk] = []
        for key in sorted(parts):
            part = parts[key]
            owners = annotate_shared(part, self.config.chunking.shared_min_docs)
            if dedupe == "flag":
                out.extend(part)
                continue
            doc_meta = {}
            for c in part:
                doc_meta.setdefault(c.doc_id, c.metadata)
            for c in collapse_shared(part, owners):
                if c.doc_id == "(shared)":
                    metas = [doc_meta[d] for d in c.doc_ids]
                    c.metadata = {k: v for k, v in metas[0].items() if all(m.get(k) == v for m in metas)}
                    c.source_path = "(shared)"
                out.append(c)
        return out

    def snapshot(self, dedupe: Optional[str] = None, require_vectors: bool = True) -> IndexSnapshot:
        dedupe = dedupe or self.config.dedupe
        cat = self.store.read_catalog()
        chunks = self._view(self._active_chunks(cat), dedupe)
        keys = [embed_key(c.embed_text) for c in chunks]
        vs = self.vectors.load()
        pos = {k: i for i, k in enumerate(vs.keys)}
        missing = sum(1 for k in keys if k not in pos)
        matrix = None
        if chunks and not missing and vs.dim:
            matrix = vs.matrix[[pos[k] for k in keys]].astype(np.float32, copy=True)
        elif not chunks and vs.dim:
            matrix = np.zeros((0, vs.dim), dtype=np.float32)
        elif chunks and require_vectors:
            raise IndexUnavailableError(f"{missing} of {len(chunks)} chunk vectors are missing; run sync_index()",
                                        missing=missing, chunks=len(chunks))
        fp = hashlib.sha256(json.dumps(
            [dedupe, vs.model_name, [(c.chunk_id, c.content_hash, k) for c, k in zip(chunks, keys)]]).encode()).hexdigest()[:16]
        stats = {"documents": len({d for c in chunks for d in c.doc_ids}), "chunks": len(chunks),
                 "shared_chunks": sum(c.is_shared for c in chunks)}
        return IndexSnapshot(cat.generation, dedupe, chunks, matrix, vs.model_name, vs.dim, fp, stats)

    def index_status(self) -> dict:
        cat = self.store.read_catalog()
        chunks = self._view(self._active_chunks(cat), self.config.dedupe)
        needed = {embed_key(c.embed_text) for c in chunks}
        try:
            vs = self.vectors.load()
            err = ""
        except IndexUnavailableError as exc:
            vs, err = None, exc.message
        have = set(vs.keys) if vs else set()
        missing, orphan = len(needed - have), len(have - needed)
        if err:
            state = "corrupt"
        elif not chunks:
            state = "empty"
        elif missing or orphan:
            state = "stale"
        else:
            state = "current"
        return {"state": state, "generation": cat.generation, "dedupe": self.config.dedupe, "chunks": len(chunks),
                "vectors_missing": missing, "vectors_orphaned": orphan,
                "vector_model": vs.model_name if vs else None, "vector_dim": vs.dim if vs else None,
                "built_at": vs.built_at if vs else "", "embedder_configured": self.config.embedder,
                "embedder_error": self._embedder_error, "error": err}

    def sync_index(self, force: bool = False) -> dict:
        """Create/update the vector index so it covers exactly the current chunks. Embeds only what is missing."""
        cat = self.store.read_catalog()
        chunks = self._view(self._active_chunks(cat), self.config.dedupe)
        needed: Dict[str, str] = {}
        for c in chunks:
            needed.setdefault(embed_key(c.embed_text), c.embed_text)
        embedder = self._get_embedder()
        rep = self.vectors.sync(needed, embedder, force=force)
        if embedder is None and rep.missing_after and not rep.error:
            rep.error = self._embedder_error or "no embedder configured (KB_EMBEDDER=none)"
        st = self.index_status()
        st["sync"] = rep.to_dict()
        if rep.error:
            log.error("index sync incomplete: %s", rep.error)
        else:
            log.info("index sync added=%d reused=%d removed=%d state=%s", rep.added, rep.reused, rep.removed, st["state"])
        return st

    def rebuild_index(self, *, rechunk: bool = False, actor: str = "system") -> dict:
        self.reset_embedder()
        if rechunk:
            rep = self.reindex_all(actor=actor, sync_index=False)
            out = self.sync_index(force=True)
            out["rechunk"] = rep.to_dict()["counts"]
            return out
        return self.sync_index(force=True)

    # ==================================================================================
    # reads (also the Phase 2 reader interface)
    # ==================================================================================
    def generation(self) -> int:
        return self.store.read_catalog().generation

    def list_documents(self, include_deleted: bool = False, role: Optional[str] = None) -> List[DocumentInfo]:
        cat = self.store.read_catalog()
        allowed = None if role is None else set(allowed_access_levels(role))
        out = []
        for doc_id in sorted(cat.documents):
            r = cat.documents[doc_id]
            if r["lifecycle"] == "deleted" and not include_deleted:
                continue
            if allowed is not None and r["access_level"] not in allowed:
                continue
            out.append(DocumentInfo.from_record(r))
        return out

    def get_document(self, doc_id: str) -> DocumentInfo:
        r = self.store.read_catalog().documents.get(doc_id)
        if r is None:
            raise DocumentNotFoundError(f"document {doc_id} not found", doc_id=doc_id)
        return DocumentInfo.from_record(r)

    def get_revisions(self, doc_id: str) -> List[dict]:
        r = self.store.read_catalog().documents.get(doc_id)
        if r is None:
            raise DocumentNotFoundError(f"document {doc_id} not found", doc_id=doc_id)
        return [dict(x) for x in r.get("revisions", [])]

    def get_front_matter(self, doc_id: str) -> Dict[str, str]:
        r = self.store.read_catalog().documents.get(doc_id)
        if r is None:
            raise DocumentNotFoundError(f"document {doc_id} not found", doc_id=doc_id)
        return dict(r.get("front_matter", {}))

    def get_chunks(self, doc_id: str) -> List[Chunk]:
        return self._load_chunks(self._active_record(doc_id)["chunk_file"])

    def get_chunk(self, chunk_id: str, dedupe: Optional[str] = None) -> Optional[Chunk]:
        if "#" in chunk_id and not chunk_id.startswith("SHARED#"):
            doc_id = chunk_id.split("#", 1)[0]
            rec = self.store.read_catalog().documents.get(doc_id)
            if rec and rec["lifecycle"] == "active":
                return next((c for c in self._load_chunks(rec["chunk_file"]) if c.chunk_id == chunk_id), None)
            return None
        snap = self.snapshot(dedupe, require_vectors=False)
        return snap.chunk_by_id().get(chunk_id)

    def get_source_text(self, doc_id: str, revision: Optional[int] = None) -> str:
        rec = self.store.read_catalog().documents.get(doc_id)
        if rec is None:
            raise DocumentNotFoundError(f"document {doc_id} not found", doc_id=doc_id)
        if revision is None:
            if rec["lifecycle"] != "active":
                raise DocumentNotFoundError(f"document {doc_id} is deleted", doc_id=doc_id)
            return self.store.read_blob(rec["content_hash"])
        for r in rec.get("revisions", []):
            if r["revision"] == revision:
                return self.store.read_blob(r["content_hash"])
        raise DocumentNotFoundError(f"revision {revision} of {doc_id} not found", doc_id=doc_id)

    def stats(self) -> dict:
        cat = self.store.read_catalog()
        fp = chunking_fingerprint(self.config.chunking)
        active = [r for r in cat.documents.values() if r["lifecycle"] == "active"]
        by: Dict[str, Dict[str, int]] = {"department": {}, "access_level": {}, "status": {}}
        for r in active:
            for k in by:
                by[k][r.get(k, "") or "(none)"] = by[k].get(r.get(k, "") or "(none)", 0) + 1
        return {"generation": cat.generation, "documents_active": len(active),
                "documents_deleted": len(cat.documents) - len(active), "chunks": sum(r["chunk_count"] for r in active),
                "by": by, "documents_with_stale_chunking": sorted(r["doc_id"] for r in active if r.get("chunking_fingerprint") != fp),
                "chunking": {"max_chars": self.config.chunking.max_chars, "dedupe": self.config.dedupe, "fingerprint": fp},
                "data_dir": self.config.data_dir.name}

    def verify(self) -> dict:
        """Integrity check: catalog <-> chunk files <-> blobs <-> vectors. Read-only."""
        cat = self.store.read_catalog()
        issues: List[str] = []
        seen_ids: Dict[str, str] = {}
        for doc_id, r in sorted(cat.documents.items()):
            if not self.store.has_blob(r["content_hash"]):
                issues.append(f"{doc_id}: source blob missing")
            if r["lifecycle"] != "active":
                continue
            try:
                chunks = self._load_chunks(r["chunk_file"])
            except KBError as exc:
                issues.append(f"{doc_id}: {exc.message}")
                continue
            if len(chunks) != r["chunk_count"]:
                issues.append(f"{doc_id}: chunk_count {r['chunk_count']} != {len(chunks)} stored")
            for c in chunks:
                if c.doc_id != doc_id:
                    issues.append(f"{c.chunk_id}: doc_id {c.doc_id} != {doc_id}")
                if c.chunk_id in seen_ids:
                    issues.append(f"{c.chunk_id}: duplicate chunk id (also in {seen_ids[c.chunk_id]})")
                seen_ids[c.chunk_id] = doc_id
        orph = self.store.orphans(cat)
        if any(orph.values()):
            issues.append("orphan files present (run garbage collection): " + ", ".join(f"{k}={len(v)}" for k, v in orph.items() if v))
        try:
            state = self.index_status()["state"]
        except KBError as exc:                                        # e.g. a corrupt chunk file already reported above
            state = "unknown"
            if not any("chunk file" in i for i in issues):
                issues.append(f"index status unavailable: {exc.message}")
        if state in ("stale", "corrupt"):
            issues.append(f"vector index is {state}")
        return {"ok": not issues, "issues": issues, "orphans": orph, "index": state, "generation": cat.generation}

    def collect_garbage(self) -> dict:
        with self.store.catalog_lock():
            return self.store.collect_garbage(self.store.read_catalog())

    def audit_log(self, limit: int = 100) -> List[dict]:
        return self.store.read_audit(limit)

    def _audit(self, op: str, event: str, actor: str, **fields) -> None:
        self.store.append_audit({"ts": utcnow(), "op": op, "event": event, "actor": actor, **fields})
