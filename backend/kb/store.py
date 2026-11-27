"""File-based persistence, chosen to match the repository (JSON files under a data folder + NumPy).

Layout under ``KBConfig.data_dir`` (default ``<repo>/data/kb``; the legacy ``documentation/knowledge_base`` is untouched)::

    catalog.json                       document records + revision history + ``generation`` counter   <- COMMIT POINT
    chunks/<DOC_ID>__<token>.json      the chunk list of the document's CURRENT revision
    blobs/<sha256>.md                  normalised source text of every stored revision (content-addressed)
    index/vectors.npz                  embedding matrix + keys + model metadata (see vectors.py)
    audit.jsonl                        append-only event log
    catalog.lock, index.lock           lock files

Crash safety: new chunk/blob files are written first under names that cannot collide with the live ones; the
catalog is replaced atomically (``os.replace``) last. Until that replace, readers still see the previous,
fully consistent state. Superseded files are deleted after the commit; leftovers are harmless and are reported
by ``verify()`` and removed by ``collect_garbage()``.

Single-host assumption: ``os.replace`` + exclusive-create lock files are portable (Windows/Linux/macOS) but are
not a substitute for a database on a network file system. The ``KnowledgeBase`` service talks to this class
through a handful of methods, so replacing it (SQLite, Postgres, Qdrant) does not change the public interface.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from .errors import StorageError

log = logging.getLogger("gateway.kb.store")
SCHEMA_VERSION = 1


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class FileLock:
    """Cross-platform, non-reentrant lock via exclusive file creation, with stale-lock recovery."""

    def __init__(self, path: Path, timeout_s: float = 30.0, stale_s: float = 600.0, poll_s: float = 0.02):
        self.path, self.timeout_s, self.stale_s, self.poll_s = Path(path), timeout_s, stale_s, poll_s
        self._fd: Optional[int] = None

    def acquire(self) -> None:
        deadline = time.monotonic() + self.timeout_s
        while True:
            try:
                self._fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self._fd, f"{os.getpid()} {utcnow()}".encode())
                return
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale_s:
                        log.warning("breaking stale lock %s", self.path.name)
                        self.path.unlink()
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() > deadline:
                    raise StorageError(f"could not acquire lock {self.path.name} within {self.timeout_s}s")
                time.sleep(self.poll_s)

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_bytes(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8"))


@dataclass
class Catalog:
    generation: int = 0
    documents: Dict[str, dict] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> dict:
        return {"schema_version": self.schema_version, "generation": self.generation, "documents": self.documents}


class FileKBStore:
    def __init__(self, data_dir, lock_timeout_s: float = 30.0, lock_stale_s: float = 600.0):
        self.root = Path(data_dir)
        self.catalog_path = self.root / "catalog.json"
        self.chunks_dir = self.root / "chunks"
        self.blobs_dir = self.root / "blobs"
        self.index_dir = self.root / "index"
        self.audit_path = self.root / "audit.jsonl"
        self._lt, self._ls = lock_timeout_s, lock_stale_s
        try:
            for d in (self.root, self.chunks_dir, self.blobs_dir, self.index_dir):
                d.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(f"cannot create data directory {self.root}: {exc.strerror or exc}") from exc

    # -- locks ---------------------------------------------------------------------------
    def catalog_lock(self) -> FileLock:
        return FileLock(self.root / "catalog.lock", self._lt, self._ls)

    def index_lock(self) -> FileLock:
        return FileLock(self.root / "index.lock", self._lt, self._ls)

    # -- catalog -------------------------------------------------------------------------
    def read_catalog(self) -> Catalog:
        if not self.catalog_path.exists():
            return Catalog()
        try:
            raw = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StorageError(f"catalog.json is unreadable or corrupt: {exc}") from exc
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise StorageError(f"unsupported catalog schema_version {raw.get('schema_version')!r}")
        return Catalog(generation=int(raw.get("generation", 0)), documents=raw.get("documents", {}))

    def write_catalog(self, catalog: Catalog) -> None:
        """Atomically replace the catalog. The caller holds ``catalog_lock``. Bumps ``generation``."""
        catalog.generation += 1
        try:
            atomic_write_json(self.catalog_path, catalog.to_json())
        except OSError as exc:
            catalog.generation -= 1
            raise StorageError(f"could not write catalog: {exc}") from exc

    # -- blobs ---------------------------------------------------------------------------
    def write_blob(self, digest: str, text: str) -> None:
        p = self.blobs_dir / f"{digest}.md"
        if not p.exists():
            atomic_write_bytes(p, text.encode("utf-8"))

    def read_blob(self, digest: str) -> str:
        try:
            return (self.blobs_dir / f"{digest}.md").read_text(encoding="utf-8")
        except OSError as exc:
            raise StorageError(f"stored source {digest[:12]} is missing or unreadable") from exc

    def has_blob(self, digest: str) -> bool:
        return (self.blobs_dir / f"{digest}.md").exists()

    def delete_blob(self, digest: str) -> None:
        self._unlink(self.blobs_dir / f"{digest}.md")

    # -- chunk files -----------------------------------------------------------------------
    @staticmethod
    def chunk_file_name(doc_id: str, token: str) -> str:
        return f"{doc_id}__{token}.json"

    def write_chunks(self, file_name: str, chunks: List[dict]) -> None:
        atomic_write_json(self.chunks_dir / file_name, chunks)

    def read_chunks(self, file_name: str) -> List[dict]:
        try:
            return json.loads((self.chunks_dir / file_name).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StorageError(f"chunk file {file_name} is missing or corrupt") from exc

    def delete_chunk_file(self, file_name: str) -> None:
        self._unlink(self.chunks_dir / file_name)

    @staticmethod
    def _unlink(p: Path) -> None:
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:                                  # e.g. Windows file in use: not fatal, GC retries
            log.warning("could not delete %s: %s", p.name, exc)

    # -- audit ---------------------------------------------------------------------------
    def append_audit(self, event: dict) -> None:
        try:
            with open(self.audit_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        except OSError as exc:                                  # audit failure must not undo a committed change
            log.error("audit write failed: %s", exc)

    def read_audit(self, limit: int = 100) -> List[dict]:
        if not self.audit_path.exists():
            return []
        out: List[dict] = []
        for line in self.audit_path.read_text(encoding="utf-8").splitlines()[-limit:]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"event": "unreadable_audit_line"})
        return out

    # -- maintenance -----------------------------------------------------------------------
    def referenced_files(self, catalog: Catalog):
        chunk_files = {d["chunk_file"] for d in catalog.documents.values() if d.get("chunk_file")}
        blobs = {r["content_hash"] for d in catalog.documents.values() for r in d.get("revisions", [])}
        return chunk_files, blobs

    def orphans(self, catalog: Catalog) -> dict:
        chunk_files, blobs = self.referenced_files(catalog)
        return {
            "chunk_files": sorted(p.name for p in self.chunks_dir.glob("*.json") if p.name not in chunk_files),
            "blobs": sorted(p.stem for p in self.blobs_dir.glob("*.md") if p.stem not in blobs),
            "tmp_files": sorted(p.name for d in (self.root, self.chunks_dir, self.blobs_dir, self.index_dir)
                                for p in d.glob("*.tmp"))}

    def collect_garbage(self, catalog: Catalog) -> dict:
        o = self.orphans(catalog)
        for n in o["chunk_files"]:
            self.delete_chunk_file(n)
        for h in o["blobs"]:
            self.delete_blob(h)
        for d in (self.root, self.chunks_dir, self.blobs_dir, self.index_dir):
            for p in d.glob("*.tmp"):
                self._unlink(p)
        return o
