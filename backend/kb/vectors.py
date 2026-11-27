"""Persisted embedding vectors (NumPy, consistent with the repository's in-memory matrix approach).

One file, ``index/vectors.npz``, holds ``vectors`` (float32, N x dim), ``keys`` (N strings) and a small JSON ``meta``.
A vector is addressed by ``embed_key(embed_text)`` = SHA-256 of the exact text that was embedded, so
  * identical texts (the shared boilerplate sections) are embedded ONCE,
  * an unchanged chunk is never re-embedded when its document is updated or the index is synced,
  * a vector can never be attached to different text than the one it was computed from.
A change of embedding model/dimension invalidates every stored vector (they are recomputed, never mixed).
"""
from __future__ import annotations

import io
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from .errors import IndexUnavailableError, StorageError
from .ids import embed_key
from .store import FileKBStore, atomic_write_bytes, utcnow

log = logging.getLogger("gateway.kb.vectors")


@runtime_checkable
class EmbedderLike(Protocol):
    """Anything with the interface of backend.retrieval's embedders."""
    model_name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def make_embedder(name: str):
    """'minilm' -> SentenceTransformerEmbedder (real), 'hashing' -> HashingEmbedder (TEST/CI proxy), 'none' -> None."""
    from .. import retrieval as rt            # lazy: keeps this module importable without the heavy model
    if name == "none":
        return None
    if name == "hashing":
        log.warning("using the offline HASHING PROXY embedder - not for reporting retrieval quality")
        return rt.HashingEmbedder()
    if name == "minilm":
        return rt.SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder {name!r}")


@dataclass
class VectorSet:
    model_name: Optional[str] = None
    dim: Optional[int] = None
    keys: List[str] = field(default_factory=list)
    matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    built_at: str = ""

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {k: self.matrix[i] for i, k in enumerate(self.keys)}


@dataclass
class SyncReport:
    added: int = 0
    reused: int = 0
    removed: int = 0
    missing_after: int = 0           # needed vectors that could not be computed (no embedder / failure)
    model_changed: bool = False
    seconds: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class VectorStore:
    def __init__(self, store: FileKBStore, batch_size: int = 64):
        self.store, self.batch_size = store, batch_size
        self.path = store.index_dir / "vectors.npz"

    def load(self) -> VectorSet:
        if not self.path.exists():
            return VectorSet()
        try:
            with np.load(self.path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                matrix = np.asarray(z["vectors"], dtype=np.float32)
                keys = [str(k) for k in z["keys"]]
        except Exception as exc:                                  # corrupt/truncated file
            raise IndexUnavailableError(f"vector file is unreadable ({type(exc).__name__}); rebuild the index") from exc
        if matrix.ndim != 2 or matrix.shape[0] != len(keys):
            raise IndexUnavailableError("vector file is inconsistent; rebuild the index")
        return VectorSet(meta.get("model_name"), meta.get("dim"), keys, matrix, meta.get("built_at", ""))

    def _save(self, vs: VectorSet) -> None:
        buf = io.BytesIO()
        meta = json.dumps({"model_name": vs.model_name, "dim": vs.dim, "built_at": vs.built_at, "count": len(vs.keys)})
        np.savez(buf, vectors=vs.matrix.astype(np.float32, copy=False), keys=np.array(vs.keys, dtype=str), meta=np.array(meta))
        atomic_write_bytes(self.path, buf.getvalue())

    def sync(self, needed: Dict[str, str], embedder: Optional[EmbedderLike], force: bool = False) -> SyncReport:
        """Make the stored vectors exactly cover ``needed`` ({embed_key: text}) where possible.

        Removes vectors nobody references, embeds only the missing ones. If ``embedder`` is None or fails, the
        report says how many remain missing; stored vectors are never corrupted by a failed attempt.
        """
        t0 = time.perf_counter()
        rep = SyncReport()
        with self.store.index_lock():
            try:
                cur = self.load()
            except IndexUnavailableError as exc:
                log.warning("discarding unreadable vector file: %s", exc.message)
                cur = VectorSet()
            if force:
                cur = VectorSet()
            model = getattr(embedder, "model_name", None) if embedder is not None else None
            if embedder is not None and cur.keys and cur.model_name not in (None, model):
                log.info("embedding model changed %s -> %s: recomputing all vectors", cur.model_name, model)
                rep.model_changed, cur = True, VectorSet()
            have = cur.as_dict()
            keep = {k: v for k, v in have.items() if k in needed}
            rep.removed, rep.reused = len(have) - len(keep), len(keep)
            todo = [k for k in needed if k not in keep]
            new_vecs: Dict[str, np.ndarray] = {}
            dim = cur.dim
            if todo and embedder is not None:
                try:
                    for i in range(0, len(todo), self.batch_size):
                        batch = todo[i:i + self.batch_size]
                        out = np.asarray(embedder.encode([needed[k] for k in batch]), dtype=np.float32)
                        if out.ndim != 2 or out.shape[0] != len(batch) or not np.isfinite(out).all():
                            raise IndexUnavailableError("embedder returned an invalid matrix")
                        if dim is not None and out.shape[1] != dim:
                            raise IndexUnavailableError(f"embedder dimension {out.shape[1]} != stored {dim}")
                        dim = out.shape[1]
                        new_vecs.update({k: out[j] for j, k in enumerate(batch)})
                except Exception as exc:
                    log.exception("embedding failed; keeping previously stored vectors")
                    rep.error = f"{type(exc).__name__}: {exc}"
                    new_vecs = {}
            rep.added = len(new_vecs)
            rep.missing_after = len([k for k in todo if k not in new_vecs])
            changed = bool(new_vecs) or rep.removed or rep.model_changed or force
            if changed:
                allv = {**keep, **new_vecs}
                keys = [k for k in needed if k in allv]
                if keys:
                    matrix = np.vstack([allv[k] for k in keys]).astype(np.float32)
                else:
                    matrix = np.zeros((0, dim or 0), dtype=np.float32)
                self._save(VectorSet(model or cur.model_name, dim if keys else cur.dim, keys, matrix, utcnow()))
        rep.seconds = round(time.perf_counter() - t0, 3)
        return rep


class StoredVectorEmbedder:
    """Embedder that answers from persisted vectors and falls back to a real embedder for unknown text.

    Lets Phase 2 build ``backend.retrieval.HybridIndex(chunks, embedder)`` WITHOUT re-embedding the corpus:
    chunk texts hit the stored vectors; only query strings reach ``fallback``.
    """

    def __init__(self, vectors: Dict[str, np.ndarray], model_name: str, dim: int, fallback: Optional[EmbedderLike] = None):
        self._v, self.model_name, self.dim, self.fallback = vectors, model_name, dim, fallback
        self.fallback_calls = 0

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        miss: List[int] = []
        for i, t in enumerate(texts):
            v = self._v.get(embed_key(t))
            if v is None:
                miss.append(i)
            else:
                out[i] = v
        if miss:
            if self.fallback is None:
                raise IndexUnavailableError("text has no stored vector and no fallback embedder was supplied")
            self.fallback_calls += 1
            fb = np.asarray(self.fallback.encode([texts[i] for i in miss]), dtype=np.float32)
            if fb.shape[1] != self.dim:
                raise IndexUnavailableError(f"fallback embedder dimension {fb.shape[1]} != stored {self.dim}")
            out[miss] = fb
        return out
