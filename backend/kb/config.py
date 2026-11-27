"""Configuration for the Phase 1 knowledge base (environment-driven, with safe defaults).

Environment variables (all optional):
  KB_DATA_DIR        where the knowledge base is persisted         (default: <repo>/data/kb)
  KB_CORPUS_DIR      the ONLY folder the server-side directory-ingest endpoint may read from
                     (default: unset -> directory ingest endpoint is disabled)
  KB_EMBEDDER        minilm | hashing | none                        (default: minilm)
  KB_DEDUPE          flag | collapse                                (default: flag, the chunker's own default)
  KB_MAX_CHARS       chunk size limit passed to the chunker         (default: chunker default, 1000)
  KB_MAX_UPLOAD_BYTES  per-document size limit                      (default: 2000000)
  KB_DEFAULT_ACCESS  access level when none can be derived          (default: employee)

The legacy ``documentation/knowledge_base/*.json`` files are never read or written by this package.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

from ..chunking import ChunkingConfig

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

ACCESS_LEVELS: Tuple[str, ...] = ("employee", "admin")      # same vocabulary as backend/ingestion.py + auth.py
EMBEDDERS = ("minilm", "hashing", "none")

# classification (front matter) -> access level. Matching is case-insensitive.
# A NON-EMPTY classification that is not listed fails CLOSED (admin); a missing one uses default_access_level.
DEFAULT_CLASSIFICATION_MAP: Dict[str, str] = {
    "public": "employee",
    "internal": "employee",
    "confidential": "admin",
    "restricted": "admin",
    "secret": "admin",
}


@dataclass(frozen=True)
class KBConfig:
    data_dir: Path = REPO_ROOT / "data" / "kb"
    corpus_root: Optional[Path] = None
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedder: str = "minilm"
    max_bytes: int = 2_000_000
    extensions: Tuple[str, ...] = (".md", ".markdown")
    default_access_level: str = "employee"
    classification_map: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CLASSIFICATION_MAP))
    lock_timeout_s: float = 30.0
    lock_stale_s: float = 600.0
    embed_batch_size: int = 64

    def __post_init__(self):
        object.__setattr__(self, "data_dir", Path(self.data_dir))          # accept str paths from callers / env
        if self.corpus_root is not None:
            object.__setattr__(self, "corpus_root", Path(self.corpus_root))
        if self.default_access_level not in ACCESS_LEVELS:
            raise ValueError(f"default_access_level must be one of {ACCESS_LEVELS}")
        if self.embedder not in EMBEDDERS:
            raise ValueError(f"embedder must be one of {EMBEDDERS}")
        if self.chunking.dedupe not in ("flag", "collapse"):
            raise ValueError("chunking.dedupe must be 'flag' or 'collapse'")
        for v in self.classification_map.values():
            if v not in ACCESS_LEVELS:
                raise ValueError(f"classification_map value {v!r} is not an access level")

    @property
    def dedupe(self) -> str:
        return self.chunking.dedupe

    def with_(self, **kw) -> "KBConfig":
        return replace(self, **kw)

    @classmethod
    def from_env(cls, env=None) -> "KBConfig":
        env = os.environ if env is None else env
        cdef = ChunkingConfig()
        chunking = ChunkingConfig(
            max_chars=int(env.get("KB_MAX_CHARS", cdef.max_chars)),
            contextual_header=cdef.contextual_header,
            shared_min_docs=cdef.shared_min_docs,
            dedupe=env.get("KB_DEDUPE", cdef.dedupe))
        corpus = env.get("KB_CORPUS_DIR")
        return cls(
            data_dir=Path(env.get("KB_DATA_DIR") or (REPO_ROOT / "data" / "kb")),
            corpus_root=Path(corpus) if corpus else None,
            chunking=chunking,
            embedder=env.get("KB_EMBEDDER", "minilm").lower(),
            max_bytes=int(env.get("KB_MAX_UPLOAD_BYTES", 2_000_000)),
            default_access_level=env.get("KB_DEFAULT_ACCESS", "employee"))
