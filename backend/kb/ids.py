"""Stable identifiers and content hashing.

Document ID  = front-matter ``document_id`` (upper-cased), else the file-name prefix ``<letters>-<digits>``
               (upper-cased), else the file stem. The rule is the Phase 0 chunker's ``infer_doc_id`` - reused, not
               re-implemented - so document IDs and chunk ``doc_id`` values can never disagree.
Chunk ID     = ``<DOC_ID>#<NN>-<section-slug>`` (assigned by the Phase 0 chunker; deterministic in the document text
               and chunking config). Collapsed shared chunks are ``SHARED#<hash10>-<section-slug>``.
Content hash = SHA-256 of the newline-normalised UTF-8 text, so CRLF/LF or BOM differences never cause a new
               revision.
"""
from __future__ import annotations

import hashlib
import re

from .errors import ParseError

DOC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RESERVED = {"UNKNOWN", "SHARED", ".", ".."}


def validate_doc_id(doc_id: str) -> str:
    if not isinstance(doc_id, str) or not DOC_ID_RE.match(doc_id) or doc_id.upper() in _RESERVED or doc_id.endswith("."):
        raise ParseError(
            "invalid document ID: use 1-64 characters from A-Z a-z 0-9 . _ - (set 'document_id' in the front matter)",
            doc_id=str(doc_id)[:80])
    return doc_id


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def text_digest(text: str) -> str:
    """SHA-256 over the normalised text (BOM removed, LF newlines, no trailing blank lines)."""
    t = normalize_newlines(text).lstrip("﻿").rstrip("\n")
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def embed_key(embed_text: str) -> str:
    """Key under which the vector of ``embed_text`` is stored. Identical texts share one vector."""
    return hashlib.sha256(embed_text.encode("utf-8")).hexdigest()


def chunk_file_token(content_hash: str, chunking_fingerprint: str, access_level: str, revision: int) -> str:
    return hashlib.sha256(f"{content_hash}|{chunking_fingerprint}|{access_level}|{revision}".encode()).hexdigest()[:12]
