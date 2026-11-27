"""Markdown parsing and metadata extraction (strict about encoding, lenient about metadata).

Reuses the Phase 0 front-matter parser and ID inference so behaviour matches the existing chunker exactly.
Hard failures (ParseError & friends) are limited to files that cannot be indexed safely; missing or odd
metadata only produces ``warnings`` that are stored and returned to the caller.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple, Union

from ..chunking import infer_doc_id, parse_front_matter, parse_sections
from .config import ACCESS_LEVELS, KBConfig
from .errors import InvalidArgumentError, ParseError, PayloadTooLargeError, UnsupportedFormatError
from .ids import normalize_newlines, text_digest, validate_doc_id

EXPECTED_METADATA = ("document_id", "title", "department", "version", "status", "effective_date", "classification")
_NAME_PREFIX_RE = re.compile(r"^([A-Za-z]+-\d+)")


@dataclass
class ParsedDocument:
    doc_id: str
    title: str
    text: str                       # normalised full text including front matter (what is stored & chunked)
    content_hash: str
    body_hash: str                  # hash of the text AFTER the front matter (detects copies under a new ID)
    source_path: str                # logical, forward-slash path (never an absolute server path)
    size_bytes: int
    front_matter: Dict[str, str]
    version: str = ""
    status: str = ""
    department: str = ""
    classification: str = ""
    effective_date: str = ""
    warnings: List[str] = field(default_factory=list)


def decode_markdown(data: Union[bytes, str], max_bytes: int) -> str:
    if isinstance(data, str):
        raw_len, text = len(data.encode("utf-8")), data
    else:
        raw_len = len(data)
        if raw_len > max_bytes:
            raise PayloadTooLargeError(f"document is {raw_len} bytes; limit is {max_bytes}", size=raw_len, limit=max_bytes)
        try:
            text = data.decode("utf-8-sig")        # strict: never silently drop bytes (the legacy loader used errors="ignore")
        except UnicodeDecodeError as exc:
            raise ParseError(f"file is not valid UTF-8 (byte offset {exc.start})") from None
    if raw_len > max_bytes:
        raise PayloadTooLargeError(f"document is {raw_len} bytes; limit is {max_bytes}", size=raw_len, limit=max_bytes)
    if "\x00" in text:
        raise ParseError("file contains NUL bytes and looks binary")
    return text


def _logical_name(source_path: str) -> str:
    return re.split(r"[\\/]", source_path.strip())[-1]


def check_extension(source_path: str, extensions) -> None:
    name = _logical_name(source_path)
    if not name:
        raise InvalidArgumentError("a file name is required")
    if not name.lower().endswith(tuple(extensions)):
        raise UnsupportedFormatError(f"only Markdown files {tuple(extensions)} are supported", filename=name[:120])


def parse_document(data: Union[bytes, str], source_path: str, config: Optional[KBConfig] = None) -> ParsedDocument:
    cfg = config or KBConfig()
    source_path = source_path.replace("\\", "/").strip().lstrip("/")
    check_extension(source_path, cfg.extensions)
    text = normalize_newlines(decode_markdown(data, cfg.max_bytes))
    size = len(data) if isinstance(data, (bytes, bytearray)) else len(text.encode("utf-8"))
    if not text.strip():
        raise ParseError("document is empty")

    warnings: List[str] = []
    meta, body = parse_front_matter(text)
    if not meta and text.lstrip("﻿").startswith("---"):
        warnings.append("front matter opens with '---' but is malformed or unclosed; it was treated as body text")
    if not body.strip():
        raise ParseError("document has no body text to index")

    doc_id = validate_doc_id(infer_doc_id(meta, source_path))
    if not meta.get("document_id"):
        warnings.append(f"no 'document_id' in front matter; inferred '{doc_id}' from the file name")
    else:
        m = _NAME_PREFIX_RE.match(_logical_name(source_path))
        if m and m.group(1).upper() != doc_id.upper():
            warnings.append(f"front-matter document_id '{doc_id}' differs from file-name prefix '{m.group(1).upper()}'")
    missing = [k for k in EXPECTED_METADATA if not meta.get(k)]
    if missing:
        warnings.append("missing front-matter fields: " + ", ".join(missing))
    eff = meta.get("effective_date", "")
    if eff:
        try:
            date.fromisoformat(eff)
        except ValueError:
            warnings.append(f"effective_date '{eff}' is not an ISO date (YYYY-MM-DD)")

    h1, _ = parse_sections(body)
    stem = re.sub(r"\.[^.]+$", "", _logical_name(source_path))
    title = meta.get("title") or h1 or stem
    return ParsedDocument(
        doc_id=doc_id, title=title, text=text, content_hash=text_digest(text), body_hash=text_digest(body), source_path=source_path,
        size_bytes=size, front_matter=dict(meta), version=meta.get("version", ""), status=meta.get("status", ""),
        department=meta.get("department", ""), classification=meta.get("classification", ""),
        effective_date=eff, warnings=warnings)


def resolve_access_level(explicit: Optional[str], classification: str, cfg: KBConfig) -> Tuple[str, str]:
    """Return (access_level, source). Source is 'explicit' | 'classification' | 'default'.

    An invalid explicit value is an ERROR (the legacy loader silently downgraded it to 'employee').
    An unrecognised non-empty classification fails closed to 'admin'.
    """
    if explicit is not None and explicit != "":
        if explicit not in ACCESS_LEVELS:
            raise InvalidArgumentError(f"access_level must be one of {ACCESS_LEVELS}", given=str(explicit)[:40])
        return explicit, "explicit"
    if classification.strip():
        return cfg.classification_map.get(classification.strip().lower(), "admin"), "classification"
    return cfg.default_access_level, "default"
