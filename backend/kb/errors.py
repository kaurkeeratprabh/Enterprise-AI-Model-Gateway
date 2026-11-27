"""Exception hierarchy for the Phase 1 knowledge-base package.

Every error carries an HTTP-style ``status_code`` and a stable machine-readable ``code`` so the API layer
can map errors without ``isinstance`` ladders and clients can branch on ``code`` instead of message text.
Messages never contain document content (only IDs, sizes, field names).
"""
from __future__ import annotations


class KBError(Exception):
    status_code = 500
    code = "kb_error"

    def __init__(self, message: str, **details):
        super().__init__(message)
        self.message = message
        self.details = details

    def to_dict(self) -> dict:
        out = {"code": self.code, "message": self.message}
        if self.details:
            out["details"] = self.details
        return out


class InvalidArgumentError(KBError):
    status_code = 400
    code = "invalid_argument"


class PathNotAllowedError(KBError):
    status_code = 403
    code = "path_not_allowed"


class DocumentNotFoundError(KBError):
    status_code = 404
    code = "document_not_found"


class DuplicateContentError(KBError):
    """Identical content already stored under a *different* document ID."""
    status_code = 409
    code = "duplicate_content"


class DocumentIdConflictError(KBError):
    """Two different sources claim the same document ID (or IDs differing only by case)."""
    status_code = 409
    code = "document_id_conflict"


class PayloadTooLargeError(KBError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedFormatError(KBError):
    status_code = 415
    code = "unsupported_format"


class ParseError(KBError):
    """The file is not a valid, indexable Markdown document."""
    status_code = 422
    code = "parse_error"


class StorageError(KBError):
    status_code = 500
    code = "storage_error"


class IndexUnavailableError(KBError):
    status_code = 503
    code = "index_unavailable"
