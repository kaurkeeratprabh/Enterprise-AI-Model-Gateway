"""Phase 1: enterprise document ingestion and storage.

Public entry points:
    KnowledgeBase, KBConfig                 (service + configuration)
    KnowledgeBaseReader, IndexSnapshot ...  (the Phase 2 contract, see interfaces.py)

Importing this package does not import FastAPI, torch or sentence-transformers.
"""
from .config import KBConfig
from .interfaces import (BatchReport, DocumentInfo, IndexSnapshot, IngestResult, KnowledgeBaseReader,
                         allowed_access_levels, role_filters)
from .pipeline import KnowledgeBase

__all__ = ["KBConfig", "KnowledgeBase", "KnowledgeBaseReader", "IndexSnapshot", "DocumentInfo", "IngestResult",
           "BatchReport", "allowed_access_levels", "role_filters"]
