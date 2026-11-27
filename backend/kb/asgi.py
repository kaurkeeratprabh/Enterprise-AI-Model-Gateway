"""``uvicorn backend.kb.asgi:app`` - the EXISTING application with the Phase 1 routes added (main.py untouched).

Importing ``backend.main`` imports ``backend.vector_search`` which needs ``sentence-transformers``; that is the
existing application's own requirement.
"""
from ..main import app  # noqa: F401  (existing app object, unmodified)
from .app import mount

mount(app)
