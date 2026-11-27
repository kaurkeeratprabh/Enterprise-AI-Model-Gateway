"""App wiring that does NOT edit ``backend/main.py``.

* ``mount(app)``            add the Phase 1 router to any existing FastAPI app (e.g. ``backend.main.app``).
* ``create_standalone_app`` minimal app (login + Phase 1 router only): no sentence-transformers import, used by tests.
* ``backend/kb/asgi.py``    ``uvicorn backend.kb.asgi:app`` = the existing application + the Phase 1 routes.
"""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

class LoginRequest(BaseModel):
    username: str
    password: str

from .api import get_kb, router
from .pipeline import KnowledgeBase


def mount(app: FastAPI, kb: Optional[KnowledgeBase] = None) -> FastAPI:
    if not any(getattr(r, "path", "").startswith("/admin/kb") for r in app.routes):
        app.include_router(router)
    if kb is not None:
        app.dependency_overrides[get_kb] = lambda: kb
    return app


def create_standalone_app(kb: Optional[KnowledgeBase] = None) -> FastAPI:
    from ..auth import login_user

    app = FastAPI(title="Knowledge base ingestion (Phase 1, standalone)", version="1.0.0")

    @app.post("/login")
    def login(request: LoginRequest):
        return login_user(request.username, request.password)

    return mount(app, kb)
