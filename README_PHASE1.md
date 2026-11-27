# Phase 1 — Enterprise document ingestion & storage

New package `backend/kb/`, new tests `tests/kb/`, new docs `docs_phase1/`. **No existing file was modified** (proved by
`tests/kb/test_compat_and_immutability.py`, which pins the SHA-256 of all 43 original files). Phase 2+ is not implemented.

## What the repository inspection found (drives the design)
| Finding | Consequence |
|---|---|
| Storage is JSON files + an in-memory NumPy matrix (`vector_search.py`; Phase 0 decision D1) | File-based store (JSON catalog + `.npz` vectors). No database introduced. `FileKBStore` is the only module that touches disk, so it can be swapped. |
| `backend/ingestion.py` reads `.txt/.pdf/.docx` only, fixed 500/80 windows, `errors="ignore"` | Left untouched (still used by `/admin/upload`). Phase 1 is a parallel `.md` pipeline using the Phase 0 `chunking.py`. |
| Corpus: 48 `.md` files, front matter (`document_id, department, title, version, status, effective_date, owner, classification, review_cycle`) + `corpus_manifest.csv` | Parser reuses `chunking.parse_front_matter/infer_doc_id`; manifest is an advisory cross-check. |
| Access vocabulary `employee`/`admin`; role filter before ranking | Kept. `access_level` is written into every chunk's `metadata` so `HybridIndex.search(filters=...)` filters before ranking. |
| Existing package name `backend/ingestion.py` | New package is `backend/kb/` (a package named `ingestion` would shadow the module and break `admin.py`). |

Only **one** of the six ZIPs is a repository (`phase0-prep`); the rest are corpus/datasets/docs and were used read-only.

## Requirement coverage
| # | Requirement | Where |
|---|---|---|
| 1 | Markdown ingestion | `pipeline.ingest_bytes / ingest_file / ingest_directory` |
| 2 | Parsing + metadata | `parsing.py` (strict UTF-8, front matter, warnings, classification→access) |
| 3 | Existing chunker | `chunking.chunk_document` / `annotate_shared` / `collapse_shared`, unchanged |
| 4 | Stable IDs | `ids.py`; doc ID = Phase 0 `infer_doc_id`, chunk ID = chunker's; content hash newline/BOM-insensitive |
| 5 | Persistence | `store.py` (catalog, per-document chunk files, content-addressed source blobs, audit log) |
| 6 | Index create/update | `vectors.py` + `KnowledgeBase.sync_index/rebuild_index`; only missing chunk texts are embedded |
| 7 | Duplicates | see below |
| 8 | Delete / re-index | `delete_document` (soft / purge), `reindex_document`, `reindex_all`, `set_access_level` |
| 9 | API | `api.py` under `/admin/kb/*` ([API.md](docs_phase1/API.md)) |
| 10 | Errors + logging | typed errors with stable codes, `gateway.kb.*` loggers, `audit.jsonl`, per-file isolation in batches |

## Duplicate handling
| Situation | Result |
|---|---|
| same ID, same content | `unchanged` — nothing written, `generation` unchanged |
| same ID, new content | `updated` — revision+1, history kept, only changed chunks re-embedded; warns if `version` not bumped / went backwards |
| same ID after soft delete | `restored` — revision+1 |
| **different ID, identical body** | `409 duplicate_content` unless `allow_duplicate_content` |
| two files, same ID in one batch | both `failed: document_id_conflict`; nothing silently overwritten |
| IDs differing only by case | `409 document_id_conflict` |
| identical *sections* across documents (the corpus boilerplate) | kept per document (`flag`, default) or collapsed at read time (`collapse`) — see Phase 2 doc |

## Install & run
```bash
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-phase1.txt
python -m unittest discover -s tests -t .             # 190 tests; API tests need fastapi+httpx, corpus tests need the env var below
GATEWAY_CORPUS_DIR=/path/to/01_knowledge_corpus python -m unittest discover -s tests -t .
```
PowerShell: `$env:GATEWAY_CORPUS_DIR="C:\path\01_knowledge_corpus"`.

**CLI** (`--embedder hashing` = offline test proxy; default `minilm` = real all-MiniLM-L6-v2, downloads on first use):
```bash
python -m backend.kb ingest /path/to/01_knowledge_corpus        # idempotent; 2nd run = 48 unchanged
python -m backend.kb list | stats | verify | audit
python -m backend.kb show HR-001 ; python -m backend.kb chunks HR-001
python -m backend.kb set-access SEC-006 admin
python -m backend.kb delete IT-003 [--purge] ; python -m backend.kb ingest-file it-003_*.md
python -m backend.kb reindex-doc HR-001 | reindex-all | index status|sync|rebuild [--rechunk] | gc
```
**API**: `KB_CORPUS_DIR=/path/to/01_knowledge_corpus uvicorn backend.kb.asgi:app` (existing app + new routes; `backend/main.py` untouched), or add `from backend.kb.app import mount; mount(app)` to your own entry point. Log in via `/login`, call `/admin/kb/...` with the bearer token.

Configuration (env): `KB_DATA_DIR` (default `data/kb`), `KB_CORPUS_DIR`, `KB_EMBEDDER` (`minilm|hashing|none`), `KB_DEDUPE` (`flag|collapse`), `KB_MAX_CHARS`, `KB_MAX_UPLOAD_BYTES`, `KB_DEFAULT_ACCESS`. Add `data/` to `.gitignore` (existing file not edited).

## Design decisions to know about
* **Access level**: explicit param > front-matter `classification` (public/internal→employee, confidential/restricted→admin; *unknown non-empty value fails closed to admin*) > default `employee`. An invalid explicit value is an error (the legacy loader silently downgraded it). An admin's explicit choice survives re-ingest, but is tightened if classification demands `admin`.
* **Collapse never crosses access tiers or statuses** and drops metadata that differs between owners, so a shared chunk can neither reveal a restricted document's ID nor inherit another document's status.
* **Crash safety**: new chunk/blob files are written under unique names, then `catalog.json` is atomically replaced (commit point). Failure before that leaves the old state intact (tested). `verify` / `gc` report and remove leftovers.
* **Embedding failure never blocks ingestion**: documents and chunks are saved, index reports `stale` with the error; `POST /admin/kb/index/sync` retries.
* Default `dedupe="flag"` is the chunker's own default; the Phase 0 report leaves flag-vs-collapse open pending a real MiniLM run, so both are supported and switching needs only `index/rebuild`.

## Verified vs. not verified
* **Run and passing here (190 tests, Phase 0's 64 included):** parsing, store, vectors, ingest/update/delete/restore/purge/reindex, access, crash injection, concurrency (threads), CLI, snapshot contract, `HybridIndex` integration, and the real 48-document corpus (288 chunks flag / 100 collapse — matching the Phase 0 report; corpus left byte-identical).
* **Not run here:** `tests/kb/test_api.py` (12 tests) — `fastapi`/`httpx` were not installable offline, so they skip. I exercised every router handler through a throw-away stand-in for FastAPI (not shipped), which caught one bug; real-FastAPI behaviour (multipart parsing, status codes, auth dependency) is **unconfirmed until you run those tests**.
* **Not run:** real MiniLM embeddings (`sentence-transformers` absent); everything used the hashing proxy. Index/BM25 mechanics don't depend on it, but no dense-quality claim is made.
* Single-host assumption: lock files + `os.replace` are not safe on network file systems; multi-process writers on one host are supported, not tested beyond threads.
* Not covered (later phases): reranking, retrieval API, generation/citations, guardrails, upload-time content scanning, authN hardening (demo users in `auth.py` unchanged).
