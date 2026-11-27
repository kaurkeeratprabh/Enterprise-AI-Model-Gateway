# Phase 1 API — `/admin/kb/*`
All routes require an **admin** bearer token (existing `require_admin`); employees get 403, no token 401. Existing routes are unchanged.
Errors: `{"detail": {"code": "...", "message": "...", "details": {...}}}`. Messages never contain document text; unexpected errors return `internal_error` only.

| Code | HTTP | Meaning |
|---|---|---|
| `invalid_argument` | 400 | bad parameter (e.g. `access_level`), directory ingest disabled |
| `path_not_allowed` | 403 | subdir escapes `KB_CORPUS_DIR` |
| `document_not_found` | 404 | unknown / deleted document |
| `duplicate_content` | 409 | identical body already stored under another ID (`details.existing_doc_id`) |
| `document_id_conflict` | 409 | ID collides (case) or two batch files share an ID |
| `payload_too_large` | 413 | over `KB_MAX_UPLOAD_BYTES` |
| `unsupported_format` | 415 | not `.md`/`.markdown` |
| `parse_error` | 422 | empty, not UTF-8, binary, bad document ID, no body |
| `storage_error` / `index_unavailable` | 500 / 503 | disk or vector-file problems |

## Endpoints
| Method & path | Purpose |
|---|---|
| `POST /admin/kb/documents` | multipart: `file` (required), `access_level`, `allow_duplicate_content`, `force`. **201** if `added`/`restored`, else 200. |
| `POST /admin/kb/ingest-directory` | JSON `{subdir="", recursive=true, access_level?, allow_duplicate_content=false}`; folder is resolved inside `KB_CORPUS_DIR` only. Returns per-file outcomes + `notes` (manifest mismatches) + index status. |
| `GET /admin/kb/documents` | query `include_deleted, department, status, limit(1-1000), offset` → `{total, documents[]}` |
| `GET /admin/kb/documents/{doc_id}` | metadata + `front_matter` + `revisions[]` |
| `GET /admin/kb/documents/{doc_id}/chunks?include_text=` | chunk IDs, section, heading path, metadata (+text) |
| `GET /admin/kb/documents/{doc_id}/source?revision=` | stored normalised Markdown of a revision |
| `PATCH /admin/kb/documents/{doc_id}` | `{"access_level": "employee"\|"admin"}` — no re-embedding |
| `DELETE /admin/kb/documents/{doc_id}?purge=false` | soft delete (history kept) or purge (all revisions and blobs removed); idempotent |
| `POST /admin/kb/documents/{doc_id}/reindex` | re-chunk stored source with current config |
| `GET /admin/kb/index/status` · `POST .../index/sync` · `POST .../index/rebuild` `{rechunk=false}` | vector index management |
| `GET /admin/kb/stats` · `/verify` · `/audit?limit=` | counts, integrity check, audit trail |

Ingest response: `{doc_id, action, revision, content_hash, access_level, chunk_count, chunks_added, chunks_removed, chunks_unchanged, warnings[], operation_id, source_path, index{state,...}}`.
`action` ∈ `added | updated | restored | unchanged | metadata_updated | reindexed`.
Example: `curl -H "Authorization: Bearer $T" -F file=@hr-001_annual_leave_policy.md http://localhost:8000/admin/kb/documents`
