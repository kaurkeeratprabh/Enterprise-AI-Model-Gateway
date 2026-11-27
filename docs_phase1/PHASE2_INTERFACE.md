# Phase 2 interface contract (Phase 1 → Phase 2)
Source of truth: `backend/kb/interfaces.py`; pinned by `tests/kb/test_views_and_contract.py`. Phase 2 may import only from `backend.kb` (`KnowledgeBase, KBConfig, KnowledgeBaseReader, IndexSnapshot, DocumentInfo, role_filters, allowed_access_levels`), `backend.chunking.Chunk`, and `backend.retrieval`.

```python
from backend.kb import KnowledgeBase, role_filters
from backend import retrieval as rt
kb   = KnowledgeBase()                                  # env-configured; implements KnowledgeBaseReader
snap = kb.snapshot()                                    # IndexSnapshot (raises IndexUnavailableError if vectors are missing)
idx  = rt.HybridIndex(snap.chunks, snap.embedder(fallback=rt.SentenceTransformerEmbedder()))   # no corpus re-embedding
res  = idx.search(query, mode="hybrid_rrf", top_k=5, filters={**role_filters(user_role), "status": "active"})
```
## `KnowledgeBaseReader`
| Method | Contract |
|---|---|
| `generation() -> int` | grows on every committed change; cheap cache key |
| `snapshot(dedupe=None, require_vectors=True) -> IndexSnapshot` | active documents only; `dedupe` `"flag"`(default from config)/`"collapse"` |
| `list_documents(include_deleted=False, role=None) -> list[DocumentInfo]` | `role` filters by access level |
| `get_document(doc_id) -> DocumentInfo` | `DocumentNotFoundError` if unknown |
| `get_chunks(doc_id) -> list[Chunk]` | current revision; error if deleted |
| `get_chunk(chunk_id, dedupe=None) -> Chunk\|None` | for citation evidence lookup (handles `SHARED#…` ids) |
| `index_status() -> dict` | keys: state(`empty|current|stale|corrupt`), generation, dedupe, chunks, vectors_missing, vectors_orphaned, vector_model, vector_dim, built_at, embedder_configured, embedder_error, error |

## `IndexSnapshot`
`generation, dedupe, chunks: list[Chunk], matrix: float32[len(chunks), dim] | None, embedder_model, dim, fingerprint, stats`.
`matrix[i]` is the vector of `chunks[i].embed_text`. `fingerprint` changes iff chunk set/text/mode/model changes → rebuild `HybridIndex` only then. `embedder(fallback)` answers chunk texts from the matrix; **`fallback` must be the same model as `embedder_model`** (queries only).

## Chunk fields Phase 2 may rely on
`chunk_id, doc_id, doc_ids, title, section, heading_path, text` (evidence snippet), `embed_text, content_hash, source_path, is_shared, shared_across`, and `metadata` with: `access_level` (always), `doc_revision` (always), plus front-matter `department, version, status, effective_date, classification, owner, review_cycle` when present.

## Rules and caveats Phase 2 must respect
1. **Access**: always pass `filters=role_filters(role)` (before ranking). Unknown role ⇒ `employee`. Never filter after generation only.
2. **Status / effective date** are *not* filtered by Phase 1; filter on `metadata["status"]`, compare `effective_date` yourself (ISO strings).
3. **Collapse mode**: shared chunks have `doc_id == "(shared)"`, `doc_ids` = all owners **within the same access tier and status**, and only metadata common to all owners (so `department` is absent and a `department` filter excludes them). Citation of such chunks must name the question's scoped document or say "applies to all listed documents" (open Phase 0 blocker 4).
4. Chunk IDs are deterministic and unique per snapshot; they change if a document's section order/count changes. Cite `doc_id` + `doc_revision` + `chunk_id`.
5. `snapshot()` reads from disk each call; cache by `fingerprint`/`generation`, don't call per query.
6. Errors are `backend.kb.errors.KBError` subclasses with `.code` / `.status_code`.
7. Phase 1 does not choose flag vs collapse, any threshold, reranker or top-k; those remain Phase 2 decisions (to be set from the real MiniLM run on V1, per the Phase 0 report).
