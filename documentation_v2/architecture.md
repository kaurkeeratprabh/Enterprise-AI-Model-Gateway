# Enterprise AI Gateway v2 — Architecture

## Design principles
- **Local first:** Ollama is the mandatory inference runtime. The optional OpenAI-compatible endpoint is disabled unless an administrator explicitly enables and configures it.
- **Provider-neutral:** application services call the `ModelGateway` contract; provider-specific HTTP details remain in `model_gateway_v2.py`.
- **Authorization before ranking:** `EnterpriseRAG.retrieve()` applies the user's access tier and optional department filter inside the retrieval index before dense/BM25 ranking.
- **Evidence before generation:** the assistant retrieves, reranks and applies an evidence threshold before invoking a model. Responses include server-derived citations and snippets.
- **Least privilege:** the policy search tool is read-only; ticket creation is staged, audited and requires administrator approval.
- **Additive migration:** the original Phase 0/1 compatibility files are kept byte-identical. The v2 entrypoint is `backend.app_v2:app`.

## Architecture diagram

```mermaid
flowchart TD
  U[Employee / Administrator] --> UI[Chat + Admin UI]
  UI --> API[FastAPI v2 + Authentication]
  API --> AUTH[Signed session + RBAC]
  API --> RAG[Grounded RAG service]
  RAG --> FILTER[Role / Department / Status filters]
  FILTER --> RET[Hybrid retrieval: Dense + BM25]
  RET --> RERANK[Deterministic reranker]
  RERANK --> EVID[Evidence threshold + citation map]
  EVID --> GW[Provider-neutral model gateway]
  GW --> O[Local Ollama - mandatory]
  GW -. Optional, policy-gated .-> C[Approved cloud endpoint]
  API --> KB[Markdown ingestion + versioned KB]
  KB --> V[Vector index + document catalog]
  API --> TOOLS[Least-privilege tool registry]
  TOOLS --> APPROVE[Human approval queue]
  API --> OBS[Trace events + JSONL telemetry]
  OBS --> DASH[Admin observability API]
```

## Request flow
1. Authenticate and resolve role from a signed, expiring token.
2. Inspect user text for known prompt-injection and exfiltration patterns.
3. Build a retrieval filter from the authenticated role; employees can only see `employee` access chunks. Admins can see all tiers.
4. Run dense, BM25 and Reciprocal Rank Fusion retrieval. Identical chunks are grouped and document diversity is applied.
5. Apply deterministic lexical/semantic-signal reranking. The reranker is intentionally lightweight and replaceable.
6. Abstain if no evidence clears `RAG_MIN_RERANK_SCORE`.
7. Sanitize obvious instruction-like lines from retrieved evidence, then call the selected provider.
8. Return answer, server-derived citation records, evidence snippets, trace ID and latency.
9. Persist operational events without logging question bodies or secrets.

## Data model and lifecycle
Phase 1's `backend/kb` owns Markdown parsing, front matter, stable IDs, chunking, deduplication, revisions, audit events and vector persistence. Documents include document ID, department, title, version, status, effective date, owner and classification. `internal/public` documents map to employee access; confidential/restricted documents map to admin access. Unknown non-empty classifications fail closed. Soft deletion preserves history.

## Retrieval design
- Dense embeddings: `all-MiniLM-L6-v2` by default.
- Lexical search: BM25 (`k1=1.5`, `b=0.75`).
- Fusion: weighted Reciprocal Rank Fusion (`k=60`).
- Reranking: deterministic token coverage + dense similarity + fused score + exact phrase bonus. This is a replaceable baseline, **not a trained cross-encoder**.
- Access filters are applied before either ranking channel.
- `backend/evaluation/run_eval.py` compares dense, BM25 and hybrid retrieval.

## Model routing
`ModelGateway.generate(prompt, model, route)` defaults to local Ollama. Cloud routing is disabled by default (`ALLOW_CLOUD=false`); if enabled, an admin-only explicit route and complete endpoint configuration are required. The cloud adapter applies conservative pattern-based redaction. RAG requests remain local-first; no silent cloud fallback is permitted.

## Deployment topology
Docker Compose runs the API and Ollama on one host. The KB, telemetry and report directories are mounted as persistent volumes. This is a single-host reference deployment, not a horizontally scaled production topology.
