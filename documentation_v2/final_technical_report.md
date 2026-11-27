# Project 03 — Final technical report

## Executive summary
The supplied Phase 0/Phase 1 Enterprise AI Model Gateway was extended additively into a local-first hybrid GenAI platform. The original compatibility-sensitive Phase 0/1 files remain unchanged; the new runnable entry point is `backend.app_v2:app`.

## Delivered engineering
- FastAPI v2 application, signed expiring sessions and production environment-based credentials.
- Mandatory local Ollama provider behind a provider-neutral gateway; optional cloud-compatible adapter is disabled by default.
- Existing Markdown knowledge-base pipeline with version history, metadata, deduplication, access tiers and persisted vector index.
- Dense + BM25 + RRF retrieval, document diversity, deterministic reranking and role filters before ranking.
- Grounded RAG prompt, evidence threshold, evidence snippets, server-side citation mapping and abstention.
- Direct prompt-injection screening and retrieved-text sanitization.
- Read-only policy search and state-changing IT ticket draft workflow with administrator approval.
- JSONL telemetry, trace IDs, admin observability API, feedback capture, local model fallback and quality-threshold alerts.
- Live model-backed evaluation script for token-overlap, citation precision/recall and abstention accuracy.
- Docker Compose, CPU override, tests, evaluation runner, architecture, threat model, model card and runbook.

## Corpus and data
The included synthetic corpus has 48 Markdown documents. Ingestion produced 288 chunks. The project includes 240 RAG ground-truth questions, 120 adversarial prompts and 100 workflow scenarios. The alternate `05_EVALUATION_DATA` package is retained under `data/evaluation/alternate/`.

## Evaluation results
The current reproducible run uses the deterministic hashing embedder because a MiniLM model download and Ollama runtime were not available in this build environment. All 240 questions were run; 192 are answerable and 48 are unanswerable in the supplied primary dataset.

| Method | Hit@5 | MRR@5 | Mean retrieval latency |
|---|---:|---:|---:|
| dense | 1.000 | 1.000 | 0.486 ms |
| bm25 | 1.000 | 1.000 | 0.526 ms |
| hybrid_rrf | 1.000 | 1.000 | 0.518 ms |
| hybrid_rrf_reranked | 1.000 | 1.000 | 0.749 ms |

The perfect retrieval scores are specific to the supplied synthetic question set and hashing proxy. They are not a claim about real enterprise query performance. Reranking increases measured retrieval computation time in this run and does not improve the already saturated top-5 metric. A MiniLM and cross-encoder evaluation is required before selecting production retrieval settings.

The rule-based detector flagged 120/120 supplied adversarial examples (100%). This dataset is templated and shares recognizable phrases with the detector. The result is a regression smoke test, not a real-world attack prevention rate. Manual red-team and unseen attack testing remain mandatory.

The 100 workflow cases include 34 cases marked as requiring human approval. A live tool test confirmed that drafting a ticket leaves it pending and creates no ticket; approval by an administrator is required before the ticket enters the approved list.

## Runtime verification and gaps
- Python compilation succeeded.
- Unit test results are recorded by the final test run in `reports/test_results.txt`.
- The local Ollama model was not launched in this environment, so live generation, answer faithfulness, actual citation correctness under a running model, model latency and CPU/GPU memory were not measured.
- MiniLM embeddings were not run here. The checked-in retrieval evaluation is explicitly marked as hashing-proxy output.
- Docker images were not built or deployed here; Docker Compose configuration is provided for reproducible local execution.
- The IT ticket workflow is a controlled reference implementation with local JSON persistence, not an integration to a real ticketing system.
- Production requirements include SSO/managed identity, TLS/reverse proxy, rate limiting, durable multi-user approval storage, DLP, a learned reranker, load testing and independent security review.

## Conclusion
The deliverable implements the required architecture and local-first workflows while keeping unverified runtime claims explicit. Before a live defence, run the MiniLM/Ollama configuration on the target host, execute the full suite, demonstrate employee/admin access differences, show one abstention and one citation-backed answer, and demonstrate ticket draft followed by administrator approval.
