# Model card — Enterprise AI Gateway reference configuration

## System
A retrieval-augmented enterprise assistant. It is a composed system (local generative model + embedding model + retrieval/reranking + policy filters), not a newly trained foundation model.

## Generative model
- Runtime: Ollama (mandatory).
- Default candidate: `qwen2.5:1.5b`.
- Additional allowlisted candidate: `llama3.2:1b`.
- Provider interface: `backend/model_gateway_v2.py`.
- Default routing: local only. Cloud adapter is optional and disabled by default.

**Benchmark status:** No Ollama inference benchmark was run in the build environment. Model latency, throughput, memory and answer quality must be measured on the deployment host. The two candidate models are configured as candidates, not declared winners.

## Embedding model
- Default: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
- Offline CI fallback: deterministic hashing embedder.
- Hashing proxy results are explicitly not semantic embedding results and must not be compared as if they were MiniLM.

## Intended use
Grounded lookup over the provided synthetic enterprise corpus; policy and procedure Q&A; evidence-backed abstention; controlled IT ticket drafting; admin review of system health.

## Out of scope
Autonomous consequential actions, HR decisions, legal/medical advice, unrestricted internet search, secret management, identity proofing, and production-grade DLP.

## Limitations
Small local models can omit details, misread complex policy, or generate unsupported statements. Heuristic prompt-injection detection is incomplete. Lexical reranking is not a cross-encoder. Citation presence does not prove semantic faithfulness. Synthetic evaluation does not establish production safety.

## Evaluation summary
See `reports/evaluation/evaluation_results.json`. Current recorded run uses the hashing proxy and provided synthetic datasets. Retrieval hit rate and MRR are reported per dense/BM25/hybrid mode. The 120-case adversarial suite is templated; rule-based block coverage is a narrow smoke test. Re-run with MiniLM and the deployment Ollama model before any production claim.

## Hardware guidance
- CPU-compatible: small Ollama model (`qwen2.5:1.5b` or `llama3.2:1b`) and hashing embedder as a degraded/offline fallback. Expect materially slower generation and weaker semantic retrieval than GPU-backed inference + MiniLM.
- Recommended evaluation environment: modern multi-core CPU, 16 GB RAM minimum as a practical starting point, SSD; a supported GPU with sufficient VRAM improves model latency. Actual requirements depend on quantization, context length and concurrency.
- Download model weights before disconnecting from the internet. Ollama and the embedding model then run locally.
