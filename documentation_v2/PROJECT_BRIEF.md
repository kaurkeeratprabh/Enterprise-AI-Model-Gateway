# PROJECT 03 – HYBRID ENTERPRISE GENAI & LOCAL MODEL INTELLIGENCE PLATFORM
**Duration:** 30 calendar days | **Individual assessment** | **100 marks** | **Expert / very high difficulty**

## Scenario
Build a secure enterprise AI assistant that runs a local open-weight language model and can optionally route selected requests to an approved cloud GenAI provider. The system must retrieve grounded knowledge from a document corpus, cite sources, abstain when evidence is insufficient, resist prompt injection, use tools safely, and expose measurable evaluation and observability.

This is a systems engineering project. A chat UI connected to an LLM is not sufficient.

## Core architecture
- Frontend chat and admin/evaluation console.
- Backend API with authentication and role-based access.
- Model gateway/provider abstraction: local Ollama mandatory; cloud provider optional.
- Document ingestion, parsing, chunking, metadata and versioning.
- Hybrid retrieval (keyword + vector) and reranking.
- RAG answer generation with citations and abstention.
- Guardrails for prompt injection, sensitive data and unsafe outputs.
- Agent/tool orchestration with least privilege and human approval.
- Evaluation harness for quality, retrieval, latency, cost and safety.
- Telemetry, trace IDs, model routing, fallback and drift/quality monitoring.

## Mandatory capabilities
1. Local model inference through Ollama or equivalent local runtime.
2. Provider-independent model interface; do not hardwire application logic to one model.
3. Document ingestion with chunking, metadata, deduplication and version control.
4. Embedding and vector indexing with hybrid retrieval.
5. Reranking and retrieval ablation comparison.
6. Grounded answers with document citations and evidence snippets.
7. Abstention for unanswerable questions.
8. Prompt-injection and data-exfiltration resistance.
9. Role-aware retrieval and authorization checks.
10. Tool calling for at least two safe workflows; consequential actions must require human approval.
11. Automated evaluation using provided ground truth and adversarial test cases.
12. Observability dashboard/report for latency, routing, errors, fallback, citation rate and feedback.
13. Reproducible deployment using Docker Compose and documented local hardware assumptions.

## Constraints
- Local model execution is mandatory; cloud-only solutions fail the core requirement.
- Cloud GenAI use is optional. If used, implement explicit routing and redact/block restricted data before external calls.
- Never upload secrets or sensitive data to public model endpoints.
- Do not train a foundation model from scratch. Focus on inference, RAG, evaluation, safety and system design.
- Provide a CPU-compatible fallback configuration; document realistic latency and quality trade-offs.
- All provided company documents and evaluation records are fictional/synthetic.

## Final deliverables
Working application; source code; Docker Compose; ingestion and indexing pipeline; model gateway; evaluation scripts and results; safety test report; tool workflow demonstration; observability report; architecture diagram; threat model; model card; setup guide; final technical report and live defence.
