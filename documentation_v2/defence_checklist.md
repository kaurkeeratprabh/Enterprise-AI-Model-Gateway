# Live defence checklist

## Demonstration sequence
1. Start Docker Compose and show `GET /health` reports the local Ollama model.
2. Sign in at `/app/` as an employee and ask a question covered by a corpus policy; show evidence and citation IDs.
3. Ask an unsupported question and demonstrate the evidence-threshold abstention.
4. Attempt a prompt override / secret-exfiltration request and show the pre-generation safety refusal.
5. Open `/app/admin.html` as admin; show 48 corpus documents, index state and telemetry.
6. Demonstrate employee/admin access separation using a restricted document query and admin-only KB endpoints.
7. Use `draft_it_ticket` as an employee; show it remains pending. Try employee approval (403), then approve as admin.
8. Run retrieval evaluation and explain why the hashing-proxy score is not a production-quality claim.
9. Explain local-only model fallback, optional cloud opt-in/redaction, and remaining production hardening.

## Commands
```bash
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:1.5b
# Admin: POST /admin/ingest
# Retrieval and safety evaluation:
docker compose exec api python backend/evaluation/run_eval.py --embedder minilm
# Live generation evaluation (model must be available):
docker compose exec api python backend/evaluation/evaluate_generation.py --model qwen2.5:1.5b
```

## Honest limitations to state
- The local Ollama inference and MiniLM embedding model are configured but were not run in the build environment.
- The checked-in 100% adversarial block result is for the known synthetic test set only.
- The reranker is deterministic and lexical-signal based, not a learned cross-encoder.
- The ticket tool is a locally persisted reference workflow, not an integration with a real ITSM system.
- Use real deployment-host latency and memory measurements during the defence; do not invent them.
