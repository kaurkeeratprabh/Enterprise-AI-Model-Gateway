# Project 03 â€” Hybrid Enterprise GenAI & Local Model Intelligence Platform

A local-first enterprise RAG assistant built on the supplied Phase 0/Phase 1 gateway and corpus. The additive v2 app is `backend.app_v2:app`; the original Phase 0/1 files are retained unchanged for compatibility.

## Quick start
1. Copy `.env.example` to `.env`; set a unique `AUTH_SECRET`, `ADMIN_PASSWORD`, and `EMPLOYEE_PASSWORD`.
2. `docker compose up -d --build`
3. `docker compose exec ollama ollama pull qwen2.5:1.5b`
4. Open `http://localhost:8000/app/` for chat or `http://localhost:8000/app/admin.html` for the administrator/evaluation console; sign in and run corpus ingestion.
5. Check `GET /admin/system` and ask a corpus-grounded question.

See [`documentation_v2/runbook.md`](documentation_v2/runbook.md) for full instructions, endpoints, CPU fallback and troubleshooting.

## Evaluation
`python backend/evaluation/run_eval.py --embedder hashing` runs offline retrieval ablations and the supplied adversarial/workflow smoke tests. Use `--embedder minilm` for the real embedding model. The checked-in evaluation results use the hashing proxy and must not be described as MiniLM quality.

## Project documentation
- `documentation_v2/architecture.md`
- `documentation_v2/threat_model.md`
- `documentation_v2/model_card.md`
- `documentation_v2/observability_report.md`
- `documentation_v2/final_technical_report.md`
- `documentation_v2/runbook.md`

## Compatibility note
`backend.main:app` is the untouched Phase 0/Phase 1 starter. Deploy the additive v2 app (`backend.app_v2:app`) using the supplied Dockerfile. This keeps the original compatibility checks passing.

---

## Reviewer Access – Demo Credentials

Use the following accounts to explore the application.

| Role | Username | Password |
|---|---|---|
| Administrator | admin | Admin@123 |
| Employee | employee | Employee@123 |

**Note:** These are public demo-only credentials. They are not intended for production use.

### Open the application

After starting the backend, visit:

- Application: http://127.0.0.1:8000/app/
- API documentation: http://127.0.0.1:8000/docs

### What reviewers can explore

- Role-based authentication and access control
- AI Assistant and RAG functionality
- Document management and knowledge retrieval
- System health and model status
- Administrator dashboard and controls

See `documentation_v2/runbook.md` for setup instructions.
