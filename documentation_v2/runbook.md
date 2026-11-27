# Setup, deployment and operator runbook

## Prerequisites
- Docker Engine + Docker Compose plugin.
- Internet access once to pull containers and model weights.
- Local disk for Ollama model weights, corpus, vector index and telemetry.

## Quick start
```bash
cp .env.example .env
# Edit .env: use unique AUTH_SECRET, ADMIN_PASSWORD and EMPLOYEE_PASSWORD.
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:1.5b
```
The embedding model downloads the first time MiniLM is initialized. Then open `http://localhost:8000/app/`.

Login usernames are `admin` and `employee`; passwords are the values configured in `.env`. Do not use the development defaults in production.

## Ingest the supplied corpus
After logging in as admin, call `POST /admin/ingest`, or use the API:
```bash
curl -X POST http://localhost:8000/admin/ingest \
  -H "Authorization: Bearer $ADMIN_TOKEN"
```
The corpus directory is mounted at `/app/data/corpus`. Ingestion is idempotent. Check:
- `GET /admin/kb/documents`
- `GET /admin/kb/index/status`
- `GET /admin/system`

## CPU fallback
```bash
docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build
```
The CPU override selects the deterministic hashing embedder. This allows offline smoke testing and avoids a large embedding-model dependency, but semantic retrieval quality is lower. It is not acceptable to present hashing-proxy results as MiniLM benchmarks.

## Useful endpoints
| Endpoint | Access | Purpose |
|---|---|---|
| `POST /login` | Public | Obtain bearer token |
| `GET /health` | Public | API and Ollama health |
| `POST /ask` | Employee/admin | Grounded RAG answer |
| `POST /search` | Employee/admin | Evidence retrieval |
| `POST /tools/search-policy` | Employee/admin | Read-only policy search tool |
| `POST /tools/draft-it-ticket` | Employee/admin | Stage IT ticket; does not execute |
| `GET /admin/approvals` | Admin | Pending requests |
| `POST /admin/approvals/approve` | Admin | Confirm consequential ticket creation |
| `GET /admin/observability` | Admin | Latency, citation, abstention, fallback and event metrics |
| `/admin/kb/*` | Admin | Ingest, version, delete, reindex and verify documents |

## Evaluation
```bash
docker compose exec api python backend/evaluation/run_eval.py --embedder minilm
```
For live generation, citation, answer-token-overlap and abstention evaluation (requires the local model to be pulled and the corpus indexed):
```bash
docker compose exec api python backend/evaluation/evaluate_generation.py --model qwen2.5:1.5b
```
For local Python:
```bash
python -m venv .venv
# activate venv
pip install -r requirements.txt -r requirements-phase1.txt
export KB_CORPUS_DIR=./data/corpus
export KB_DATA_DIR=./data/kb
export KB_EMBEDDER=hashing  # or minilm
python backend/evaluation/run_eval.py --embedder hashing
python -m unittest discover -s tests -t .
```

## Backups and maintenance
Back up `data/kb`, `data/telemetry` and `.env` securely (never publish `.env`). Verify the KB with `GET /admin/kb/verify`; use `POST /admin/kb/index/sync` to fill missing vectors or `POST /admin/kb/index/rebuild` after model changes. Restrict access to Ollama port 11434.

## Troubleshooting
- `503 Local Ollama is unavailable`: check `docker compose ps`, `docker compose logs ollama`, and model availability with `docker compose exec ollama ollama list`.
- `IndexUnavailableError`: run index sync; if corrupt, rebuild.
- Missing corpus: check `KB_CORPUS_DIR` and volume mapping, then run admin ingest.
- CPU slow: use smaller quantized model, reduce concurrency/context, and expect lower throughput.
- API starts before model pull completes: retry after Ollama reports model availability.

## Production hardening still required
Use a durable user directory/SSO, TLS, rate limiting, persistent approval queue/ITSM integration, multi-process telemetry store, stronger DLP, formal cross-encoder reranking, backup automation and external security review.
