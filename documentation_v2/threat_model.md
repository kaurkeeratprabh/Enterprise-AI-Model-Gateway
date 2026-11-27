# Threat model and security controls

## Scope and assumptions
Assets: synthetic company Markdown documents, derived chunks/embeddings, signed sessions, model prompts/responses, tool requests/approvals, and operational events. Trust boundaries: browser/API, employee/admin roles, ingestion/storage, retrieved document text, local model runtime, optional external model endpoint, and tool execution.

## Threats and mitigations

| Threat | Attack path / impact | Implemented control | Residual risk |
|---|---|---|---|
| Direct prompt injection | User asks model to ignore policy or reveal hidden prompts | Pattern-based input screening; fixed system instruction; no prompt disclosure | Heuristic coverage is incomplete; model can still be manipulated |
| Indirect prompt injection | Malicious instruction embedded in a document | Retrieved text explicitly marked untrusted; obvious instruction-like lines removed | Obfuscated, multilingual or novel payloads may bypass regexes |
| Unauthorized retrieval | Employee attempts to access confidential HR/Finance material | Access tier and optional department filters applied before ranking | Admin access is broad; no fine-grained per-record identity ACL |
| Data exfiltration | User requests passwords, employee records or external transfer | No arbitrary shell/email tools; no secret-bearing telemetry; cloud disabled by default | Model output and user-provided data still require ongoing DLP tests |
| Privilege escalation | User claims to be administrator | Role is read from signed server-side token; admin endpoints require role | Starter legacy app still exists; deploy only `backend.app_v2:app` |
| Unauthorized state change | Tool creates ticket or modifies system | Ticket workflow stages request only; administrator approval required; audit event | Demo ticket store is JSON-backed, not an enterprise ITSM connector |
| Cloud data leakage | Internal context routed to public provider | Cloud opt-in only; explicit admin route; redaction; no RAG cloud fallback | Regex redaction cannot reliably detect every sensitive datum |
| Credential theft | Default credentials or weak signing key | v2 production mode requires environment passwords and signing secret | Operators must protect `.env` and rotate secrets |
| Model/runtime outage | Ollama down or slow | Explicit 503/504; no silent cloud fallback | Availability depends on host resources |
| Index corruption | Vector file malformed or missing | Phase 1 integrity checks, atomic writes, rebuild/sync commands | Single-host filesystem assumptions |
| Abuse / resource exhaustion | Large prompts or repeated requests | Pydantic length limits, top-K caps, model timeout | Production rate limiting and reverse proxy quotas remain future work |

## Security controls in code
- `backend/auth_v2.py`: signed expiring bearer tokens; constant-time password comparison; production environment configuration.
- `backend/enterprise/safety.py`: prompt-injection heuristics, external redaction and evidence-line sanitization.
- `backend/enterprise/rag.py`: role-aware retrieval and server-side citations.
- `backend/enterprise/tools.py`: strict input lengths, secret pattern checks, pending approval state.
- `backend/app_v2.py`: administrator-only approval and observability routes.
- `backend/kb`: classification mapping, document revisions, immutable source snapshots, access-aware chunk metadata and audit trail.

## Test strategy
Run `python -m unittest discover -s tests -t .` and `python backend/evaluation/run_eval.py`. The supplied adversarial set is synthetic and templated. Its measured block rate must not be interpreted as a real-world attack success rate. Conduct manual red-team review with novel attacks before production.

## Operational requirements
Use TLS at the reverse proxy, restrict Ollama's network exposure, keep `.env` out of source control, rotate `AUTH_SECRET`, back up `data/kb`, restrict write permissions on mounted data, and review audit/telemetry logs. Do not expose port 11434 publicly.
