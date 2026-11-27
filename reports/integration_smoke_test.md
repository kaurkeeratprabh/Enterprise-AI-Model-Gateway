# Integration smoke test

Executed with the FastAPI TestClient, the indexed 48-document synthetic corpus, and the hashing proxy.

| Check | Result |
|---|---|
| Employee token cannot access admin system endpoint | PASS (403) |
| Admin token can access system endpoint | PASS (200) |
| Employee cannot access admin KB document endpoint | PASS (403) |
| Direct prompt injection is blocked before model call | PASS |
| Employee hybrid search endpoint | PASS (200) |
| Employee can stage an IT ticket without executing it | PASS (`pending_approval`) |
| Employee cannot approve own ticket | PASS (403) |
| Administrator can approve staged ticket | PASS (200) |
| Chat UI static route | PASS (200) |
| Admin UI static route | PASS (200) |

The live Ollama generation endpoint was not exercised because an Ollama daemon/model was not running in the build environment.
