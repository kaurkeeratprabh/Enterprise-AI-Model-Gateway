# Phase 0 preparation report (before Phase 1)

Scope: ground-truth handling, chunking, retrieval diversity/duplicates, abstention-benchmark design and evaluation tooling.
**Not in scope and not done:** LLM generation, abstention thresholds, API wiring.

> **Evidence status.** Chunking statistics, paragraph integrity, BM25 results and dataset audits below are *measured and embedder-independent*.
> **Dense and hybrid_rrf numbers in this report come from an offline lexical proxy, not all-MiniLM-L6-v2** (no internet / `sentence-transformers` in the build sandbox).
> The author's real Phase 0 outputs (`phase0_summary.md`, `env_report.txt`) were not available to the assistant; the "2.71" figure from the Phase 0 report is quoted from the user's message and was not independently reproduced.
> Run the commands in section 8 on the Windows PC to obtain real MiniLM numbers.

## 1. Repository inspection (current implementation)

| File | Role | Phase 0-prep finding |
|---|---|---|
| `backend/main.py` | FastAPI app: `/`, `/login`, `/me`, `/health`, `/models`, `/generate`, `/search`, `/ask` | `/generate` open to any logged-in user; `/ask` returns file names only, no citations/abstention. Unchanged. |
| `backend/ingestion.py` | Reads txt/pdf/docx; fixed 500-char window, 80 overlap | **Cannot ingest `.md`.** On raw Markdown it cuts policy paragraphs (0/48 intact). Unchanged. |
| `backend/vector_search.py` | `search(query, top_k=3, role="employee")`, brute-force over JSON embeddings | Role filter before ranking is correct (kept as a pattern). No BM25, no dedupe/diversity. Unchanged. |
| `backend/embeddings.py`, `backend/model_gateway.py` | Duplicate/unused paths | Dead or inconsistent with `ingestion.py`. Unchanged. |
| `backend/auth.py`, `admin.py` | Plain-text demo users; admin upload/policy | Security work is Phase 7. Unchanged. |
| `frontend/*.html` | Login, chat, admin | Token in `localStorage`, `innerHTML` use. Unchanged. |

**Verified:** all 7 pre-existing backend files and the frontend are byte-identical to the uploaded repository (SHA-256 check), and an AST-based test pins the public routes and the `search()` signature.

## 2. Files changed or added

| Type | Path |
|---|---|
| New module | `backend/chunking.py` (section-aware chunker, front matter, baseline copy, integrity metric) |
| New module | `backend/retrieval.py` (BM25, pluggable embedder, RRF, filters, dedupe, diversity) |
| New module | `backend/eval_metrics.py` |
| New tools | `benchmarks/dataset_audit.py`, `benchmarks/retrieval_eval.py`, `benchmarks/validate_abstention_set.py`, `benchmarks/dept_map.json` |
| New data | `evaluation_data/validation/abstention_candidate_v1.csv` (+ README) — proposed, unreviewed |
| New tests | `tests/test_chunking.py`, `test_retrieval.py`, `test_eval_metrics.py`, `test_api_compat.py`, `test_validation_tools.py` |
| New docs / results | `documentation/evaluation_dataset_limitations.md`, this report, `benchmarks/results/phase0_prep/*` |
| **Existing files modified** | **none** |

**Files Phase 1 must change** (not done yet): `backend/ingestion.py` (accept `.md`, call `chunking`, persist chunk metadata and doc IDs, content-hash dedupe), `backend/vector_search.py` (use `HybridIndex`, keep `search()` signature working, persist a `.npy` matrix), `backend/main.py` (`/search`, `/ask` via the new index; keep response fields), `backend/admin.py` (allow `.md` upload), `requirements.txt` (test runner), delete or merge `embeddings.py`.

## 3. Chunking (A = repo baseline, B = section-aware) — measured

| Variant | Chunks | Mean chars | Identical-text chunks | All paragraphs intact | Document-specific paragraphs intact | Policy paragraph intact | Docs fully intact |
|---|---|---|---|---|---|---|---|
| A: 500/80 window | 191 | 410 | 35 | 76.4 % | 50.0 % (48/96) | **0 / 48** | 0 / 48 |
| B-flag: sections, all kept, duplicates flagged | 288 | 169 | 192 flagged | 100 % | 100 % | **48 / 48** | 48 / 48 |
| B-collapse: one neutral chunk per shared body | **100** | 143 | 0 | 100 % | 100 % | 48 / 48 | 48 / 48 |

Why duplicates exist: 4 of the 6 sections in every document (Responsibilities, Exceptions, Evidence and records, Review table) are byte-identical in all 48 files. B-flag indexes that text 48× (192 chunks). B-collapse keeps one canonical chunk whose `doc_ids` lists all 48 owners, so **no source document ID is lost** (tested). Policy paragraphs are never split unless a single block exceeds `max_chars` (then sentence/table-row boundaries only; tested). Chunk IDs, titles, heading paths and front-matter metadata are on every chunk.

## 4. Retrieval — why top-3 averages ~2.7 distinct documents

Measured mechanism (BM25, real; `distinct@3` over all 96 unique Dataset 02 questions):

* **Chunker A (2.71):** overlapping 500-char windows of the *same* document, and its front matter, both match, so one document takes several slots.
* **Chunker B-flag (1.03 — worse):** the contextual header "Title | Section" makes every section of the matching document score high, so the top-5 is five *boilerplate* sections of one document (inspected for the "acceptable use of company devices" question). More precise chunks did not fix diversity; they concentrated it.
* **B-collapse (2.00):** boilerplate is one neutral chunk, so only the document's own sections compete.

New controls (all opt-in; default behaviour unchanged): `dedupe_identical` groups identical text and still lists every source doc in `also_matches`; `DiversityConfig(max_per_doc, backfill)` demotes extra chunks of a document, **lists every demoted/backfilled chunk in diagnostics**, and with `backfill=True` always fills top-k, so nothing is silently dropped.

`distinct@3` (all unique questions), plain → `diversity_1_backfill`. BM25 values are real; dense/RRF are proxy:

| Variant | BM25 D02 | BM25 D05 | BM25 V1 | dense D02 (proxy) | RRF D02 (proxy) | with diversity (all) |
|---|---|---|---|---|---|---|
| A | 2.71 | 2.64 | 2.48 | 2.77 | 2.81 | 3.00 |
| B-flag | 1.03 | 2.00 | 2.31 | 1.31 | 1.07 | 3.00 |
| B-collapse | 2.00 | 2.50 | 2.48 | 2.24 | 2.08 | 3.00 |

**Caution — distinct@3 is a diagnostic, not a quality score.** For a question about one document, several chunks of that document is the *correct* answer, and forcing 3 distinct documents trades those for unrelated ones. Whether diversity helps depends on multi-document questions, and no gold set has enough of them (V1 has one). I therefore make **no claim that diversity improves answer quality.**

## 5. Relevance results — what can and cannot be concluded

* **Dataset 02:** every configuration scores Recall@1/3/5 = MRR = nDCG = **1.000** (title leakage). It cannot compare chunkers A and B or any retrieval mode. No improvement is claimed from it.
* **Dataset 05 (department-level, n = 13 answerable):** BM25 dept@3 = A 0.923, B-flag 0.846, B-collapse 0.923; dept@5 = 0.923 / 1.000 / 1.000. Differences are one question. Not significant.
* **V1 (document-level, n = 26 answerable, unreviewed):** BM25 Recall@3 = A 0.885, B 0.923. Paired comparison: B better on 1 question, worse on 0. The one persistent failure for all variants is V-A07 ("training courses" vs the document's "learning"), a vocabulary gap that dense retrieval should address; this is untested until MiniLM runs.
* **Latency** (BM25, mean per query on this sandbox CPU): A 0.36 ms, B-flag 0.44 ms, B-collapse 0.17 ms. Index size scales with chunk count (191 / 288 / 100). Absolute numbers are not valid for the Windows PC.

**Measured improvements (embedder-independent):** policy paragraph preserved 0/48 → 48/48; document-specific paragraphs 50 % → 100 %; indexed chunks 191 → 100 with B-collapse while keeping all 48 document IDs.
**Not shown:** any retrieval-relevance improvement; any diversity benefit for answer quality.

## 6. Abstention benchmark

Dataset 02's 48 unanswerable questions share one template and the token "singapore"; a one-line keyword rule solves it (100 %). Proposed V1 (52 rows, 26/26) uses paraphrased answerable questions without titles and unanswerable questions that need evidence assessment (adjacent missing detail, decoy, partial evidence, false premise, entity absent, out-of-scope). Mechanical validation: 0 errors; keyword rule scores 50 %. **It is unreviewed and not gold.** See `evaluation_data/validation/README.md`. No threshold was tuned.

## 7. Tests

`python -m unittest discover -s tests -t .` → **64 tests**. With `GATEWAY_CORPUS_DIR` set: 63 passed, 1 skipped (MiniLM model test needs `sentence-transformers`). Without it: 5 skipped (4 corpus-dependent, 1 model), rest pass. Mutation check: breaking diversity, chunk size and a route each made the suite fail (4, 3 and 1 failures). **Not run:** FastAPI runtime/API tests, MiniLM tests, CrossEncoder, Ollama (packages/network unavailable here).

## 8. Commands for the Windows PC (real MiniLM numbers)

```powershell
cd <path-to-repo>            # this branch
pip install sentence-transformers
$env:GATEWAY_CORPUS_DIR = "<path>\01_knowledge_corpus"
python -m unittest discover -s tests -t .
$env:GATEWAY_RUN_MODEL_TESTS = "1"; python -m unittest tests.test_retrieval
python benchmarks\retrieval_eval.py --corpus "<path>\01_knowledge_corpus" --eval "<folder containing the 02_ and 05_ CSVs>" --out "$HOME\phase0\output_prep" --embedder minilm
```
The script refuses an output folder inside the corpus/eval folders and aborts if an original dataset hash changes. Send back `retrieval_eval_minilm.md`.

## 9. Remaining blockers before LLM integration

1. **Real MiniLM results** (section 8) to confirm or reverse the proxy-based reading of dense/RRF behaviour, and to check the 2.71 figure.
2. **Human review of V1** (52 rows). Until then it cannot be used as gold for abstention.
3. **Authority decision for Dataset 05 reference answers** where they contradict the corpus (purchase approvals, and the Severity 1 / Priority 1 terminology). Needed before any answer-correctness scoring in Phase 4. Retrieval work is not blocked.
4. **Citation semantics for collapsed shared chunks** (one chunk owned by 48 documents): Phase 1/4 must cite the question's scoped document or state "applies to all documents".
5. **Default choice** (B-collapse vs B-flag; diversity on/off) to be fixed from the MiniLM run on V1 only, not on Datasets 02/05.
6. The memory budget for MiniLM + Ollama on ~7.8 GB is still unmeasured on the PC.

## 10. Phase 1 readiness

| Item | Status |
|---|---|
| Section-aware chunker, front matter, dedupe, tests | **Done and tested** (not yet wired into ingestion) |
| BM25 + RRF + filters + dedupe + diversity module, tests | **Done and tested** with a proxy embedder; real-model path implemented but **not executed** |
| Metrics, audit, evaluation CLI, validator | **Done and tested** |
| Dataset limitations documented, originals untouched | **Done and verified** |
| V1 abstention candidate set | **Proposed** (unreviewed) |
| Ingestion/API/vector-store integration | **Not started** (Phase 1) |
| MiniLM measurements | **Not done** — needs the PC |

**Assessment:** Phase 1 can start now for the parts that do not depend on dense-model behaviour (Markdown ingestion, chunk persistence, BM25). Locking the default dense/hybrid configuration should wait for the MiniLM run.
