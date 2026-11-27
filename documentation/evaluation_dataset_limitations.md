# Evaluation dataset limitations

All figures below are produced by `benchmarks/dataset_audit.py` (saved in `benchmarks/results/phase0_prep/dataset_audit.json`).
The original files are never modified; their SHA-256 hashes are checked before and after every run.

| File | SHA-256 (first 16) |
|---|---|
| `02_evaluation_datasets/rag_qa_ground_truth_240.csv` | `a57db52faacb8b5f` |
| `05_EVALUATION_DATA/rag_qa_ground_truth.csv` | `4480992626650499` |

**Roles (decided, not merged):** Dataset 02 = provisional *document-level* benchmark. Dataset 05 = supplementary *department-level* benchmark.
Results for the two are always reported in separate tables. A third, proposed set (V1, see below) is also reported separately.

## Dataset 02 — document-level (gold `expected_source_document_id`)

| Property | Measured | Consequence |
|---|---|---|
| Rows / unique questions | 240 / 96 (48 answerable ×4 identical rows, 48 unanswerable ×1) | Row counts overstate sample size. **Evaluate on unique questions (n = 96; 48 scoreable for retrieval).** |
| Repeated rows | Identical gold ID and reference answer; the 4 copies never differ in difficulty label | The `easy/medium/hard` labels are not a real difficulty signal. |
| Gold document title appears verbatim in the question | **192 / 192** answerable rows | Retrieval is almost trivially solvable by keyword match. Scores saturate at 1.000 and **cannot distinguish chunkers or retrieval modes**. They are an upper bound, not an ability estimate. |
| Question templates | 1 answerable template, 1 unanswerable template | No linguistic diversity (no paraphrase, no multi-document, no numeric reasoning). |
| Unanswerable rows carry a gold ID | 48 / 48 | That ID is the *related* document the question is about, **not** an answer source. It must be excluded from Recall/MRR/nDCG. |
| Abstention shortcut | Every unanswerable question contains `singapore` (0 corpus documents do), plus `internal`, `exact`, `exception`, `limit`, `process` | The rule *"abstain iff question contains 'singapore'"* scores **100 % (96/96)** with no model and no evidence assessment. **Dataset 02 must not be used to evaluate or tune abstention.** |

## Dataset 05 — department-level (`expected_department`, no gold document IDs)

| Property | Measured | Consequence |
|---|---|---|
| Rows / unique questions | 240 / 14 (rows per question: 5, 5, 6, 6, 15, 22, 22, 22, 22, 23, 23, 23, 23, 23) | Effective sample size is 14. A single question moves a rate by 7 points. |
| Answerable / unanswerable (unique) | 13 / 1 | Abstention cannot be measured with one negative. "Always answer" already scores 92.9 %. |
| Gold document IDs | None | **Only department-level hit rate is computed. No document-level metric is computed or implied.** Department names are mapped to corpus front-matter with `benchmarks/dept_map.json` (taken from the Phase 0 script; names only). |
| Department hit is a weak signal | Any chunk from the right department counts | Cheap to satisfy; it cannot show that the *right document* was found. |
| Reference answers vs corpus | Phase 0's hand-read evidence map flagged several reference answers as contradicting the corpus (e.g. the four purchase-approval questions use thresholds the corpus does not contain) | Reference answers are **not safe to use as answer-correctness gold** until a human decides which source is authoritative (see blockers). Retrieval-only department hit is unaffected. |

## What is and is not claimed

* No original ground-truth label was changed. Nothing was merged or relabelled.
* The Phase 0 evidence map is *provisional* and was not promoted to gold.
* No abstention threshold was tuned. No final-evaluation question was used to choose any parameter.
