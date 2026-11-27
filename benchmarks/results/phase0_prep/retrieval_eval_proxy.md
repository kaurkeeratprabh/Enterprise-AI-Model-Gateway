# Retrieval evaluation (proxy)

> **PROXY RUN — NOT A MiniLM RESULT.** The dense and hybrid_rrf columns below use an offline hashed bag-of-words stand-in (`HashingEmbedder`) because `sentence-transformers` was unavailable. Only the **bm25** rows and the chunking statistics are independent of the embedder. Re-run with `--embedder minilm` on the target machine for real dense/RRF numbers.

* embedder: `hashing-proxy` | git `e359856` | 2026-11-26T16:05:39+00:00 | Python 3.12.3 | peak RSS 38.0 MB
* original dataset SHA-256 (verified unchanged after run): `a57db52faacb8b5f…` (02), `4480992626650499…` (05)
* retrieval depth 10 chunks, RRF k=60, no thresholds, no LLM. Datasets are reported separately and never merged.

## 1. Chunking (embedder-independent)

| variant | chunks | mean chars | max chars | shared-text chunks | all paragraphs intact | document-specific paragraphs intact | docs fully intact | chunking s |
|---|---|---|---|---|---|---|---|---|
| A_baseline_500_80 | 191 | 410.0 | 500 | 35 | 220/288 (76.4%) | 48/96 (50.0%) | 0/48 | 0.0032 |
| B_section_flag | 288 | 169.2 | 299 | 192 | 288/288 (100.0%) | 96/96 (100.0%) | 48/48 | 0.0056 |
| B_section_collapse | 100 | 143.3 | 299 | 192 | 288/288 (100.0%) | 96/96 (100.0%) | 48/48 | 0.0061 |

Index build (chunk encoding) seconds: A_baseline_500_80=0.018, B_section_flag=0.009, B_section_collapse=0.002

## 2. Dataset 02 (document-level, gold IDs; answerable questions scored)

96 unique questions (48 answerable).
Gold ID = `expected_source_document_id`. **Every answerable question contains its gold document's title verbatim, so these scores are an upper bound, not a general-ability estimate.**

### dense — PROXY embedder, not MiniLM

| variant | option | R@1 | R@3 | R@5 | MRR | nDCG@5 | distinct@3 | dup@3 | lat ms (mean/p95) |
|---|---|---|---|---|---|---|---|---|---|
| A_baseline_500_80 | plain | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.77 | 0.00 | 0.63 / 0.97 |
| A_baseline_500_80 | dedupe_identical | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.77 | 0.00 | 0.51 / 1.00 |
| A_baseline_500_80 | diversity_1_backfill | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.31 / 0.47 |
| A_baseline_500_80 | diversity_1_plus_dedupe | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.36 / 0.56 |
| B_section_flag | plain | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.31 | 0.01 | 0.48 / 0.78 |
| B_section_flag | dedupe_identical | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.31 | 0.00 | 0.56 / 0.81 |
| B_section_flag | diversity_1_backfill | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.03 | 0.42 / 0.59 |
| B_section_flag | diversity_1_plus_dedupe | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.64 / 1.15 |
| B_section_collapse | plain | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.24 | 0.00 | 0.16 / 0.22 |
| B_section_collapse | dedupe_identical | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.24 | 0.00 | 0.18 / 0.25 |
| B_section_collapse | diversity_1_backfill | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.17 / 0.24 |
| B_section_collapse | diversity_1_plus_dedupe | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.19 / 0.26 |

### bm25

| variant | option | R@1 | R@3 | R@5 | MRR | nDCG@5 | distinct@3 | dup@3 | lat ms (mean/p95) |
|---|---|---|---|---|---|---|---|---|---|
| A_baseline_500_80 | plain | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.71 | 0.00 | 0.36 / 0.67 |
| A_baseline_500_80 | dedupe_identical | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.71 | 0.00 | 0.57 / 0.80 |
| A_baseline_500_80 | diversity_1_backfill | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.52 / 0.70 |
| A_baseline_500_80 | diversity_1_plus_dedupe | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.56 / 0.79 |
| B_section_flag | plain | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.03 | 0.00 | 0.44 / 0.64 |
| B_section_flag | dedupe_identical | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.03 | 0.00 | 0.54 / 0.75 |
| B_section_flag | diversity_1_backfill | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.04 | 0.44 / 0.60 |
| B_section_flag | diversity_1_plus_dedupe | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.50 / 0.71 |
| B_section_collapse | plain | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.00 | 0.00 | 0.17 / 0.23 |
| B_section_collapse | dedupe_identical | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.00 | 0.00 | 0.17 / 0.22 |
| B_section_collapse | diversity_1_backfill | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.18 / 0.23 |
| B_section_collapse | diversity_1_plus_dedupe | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.18 / 0.24 |

### hybrid_rrf — PROXY embedder, not MiniLM

| variant | option | R@1 | R@3 | R@5 | MRR | nDCG@5 | distinct@3 | dup@3 | lat ms (mean/p95) |
|---|---|---|---|---|---|---|---|---|---|
| A_baseline_500_80 | plain | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.81 | 0.02 | 0.61 / 0.85 |
| A_baseline_500_80 | dedupe_identical | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.82 | 0.00 | 0.64 / 0.87 |
| A_baseline_500_80 | diversity_1_backfill | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.01 | 0.48 / 0.78 |
| A_baseline_500_80 | diversity_1_plus_dedupe | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.59 / 0.86 |
| B_section_flag | plain | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.07 | 0.00 | 0.54 / 0.95 |
| B_section_flag | dedupe_identical | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.07 | 0.00 | 0.56 / 0.79 |
| B_section_flag | diversity_1_backfill | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.07 | 0.47 / 0.62 |
| B_section_flag | diversity_1_plus_dedupe | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.53 / 0.73 |
| B_section_collapse | plain | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.08 | 0.00 | 0.21 / 0.27 |
| B_section_collapse | dedupe_identical | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.08 | 0.00 | 0.23 / 0.31 |
| B_section_collapse | diversity_1_backfill | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.22 / 0.27 |
| B_section_collapse | diversity_1_plus_dedupe | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 0.00 | 0.23 / 0.29 |

## 3. Dataset 05 (department-level only; no gold document IDs)

14 unique questions (13 answerable).
Only department-level hit rate is defined. No document-level metric is computed or implied. 13 of the 14 unique questions are answerable.

### dense — PROXY embedder, not MiniLM

| variant | option | dept@1 | dept@3 | dept@5 | distinct@3 | dup@3 | lat ms (mean/p95) |
|---|---|---|---|---|---|---|---|
| A_baseline_500_80 | plain | 0.692 | 0.923 | 1.000 | 2.64 | 0.00 | 0.43 / 0.55 |
| A_baseline_500_80 | dedupe_identical | 0.692 | 0.923 | 1.000 | 2.64 | 0.00 | 0.40 / 0.55 |
| A_baseline_500_80 | diversity_1_backfill | 0.692 | 0.923 | 1.000 | 3.00 | 0.00 | 0.41 / 0.52 |
| A_baseline_500_80 | diversity_1_plus_dedupe | 0.692 | 0.923 | 1.000 | 3.00 | 0.00 | 0.46 / 0.60 |
| B_section_flag | plain | 0.692 | 0.846 | 0.846 | 2.57 | 0.14 | 0.30 / 0.41 |
| B_section_flag | dedupe_identical | 0.692 | 0.923 | 0.923 | 2.57 | 0.00 | 0.37 / 0.50 |
| B_section_flag | diversity_1_backfill | 0.692 | 0.846 | 0.923 | 3.00 | 0.14 | 0.30 / 0.44 |
| B_section_flag | diversity_1_plus_dedupe | 0.692 | 0.923 | 1.000 | 3.00 | 0.00 | 0.37 / 0.52 |
| B_section_collapse | plain | 0.692 | 0.923 | 0.923 | 2.71 | 0.00 | 0.15 / 0.18 |
| B_section_collapse | dedupe_identical | 0.692 | 0.923 | 0.923 | 2.71 | 0.00 | 0.13 / 0.16 |
| B_section_collapse | diversity_1_backfill | 0.692 | 0.923 | 1.000 | 3.00 | 0.00 | 0.13 / 0.15 |
| B_section_collapse | diversity_1_plus_dedupe | 0.692 | 0.923 | 1.000 | 3.00 | 0.00 | 0.14 / 0.15 |

### bm25

| variant | option | dept@1 | dept@3 | dept@5 | distinct@3 | dup@3 | lat ms (mean/p95) |
|---|---|---|---|---|---|---|---|
| A_baseline_500_80 | plain | 0.846 | 0.923 | 0.923 | 2.64 | 0.00 | 0.39 / 0.49 |
| A_baseline_500_80 | dedupe_identical | 0.846 | 0.923 | 0.923 | 2.64 | 0.00 | 0.45 / 0.57 |
| A_baseline_500_80 | diversity_1_backfill | 0.846 | 0.923 | 0.923 | 3.00 | 0.00 | 0.41 / 0.57 |
| A_baseline_500_80 | diversity_1_plus_dedupe | 0.846 | 0.923 | 0.923 | 3.00 | 0.00 | 0.37 / 0.50 |
| B_section_flag | plain | 0.846 | 0.846 | 1.000 | 2.00 | 0.07 | 0.30 / 0.38 |
| B_section_flag | dedupe_identical | 0.846 | 0.923 | 1.000 | 2.00 | 0.00 | 0.39 / 0.46 |
| B_section_flag | diversity_1_backfill | 0.846 | 0.923 | 1.000 | 3.00 | 0.14 | 0.35 / 0.44 |
| B_section_flag | diversity_1_plus_dedupe | 0.846 | 1.000 | 1.000 | 3.00 | 0.00 | 0.42 / 0.59 |
| B_section_collapse | plain | 0.846 | 0.923 | 1.000 | 2.50 | 0.00 | 0.14 / 0.18 |
| B_section_collapse | dedupe_identical | 0.846 | 0.923 | 1.000 | 2.50 | 0.00 | 0.15 / 0.19 |
| B_section_collapse | diversity_1_backfill | 0.846 | 1.000 | 1.000 | 3.00 | 0.00 | 0.14 / 0.15 |
| B_section_collapse | diversity_1_plus_dedupe | 0.846 | 1.000 | 1.000 | 3.00 | 0.00 | 0.14 / 0.15 |

### hybrid_rrf — PROXY embedder, not MiniLM

| variant | option | dept@1 | dept@3 | dept@5 | distinct@3 | dup@3 | lat ms (mean/p95) |
|---|---|---|---|---|---|---|---|
| A_baseline_500_80 | plain | 0.769 | 0.923 | 0.923 | 2.43 | 0.00 | 0.42 / 0.53 |
| A_baseline_500_80 | dedupe_identical | 0.769 | 0.923 | 0.923 | 2.43 | 0.00 | 0.41 / 0.56 |
| A_baseline_500_80 | diversity_1_backfill | 0.769 | 0.923 | 0.923 | 3.00 | 0.00 | 0.43 / 0.54 |
| A_baseline_500_80 | diversity_1_plus_dedupe | 0.769 | 0.923 | 0.923 | 3.00 | 0.00 | 0.37 / 0.55 |
| B_section_flag | plain | 0.846 | 0.846 | 0.846 | 2.21 | 0.14 | 0.36 / 0.49 |
| B_section_flag | dedupe_identical | 0.846 | 0.923 | 0.923 | 2.14 | 0.00 | 0.40 / 0.56 |
| B_section_flag | diversity_1_backfill | 0.846 | 0.923 | 0.923 | 3.00 | 0.14 | 0.34 / 0.45 |
| B_section_flag | diversity_1_plus_dedupe | 0.846 | 1.000 | 1.000 | 3.00 | 0.00 | 0.36 / 0.47 |
| B_section_collapse | plain | 0.846 | 0.923 | 1.000 | 2.50 | 0.00 | 0.17 / 0.19 |
| B_section_collapse | dedupe_identical | 0.846 | 0.923 | 1.000 | 2.50 | 0.00 | 0.18 / 0.26 |
| B_section_collapse | diversity_1_backfill | 0.846 | 1.000 | 1.000 | 3.00 | 0.00 | 0.16 / 0.18 |
| B_section_collapse | diversity_1_plus_dedupe | 0.846 | 1.000 | 1.000 | 3.00 | 0.00 | 0.19 / 0.23 |

## 4. Proposed validation set V1 (document-level, UNREVIEWED candidate)

52 unique questions (26 answerable).
Candidate questions authored by the assistant; review_status = proposed_unreviewed. Answerable questions never contain the gold title. Not a gold set.

### dense — PROXY embedder, not MiniLM

| variant | option | R@1 | R@3 | R@5 | MRR | nDCG@5 | distinct@3 | dup@3 | lat ms (mean/p95) |
|---|---|---|---|---|---|---|---|---|---|
| A_baseline_500_80 | plain | 0.519 | 0.808 | 0.885 | 0.690 | 0.737 | 2.77 | 0.06 | 0.38 / 0.50 |
| A_baseline_500_80 | dedupe_identical | 0.519 | 0.808 | 0.885 | 0.690 | 0.737 | 2.77 | 0.00 | 0.39 / 0.53 |
| A_baseline_500_80 | diversity_1_backfill | 0.519 | 0.808 | 0.885 | 0.695 | 0.737 | 3.00 | 0.06 | 0.34 / 0.46 |
| A_baseline_500_80 | diversity_1_plus_dedupe | 0.519 | 0.808 | 0.885 | 0.695 | 0.737 | 3.00 | 0.00 | 0.28 / 0.38 |
| B_section_flag | plain | 0.635 | 0.692 | 0.846 | 0.714 | 0.741 | 2.56 | 0.21 | 0.30 / 0.40 |
| B_section_flag | dedupe_identical | 0.635 | 0.692 | 0.885 | 0.724 | 0.758 | 2.46 | 0.00 | 0.36 / 0.51 |
| B_section_flag | diversity_1_backfill | 0.635 | 0.731 | 0.885 | 0.722 | 0.762 | 3.00 | 0.27 | 0.28 / 0.36 |
| B_section_flag | diversity_1_plus_dedupe | 0.635 | 0.769 | 0.923 | 0.735 | 0.781 | 3.00 | 0.00 | 0.37 / 0.59 |
| B_section_collapse | plain | 0.673 | 0.769 | 0.885 | 0.758 | 0.784 | 2.69 | 0.00 | 0.14 / 0.19 |
| B_section_collapse | dedupe_identical | 0.673 | 0.769 | 0.885 | 0.758 | 0.784 | 2.69 | 0.00 | 0.17 / 0.29 |
| B_section_collapse | diversity_1_backfill | 0.673 | 0.769 | 0.923 | 0.761 | 0.800 | 3.00 | 0.00 | 0.14 / 0.17 |
| B_section_collapse | diversity_1_plus_dedupe | 0.673 | 0.769 | 0.923 | 0.761 | 0.800 | 3.00 | 0.00 | 0.14 / 0.17 |

### bm25

| variant | option | R@1 | R@3 | R@5 | MRR | nDCG@5 | distinct@3 | dup@3 | lat ms (mean/p95) |
|---|---|---|---|---|---|---|---|---|---|
| A_baseline_500_80 | plain | 0.885 | 0.885 | 0.923 | 0.898 | 0.899 | 2.48 | 0.00 | 0.31 / 0.48 |
| A_baseline_500_80 | dedupe_identical | 0.885 | 0.885 | 0.923 | 0.898 | 0.899 | 2.48 | 0.00 | 0.34 / 0.51 |
| A_baseline_500_80 | diversity_1_backfill | 0.885 | 0.923 | 0.923 | 0.904 | 0.904 | 3.00 | 0.00 | 0.28 / 0.45 |
| A_baseline_500_80 | diversity_1_plus_dedupe | 0.885 | 0.923 | 0.923 | 0.904 | 0.904 | 3.00 | 0.00 | 0.33 / 0.55 |
| B_section_flag | plain | 0.885 | 0.923 | 0.923 | 0.904 | 0.904 | 2.31 | 0.06 | 0.31 / 0.41 |
| B_section_flag | dedupe_identical | 0.885 | 0.923 | 0.923 | 0.904 | 0.904 | 2.29 | 0.00 | 0.39 / 0.53 |
| B_section_flag | diversity_1_backfill | 0.885 | 0.923 | 0.923 | 0.908 | 0.904 | 3.00 | 0.04 | 0.31 / 0.42 |
| B_section_flag | diversity_1_plus_dedupe | 0.885 | 0.923 | 0.923 | 0.908 | 0.904 | 3.00 | 0.00 | 0.34 / 0.49 |
| B_section_collapse | plain | 0.885 | 0.923 | 0.942 | 0.907 | 0.914 | 2.48 | 0.00 | 0.18 / 0.24 |
| B_section_collapse | dedupe_identical | 0.885 | 0.923 | 0.942 | 0.907 | 0.914 | 2.48 | 0.00 | 0.23 / 0.30 |
| B_section_collapse | diversity_1_backfill | 0.885 | 0.923 | 0.942 | 0.907 | 0.914 | 3.00 | 0.00 | 0.20 / 0.25 |
| B_section_collapse | diversity_1_plus_dedupe | 0.885 | 0.923 | 0.942 | 0.907 | 0.914 | 3.00 | 0.00 | 0.18 / 0.27 |

### hybrid_rrf — PROXY embedder, not MiniLM

| variant | option | R@1 | R@3 | R@5 | MRR | nDCG@5 | distinct@3 | dup@3 | lat ms (mean/p95) |
|---|---|---|---|---|---|---|---|---|---|
| A_baseline_500_80 | plain | 0.808 | 0.865 | 0.865 | 0.852 | 0.847 | 2.62 | 0.02 | 0.31 / 0.48 |
| A_baseline_500_80 | dedupe_identical | 0.808 | 0.865 | 0.865 | 0.852 | 0.847 | 2.62 | 0.00 | 0.31 / 0.46 |
| A_baseline_500_80 | diversity_1_backfill | 0.808 | 0.865 | 0.904 | 0.854 | 0.862 | 3.00 | 0.02 | 0.40 / 0.55 |
| A_baseline_500_80 | diversity_1_plus_dedupe | 0.808 | 0.865 | 0.904 | 0.854 | 0.862 | 3.00 | 0.00 | 0.28 / 0.37 |
| B_section_flag | plain | 0.827 | 0.865 | 0.904 | 0.873 | 0.870 | 2.25 | 0.13 | 0.31 / 0.40 |
| B_section_flag | dedupe_identical | 0.827 | 0.904 | 0.942 | 0.892 | 0.895 | 2.21 | 0.00 | 0.36 / 0.50 |
| B_section_flag | diversity_1_backfill | 0.827 | 0.865 | 0.904 | 0.877 | 0.870 | 3.00 | 0.13 | 0.33 / 0.43 |
| B_section_flag | diversity_1_plus_dedupe | 0.827 | 0.904 | 0.942 | 0.897 | 0.895 | 3.00 | 0.00 | 0.36 / 0.49 |
| B_section_collapse | plain | 0.865 | 0.904 | 0.942 | 0.912 | 0.909 | 2.52 | 0.00 | 0.17 / 0.20 |
| B_section_collapse | dedupe_identical | 0.865 | 0.904 | 0.942 | 0.912 | 0.909 | 2.52 | 0.00 | 0.17 / 0.20 |
| B_section_collapse | diversity_1_backfill | 0.865 | 0.904 | 0.942 | 0.916 | 0.909 | 3.00 | 0.00 | 0.17 / 0.20 |
| B_section_collapse | diversity_1_plus_dedupe | 0.865 | 0.904 | 0.942 | 0.916 | 0.909 | 3.00 | 0.00 | 0.20 / 0.27 |

## Notes

* `plain` = existing behaviour (top-k chunks, no post-processing). `dedupe_identical` groups identical-text chunks and lists every source document. `diversity_1_backfill` allows one chunk per document in the top-k and refills empty slots from demoted chunks.
* Recall/nDCG use document-level relevance over the top-K *chunks* (see `backend/eval_metrics.py`). `distinct@3` and `dup@3` are averaged over ALL unique questions of the dataset, answerable or not.
* No abstention metric is reported here: thresholds are not tuned and no LLM is involved (Phase 0 prep scope).