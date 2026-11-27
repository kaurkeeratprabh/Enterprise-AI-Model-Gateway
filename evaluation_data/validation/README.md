# Proposed validation set V1 (`abstention_candidate_v1.csv`)

**Status: PROPOSED, UNREVIEWED.** Every row has `review_status = proposed_unreviewed`. It is not ground truth.

**Provenance.** Written by Claude (AI assistant) from the text of `01_knowledge_corpus`, in the Phase-0-prep session. It is *not* part of
Dataset 02 or 05 and never replaces or edits them. Intended use: a validation set for choosing retrieval options and, later, for developing
abstention logic, so the original datasets stay untouched for final reporting.

**Design (52 rows = 26 answerable + 26 unanswerable).**
* Answerable questions are paraphrased, never contain the gold document title, and each has verbatim `evidence_substrings` from the gold document(s). Types: paraphrase, specific fact, numeric threshold, two facts in one document, multi-document.
* Unanswerable questions require assessing evidence. 16 are *adjacent-missing-detail* (the topic exists, the asked detail does not), plus decoy-nearby-fact, partial-evidence trap, false premise, entity not in corpus, out-of-scope topic, and one easy out-of-domain control.
* No unanswerable question shares a template or a distinguishing keyword with the others (checked below).

**Mechanical checks** (`python benchmarks/validate_abstention_set.py --corpus <01_knowledge_corpus>`; exit code 1 on failure). Current result: **0 errors, 0 warnings**.
* every gold ID exists and every evidence string occurs verbatim in a gold document;
* no answerable question contains its gold title;
* every `absent_terms` entry is truly absent from the whole corpus (word-start match);
* related IDs exist; no keyword concentrated in unanswerable questions. The "singapore" rule scores 50 % (chance) here.

**What the checks do NOT prove.** That a human would agree an "unanswerable" question is really unanswerable (e.g. V-U05 relies on the corpus mentioning a "published return window" without a length). A person must review all 52 rows.

**Review procedure.** For each row, read the related/gold document, then set `review_status` to `reviewed_accepted` or `reviewed_rejected` and add a `review_note` column. Do not edit questions in place without recording it. The validator accepts those statuses. Only `reviewed_accepted` rows should be treated as gold.
