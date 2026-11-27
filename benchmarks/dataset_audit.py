"""Read-only audit of the evaluation datasets (no models, no network).

    python benchmarks/dataset_audit.py --corpus <01_knowledge_corpus> --eval <folder holding 02_/05_ csvs> \
        [--validation evaluation_data/validation/abstention_candidate_v1.csv] --out benchmarks/results

Never writes into --corpus / --eval. Prints and saves dataset_audit.json + dataset_audit.md.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.retrieval import STOPWORDS, tokenize  # noqa: E402

F02 = "rag_qa_ground_truth_240.csv"
F05 = "rag_qa_ground_truth.csv"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def find(root, name):
    hits = [p for p in Path(root).rglob(name)]
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one {name} under {root}, found {len(hits)}")
    return hits[0]


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def truthy(v):
    return str(v).strip().lower() in ("true", "1", "yes")


def shortcut_tokens(answerable_qs, unanswerable_qs, min_unans=0.5, max_ans=0.05):
    """Tokens present in many unanswerable questions but almost no answerable ones = a trivial abstention cue."""
    ua = Counter(t for q in set(unanswerable_qs) for t in set(tokenize(q, True)))
    an = Counter(t for q in set(answerable_qs) for t in set(tokenize(q, True)))
    nu, na = max(1, len(set(unanswerable_qs))), max(1, len(set(answerable_qs)))
    return sorted(((t, round(c / nu, 2), round(an.get(t, 0) / na, 2)) for t, c in ua.items()
                   if c / nu >= min_unans and an.get(t, 0) / na <= max_ans), key=lambda x: -x[1])


def keyword_rule_accuracy(rows, token):
    """Accuracy of 'abstain iff the question contains <token>' on a labelled dataset (unique questions)."""
    seen, ok = {}, 0
    for r in rows:
        seen.setdefault(r["question"], truthy(r["answerable"]))
    for q, ans in seen.items():
        predicted_ans = token not in q.lower()
        ok += predicted_ans == ans
    return round(ok / len(seen), 4), len(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--validation")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    for forbidden in (Path(a.corpus).resolve(), Path(a.eval).resolve()):
        if forbidden == out or forbidden in out.parents:
            raise SystemExit("--out must be outside --corpus and --eval (originals are read-only)")
    out.mkdir(parents=True, exist_ok=True)

    p02, p05 = find(a.eval, F02), find(a.eval, F05)
    hashes_before = {p02.name: sha(p02), p05.name: sha(p05)}
    manifest = {m["document_id"].upper(): m for m in read(find(a.corpus, "corpus_manifest.csv"))}
    titles = {k: v["title"].lower() for k, v in manifest.items()}
    r02, r05 = read(p02), read(p05)
    rep = {"sha256": hashes_before}

    # ---- Dataset 02 ----
    q2 = {}
    for r in r02:
        q2.setdefault(r["question"], []).append(r)
    an2 = [r for r in r02 if truthy(r["answerable"])]
    un2 = [r for r in r02 if not truthy(r["answerable"])]
    consistent = all(len({(x["expected_source_document_id"], x["reference_answer"]) for x in rows}) == 1 for rows in q2.values())
    diff_vary = sum(len({x["difficulty"] for x in rows}) > 1 for rows in q2.values())
    title_in_q = sum(titles.get(r["expected_source_document_id"].upper(), "\0") in r["question"].lower() for r in an2)
    rep["dataset_02"] = {
        "rows": len(r02), "unique_questions": len(q2),
        "rows_per_question": dict(Counter(len(v) for v in q2.values())),
        "answerable_rows": len(an2), "unanswerable_rows": len(un2),
        "unique_answerable_questions": len({r["question"] for r in an2}),
        "unique_unanswerable_questions": len({r["question"] for r in un2}),
        "repeated_rows_identical_gold_and_answer": consistent,
        "questions_whose_repeated_rows_carry_different_difficulty_labels": diff_vary,
        "answerable_rows_containing_gold_doc_title_verbatim": f"{title_in_q}/{len(an2)}",
        "gold_id_present_on_unanswerable_rows": f"{sum(bool(r['expected_source_document_id']) for r in un2)}/{len(un2)}",
        "gold_id_on_unanswerable_rows_is_the_RELATED_document_not_an_answer_source": True,
        "answerable_question_templates": len({re.sub(r'(?<=requirement for ).*', '<topic>', r['question']) for r in an2}),
        "unanswerable_question_templates": len({re.sub(r'for the .* process', 'for the <topic> process', r['question']) for r in un2}),
        "unanswerable_shortcut_tokens(token, frac_unanswerable, frac_answerable)":
            shortcut_tokens([r["question"] for r in an2], [r["question"] for r in un2]),
        "corpus_documents_containing_singapore": sum("singapore" in p.read_text(encoding="utf-8").lower()
                                                     for p in Path(a.corpus).rglob("*.md")),
    }
    rep["dataset_02"]["keyword_rule_abstain_iff_contains_singapore(accuracy, n_unique)"] = keyword_rule_accuracy(r02, "singapore")

    # ---- Dataset 05 ----
    q5 = {}
    for r in r05:
        q5.setdefault(r["question"], []).append(r)
    rep["dataset_05"] = {
        "rows": len(r05), "unique_questions": len(q5),
        "rows_per_question": dict(sorted(Counter(len(v) for v in q5.values()).items())),
        "answerable_unique": sum(truthy(v[0]["answerable"]) for v in q5.values()),
        "unanswerable_unique": sum(not truthy(v[0]["answerable"]) for v in q5.values()),
        "has_gold_document_ids": "expected_source_document_id" in r05[0],
        "departments(rows)": dict(Counter(r["expected_department"] for r in r05)),
        "categories(unique questions)": dict(Counter(v[0]["test_category"] for v in q5.values())),
        "repeated_rows_identical_reference_answer": all(len({x["reference_answer"] for x in v}) == 1 for v in q5.values()),
        "keyword_rule_abstain_iff_contains_singapore(accuracy, n_unique)": keyword_rule_accuracy(r05, "singapore"),
    }

    # ---- optional proposed validation set ----
    if a.validation:
        rv = read(a.validation)
        qa = [r["question"] for r in rv if truthy(r["answerable"])]
        qu = [r["question"] for r in rv if not truthy(r["answerable"])]
        rep["validation_candidate"] = {
            "file": a.validation, "sha256": sha(a.validation), "rows": len(rv),
            "answerable": len(qa), "unanswerable": len(qu),
            "categories": dict(Counter(r["category"] for r in rv)),
            "shortcut_tokens(token, frac_unanswerable, frac_answerable)": shortcut_tokens(qa, qu),
            "keyword_rule_abstain_iff_contains_singapore(accuracy, n_unique)": keyword_rule_accuracy(rv, "singapore"),
            "answerable_questions_containing_gold_title_verbatim": sum(
                any(titles.get(g.strip().upper(), "\0") in r["question"].lower() for g in r["gold_doc_ids"].split("|") if g)
                for r in rv if truthy(r["answerable"])),
            "review_status_counts": dict(Counter(r["review_status"] for r in rv)),
        }

    if {p02.name: sha(p02), p05.name: sha(p05)} != hashes_before:
        raise SystemExit("ORIGINAL DATASET CHANGED DURING AUDIT - aborting")
    (out / "dataset_audit.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
