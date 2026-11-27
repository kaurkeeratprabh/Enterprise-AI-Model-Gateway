"""Mechanically validate evaluation_data/validation/abstention_candidate_v1.csv against the corpus.

    python benchmarks/validate_abstention_set.py --corpus <01_knowledge_corpus> [--csv <path>]

Exit code 1 if any hard check fails. This does NOT replace human review: it proves that evidence strings
exist, 'absent' terms are really absent, ids resolve and no trivial lexical cue separates the classes.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks.dataset_audit import shortcut_tokens, truthy  # noqa: E402
from backend import chunking as ck  # noqa: E402

DEFAULT = Path(__file__).resolve().parent.parent / "evaluation_data" / "validation" / "abstention_candidate_v1.csv"


def norm(s):
    return " ".join(s.lower().split())


def validate(corpus_dir, csv_path=DEFAULT):
    docs = {}
    for p in sorted(Path(corpus_dir).rglob("*.md")):
        text = p.read_text(encoding="utf-8")
        meta, body = ck.parse_front_matter(text)
        docs[ck.infer_doc_id(meta, p.name)] = {"title": meta.get("title", ""), "norm": norm(text)}
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    errors, warnings = [], []
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        errors.append("duplicate ids")
    if len({r["question"] for r in rows}) != len(rows):
        errors.append("duplicate questions")
    all_text = " ".join(d["norm"] for d in docs.values())
    for r in rows:
        rid, q = r["id"], r["question"]
        split = lambda s: [x.strip() for x in s.split("|") if x.strip()] if "||" not in s else [x.strip() for x in s.split("||") if x.strip()]
        if truthy(r["answerable"]):
            gold = [g.strip().upper() for g in r["gold_doc_ids"].split("|") if g.strip()]
            if not gold:
                errors.append(f"{rid}: answerable without gold_doc_ids")
            for g in gold:
                if g not in docs:
                    errors.append(f"{rid}: gold id {g} not in corpus")
            ev = [x.strip() for x in r["evidence_substrings"].split("||") if x.strip()]
            if not ev:
                errors.append(f"{rid}: answerable without evidence_substrings")
            for e in ev:
                if not any(norm(e) in docs[g]["norm"] for g in gold if g in docs):
                    errors.append(f"{rid}: evidence not found verbatim in gold docs: '{e}'")
            for g in gold:
                if g in docs and docs[g]["title"].lower() in q.lower():
                    errors.append(f"{rid}: question contains gold document title verbatim (leakage)")
        else:
            if r["gold_doc_ids"].strip():
                errors.append(f"{rid}: unanswerable must not have gold_doc_ids")
            terms = [x.strip() for x in r["absent_terms"].split("||") if x.strip()]
            if not terms:
                errors.append(f"{rid}: unanswerable without absent_terms")
            for t in terms:
                if re.search(r"\b" + re.escape(norm(t)), all_text):   # word-start match: 'fine' != 'defines'
                    errors.append(f"{rid}: 'absent' term '{t}' IS present in the corpus - label needs review")
            for rel in [x.strip().upper() for x in r["related_doc_ids"].split("|") if x.strip()]:
                if rel not in docs:
                    errors.append(f"{rid}: related id {rel} not in corpus")
        if r["review_status"] not in ("proposed_unreviewed", "reviewed_accepted", "reviewed_rejected"):
            errors.append(f"{rid}: unknown review_status")
    qa = [r["question"] for r in rows if truthy(r["answerable"])]
    qu = [r["question"] for r in rows if not truthy(r["answerable"])]
    sc = shortcut_tokens(qa, qu, min_unans=0.34, max_ans=0.05)
    if sc:
        warnings.append(f"lexical cue(s) concentrated in unanswerable questions: {sc}")
    cats = {}
    for r in rows:
        cats.setdefault((r["answerable"], r["category"]), 0)
        cats[(r["answerable"], r["category"])] += 1
    return {"rows": len(rows), "answerable": len(qa), "unanswerable": len(qu), "errors": errors,
            "warnings": warnings, "shortcut_tokens": sc, "categories": {f"{k[0]}:{k[1]}": v for k, v in sorted(cats.items())},
            "review_status": sorted({r["review_status"] for r in rows})}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--csv", default=str(DEFAULT))
    a = ap.parse_args()
    res = validate(a.corpus, a.csv)
    import json
    print(json.dumps(res, indent=2))
    sys.exit(1 if res["errors"] else 0)
