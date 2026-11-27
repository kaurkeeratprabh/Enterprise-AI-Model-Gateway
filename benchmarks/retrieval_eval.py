"""Retrieval evaluation: chunker A (repo baseline) vs B (section-aware), dense / BM25 / RRF, duplicate + diversity options.

    python benchmarks/retrieval_eval.py --corpus <01_knowledge_corpus> --eval <folder with the 02_/05_ csvs> \
        --out <folder OUTSIDE corpus/eval> [--embedder minilm|proxy] [--validation <candidate csv>]

* No LLM is called. No threshold is tuned. Nothing is written to --corpus / --eval.
* Dataset 02 (document-level), Dataset 05 (department-level) and the proposed validation set are
  evaluated and reported SEPARATELY and never merged.
* --embedder proxy is an offline lexical stand-in: its dense / RRF numbers are NOT MiniLM results.
  BM25 numbers do not depend on the embedder and are valid in either mode.
"""
import argparse
import csv
import hashlib
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend import chunking as ck  # noqa: E402
from backend import eval_metrics as em  # noqa: E402
from backend import retrieval as rt  # noqa: E402

F02, F05 = "rag_qa_ground_truth_240.csv", "rag_qa_ground_truth.csv"
KS = (1, 3, 5)
DEPTH = 10
MODES = ("dense", "bm25", "hybrid_rrf")
OPTIONS = {
    "plain": dict(),
    "dedupe_identical": dict(dedupe_identical=True),
    "diversity_1_backfill": dict(diversity=rt.DiversityConfig(max_per_doc=1, backfill=True)),
    "diversity_1_plus_dedupe": dict(diversity=rt.DiversityConfig(max_per_doc=1, backfill=True), dedupe_identical=True),
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def find(root, name):
    hits = list(Path(root).rglob(name))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one {name} under {root}, found {len(hits)}")
    return hits[0]


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def truthy(v):
    return str(v).strip().lower() in ("true", "1", "yes")


def unique_questions(rows, key="question"):
    seen = {}
    for r in rows:
        seen.setdefault(r[key], r)
    return list(seen.values())


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def make_embedder(kind):
    if kind == "proxy":
        return rt.HashingEmbedder()
    try:
        return rt.SentenceTransformerEmbedder()
    except ImportError as e:
        raise SystemExit("sentence-transformers is not installed here. Install it (pip install sentence-transformers) "
                         f"or rerun with --embedder proxy for a clearly-labelled offline self-test.\n{e}")


def build_variants(docs):
    out = {}
    t = time.perf_counter(); chunks, rep = ck.baseline_chunk_corpus(docs)
    out["A_baseline_500_80"] = (chunks, rep, time.perf_counter() - t, ck.paragraph_integrity(docs, chunks))
    for name, cfg in (("B_section_flag", ck.ChunkingConfig(dedupe="flag")), ("B_section_collapse", ck.ChunkingConfig(dedupe="collapse"))):
        t = time.perf_counter(); chunks, rep = ck.chunk_corpus(docs, cfg)
        out[name] = (chunks, rep, time.perf_counter() - t, ck.paragraph_integrity(docs, chunks))
    return out


def rank_of_first(chunks, gold):
    for r, c in enumerate(chunks, 1):
        if set(c.doc_ids) & gold:
            return r
    return None


def evaluate(index, questions, kind, dept_map):
    """questions: list of dict(qid, question, answerable(bool), gold(set)|None, dept(str)|None). Returns per-mode/option metrics."""
    table, per_query = {}, []
    for mode in MODES:
        for opt_name, opt in OPTIONS.items():
            acc = {f"{m}@{k}": [] for m in ("hit", "recall", "precision", "ndcg") for k in KS}
            acc.update({"mrr": [], "distinct_docs@3": [], "distinct_docs@5": [], "duplicate_chunks@3": [], "dept_hit@1": [], "dept_hit@3": [], "dept_hit@5": [], "latency_ms": []})
            for q in questions:
                t = time.perf_counter()
                resp = index.search(q["question"], mode=mode, top_k=DEPTH, **opt)
                lat = (time.perf_counter() - t) * 1000
                chunks = [r.chunk for r in resp.results]
                acc["latency_ms"].append(lat)
                acc["distinct_docs@3"].append(em.distinct_docs_at_k(chunks, 3))
                acc["distinct_docs@5"].append(em.distinct_docs_at_k(chunks, 5))
                acc["duplicate_chunks@3"].append(em.duplicate_chunks_at_k(chunks, 3))
                row = {"qid": q["qid"], "mode": mode, "option": opt_name, "answerable": q["answerable"],
                       "distinct_docs@3": acc["distinct_docs@3"][-1], "top1_doc": chunks[0].doc_ids[0] if chunks else ""}
                if q["answerable"] and q.get("gold"):
                    g = q["gold"]
                    for k in KS:
                        acc[f"hit@{k}"].append(em.hit_at_k(chunks, g, k))
                        acc[f"recall@{k}"].append(em.recall_at_k(chunks, g, k))
                        acc[f"precision@{k}"].append(em.precision_at_k(chunks, g, k))
                        acc[f"ndcg@{k}"].append(em.ndcg_at_k(chunks, g, k))
                    acc["mrr"].append(em.mrr(chunks, g))
                    row.update({"gold": "|".join(sorted(g)), "first_gold_rank": rank_of_first(chunks, g), "hit@3": em.hit_at_k(chunks, g, 3)})
                if q["answerable"] and q.get("dept"):
                    for k in KS:
                        acc[f"dept_hit@{k}"].append(em.dept_hit_at_k(chunks, q["dept"], k))
                    row["dept_hit@3"] = em.dept_hit_at_k(chunks, q["dept"], 3)
                per_query.append(row)
            table[(mode, opt_name)] = {k: (em.mean(v) if v else None) for k, v in acc.items() if k != "latency_ms"}
            table[(mode, opt_name)].update({"latency_ms_mean": em.mean(acc["latency_ms"]), "latency_ms_p95": em.percentile(acc["latency_ms"], 0.95),
                                           "n_queries": len(questions), "n_scored_answerable": len(acc["mrr"]) or len(acc["dept_hit@3"])})
    return table, per_query


def f(x, nd=3):
    return "—" if x is None or x != x else f"{x:.{nd}f}"


def md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--embedder", choices=("minilm", "proxy"), default="minilm")
    ap.add_argument("--validation", default=str(ROOT / "evaluation_data" / "validation" / "abstention_candidate_v1.csv"))
    ap.add_argument("--no-validation", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    for forbidden in (Path(a.corpus).resolve(), Path(a.eval).resolve()):
        if forbidden == out or forbidden in out.parents:
            raise SystemExit("--out must be outside --corpus and --eval")
    out.mkdir(parents=True, exist_ok=True)

    p02, p05 = find(a.eval, F02), find(a.eval, F05)
    h0 = {p02.name: sha(p02), p05.name: sha(p05)}
    docs = [(p.name, p.read_text(encoding="utf-8")) for p in sorted(Path(a.corpus).rglob("*.md"))]
    if len(docs) != 48:
        print(f"WARNING: expected 48 corpus documents, found {len(docs)}")
    dept_map = json.loads((ROOT / "benchmarks" / "dept_map.json").read_text(encoding="utf-8"))
    dept_map.pop("_comment", None)

    r02 = read(p02)
    r05 = read(p05)
    q02 = [{"qid": r["question_id"], "question": r["question"], "answerable": truthy(r["answerable"]),
            "gold": {r["expected_source_document_id"].strip().upper()} if truthy(r["answerable"]) else None}
           for r in unique_questions(r02)]
    q05 = [{"qid": r["query_id"], "question": r["question"], "answerable": truthy(r["answerable"]),
            "dept": dept_map.get(r["expected_department"], r["expected_department"])} for r in unique_questions(r05)]
    datasets = {"02": ("Dataset 02 (document-level, gold IDs; answerable questions scored)", q02),
                "05": ("Dataset 05 (department-level only; no gold document IDs)", q05)}
    if not a.no_validation and Path(a.validation).exists():
        rv = read(a.validation)
        datasets["V1"] = ("Proposed validation set V1 (document-level, UNREVIEWED candidate)",
                          [{"qid": r["id"], "question": r["question"], "answerable": truthy(r["answerable"]),
                            "gold": {g.strip().upper() for g in r["gold_doc_ids"].split("|") if g.strip()} or None} for r in rv])

    embedder = make_embedder(a.embedder)
    is_proxy = getattr(embedder, "is_proxy", False)
    variants = build_variants(docs)
    results, per_query_all, build_info = {}, [], {}
    for vname, (chunks, rep, chunk_s, integ) in variants.items():
        t = time.perf_counter()
        index = rt.HybridIndex(chunks, embedder)
        build_info[vname] = {"chunks": len(chunks), "chunk_seconds": round(chunk_s, 4), "index_seconds": round(time.perf_counter() - t, 3),
                             "encode_seconds": round(index.encode_seconds, 3), "report": rep, "paragraph_integrity": integ}
        for dkey, (_, qs) in datasets.items():
            table, pq = evaluate(index, qs, a.embedder, dept_map)
            results[(vname, dkey)] = table
            for row in pq:
                per_query_all.append({"dataset": dkey, "variant": vname, **row})

    if {p02.name: sha(p02), p05.name: sha(p05)} != h0:
        raise SystemExit("ORIGINAL DATASET CHANGED DURING EVALUATION - results discarded")

    tag = "proxy" if is_proxy else "minilm"
    meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
            "embedder": embedder.model_name, "embedder_is_offline_proxy": is_proxy, "python": platform.python_version(),
            "platform": platform.platform(), "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "original_dataset_sha256": h0, "top_depth": DEPTH, "rrf_k": 60, "ks": list(KS),
            "validation_sha256": sha(a.validation) if "V1" in datasets else None}
    (out / f"retrieval_eval_{tag}.json").write_text(json.dumps({"meta": meta, "build": build_info,
        "results": {f"{v}|{d}": {f"{m}|{o}": vals for (m, o), vals in t.items()} for (v, d), t in results.items()}}, indent=2, default=str), encoding="utf-8")
    with open(out / f"per_query_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        keys = sorted({k for r in per_query_all for k in r}, key=lambda k: (k not in ("dataset", "variant", "qid", "mode", "option"), k))
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(per_query_all)

    L = [f"# Retrieval evaluation ({tag})", ""]
    if is_proxy:
        L += ["> **PROXY RUN — NOT A MiniLM RESULT.** The dense and hybrid_rrf columns below use an offline hashed bag-of-words stand-in "
              "(`HashingEmbedder`) because `sentence-transformers` was unavailable. Only the **bm25** rows and the chunking statistics are "
              "independent of the embedder. Re-run with `--embedder minilm` on the target machine for real dense/RRF numbers.", ""]
    L += [f"* embedder: `{meta['embedder']}` | git `{meta['git_commit']}` | {meta['timestamp_utc']} | Python {meta['python']} | peak RSS {meta['peak_rss_mb']} MB",
          f"* original dataset SHA-256 (verified unchanged after run): `{h0[F02][:16]}…` (02), `{h0[F05][:16]}…` (05)",
          f"* retrieval depth {DEPTH} chunks, RRF k=60, no thresholds, no LLM. Datasets are reported separately and never merged.", ""]
    L += ["## 1. Chunking (embedder-independent)", ""]
    L += [md_table(["variant", "chunks", "mean chars", "max chars", "shared-text chunks", "all paragraphs intact", "document-specific paragraphs intact", "docs fully intact", "chunking s"],
        [[v, b["chunks"], b["report"]["mean_chars"], b["report"]["max_chars_seen"], b["report"]["shared_chunks_flagged"],
          f'{b["paragraph_integrity"]["intact"]}/{b["paragraph_integrity"]["paragraphs"]} ({b["paragraph_integrity"]["intact_rate"]:.1%})',
          f'{b["paragraph_integrity"]["unique_intact"]}/{b["paragraph_integrity"]["unique_paragraphs"]} ({b["paragraph_integrity"]["unique_intact_rate"]:.1%})',
          f'{b["paragraph_integrity"]["documents_fully_intact"]}/{b["paragraph_integrity"]["documents"]}', b["chunk_seconds"]] for v, b in build_info.items()]), ""]
    L += [f"Index build (chunk encoding) seconds: " + ", ".join(f"{v}={b['encode_seconds']}" for v, b in build_info.items()), ""]
    for dkey, (title, qs) in datasets.items():
        L += [f"## {'2' if dkey=='02' else '3' if dkey=='05' else '4'}. {title}", "",
              f"{len(qs)} unique questions ({sum(q['answerable'] for q in qs)} answerable)."]
        if dkey == "02":
            L += ["Gold ID = `expected_source_document_id`. **Every answerable question contains its gold document's title verbatim, so these scores are an upper bound, not a general-ability estimate.**", ""]
        if dkey == "05":
            L += ["Only department-level hit rate is defined. No document-level metric is computed or implied. 13 of the 14 unique questions are answerable.", ""]
        if dkey == "V1":
            L += ["Candidate questions authored by the assistant; review_status = proposed_unreviewed. Answerable questions never contain the gold title. Not a gold set.", ""]
        for mode in MODES:
            hdr = ["variant", "option"] + (["dept@1", "dept@3", "dept@5"] if dkey == "05" else ["R@1", "R@3", "R@5", "MRR", "nDCG@5"]) + ["distinct@3", "dup@3", "lat ms (mean/p95)"]
            rows = []
            for v in variants:
                for o in OPTIONS:
                    r = results[(v, dkey)][(mode, o)]
                    mid = [f(r["dept_hit@1"]), f(r["dept_hit@3"]), f(r["dept_hit@5"])] if dkey == "05" else [f(r["recall@1"]), f(r["recall@3"]), f(r["recall@5"]), f(r["mrr"]), f(r["ndcg@5"])]
                    rows.append([v, o] + mid + [f(r["distinct_docs@3"], 2), f(r["duplicate_chunks@3"], 2), f'{r["latency_ms_mean"]:.2f} / {r["latency_ms_p95"]:.2f}'])
            tag_mode = mode + (" (PROXY embedder)" if is_proxy and mode != "bm25" else "")
            L += [f"### {mode}" + (" — PROXY embedder, not MiniLM" if is_proxy and mode != "bm25" else ""), "", md_table(hdr, rows), ""]
    L += ["## Notes", "",
          "* `plain` = existing behaviour (top-k chunks, no post-processing). `dedupe_identical` groups identical-text chunks and lists every source document. "
          "`diversity_1_backfill` allows one chunk per document in the top-k and refills empty slots from demoted chunks.",
          "* Recall/nDCG use document-level relevance over the top-K *chunks* (see `backend/eval_metrics.py`). `distinct@3` and `dup@3` are averaged over ALL unique questions of the dataset, answerable or not.",
          "* No abstention metric is reported here: thresholds are not tuned and no LLM is involved (Phase 0 prep scope)."]
    (out / f"retrieval_eval_{tag}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
