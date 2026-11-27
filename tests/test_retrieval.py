import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import chunking as ck  # noqa: E402
from backend import retrieval as rt  # noqa: E402


def mk(doc_id, section, text, dept="IT", access="employee", title=None):
    title = title or f"Title {doc_id}"
    return ck.Chunk(chunk_id=f"{doc_id}#{section}", doc_id=doc_id, doc_ids=[doc_id], title=title,
                    section=section, heading_path=[title, section], part_index=0, n_parts=1, text=text,
                    embed_text=f"{title} | {section}\n{text}", content_hash=ck.content_hash(text),
                    char_len=len(text), source_path=f"{doc_id}.md",
                    metadata={"department": dept, "access_level": access})


class BM25Tests(unittest.TestCase):
    def test_exact_term_ranks_first(self):
        docs = [rt.tokenize(t) for t in ["backup tier restore quarterly", "annual leave days", "invoice payment terms"]]
        s = rt.BM25(docs).scores(rt.tokenize("restore backup"))
        self.assertEqual(int(np.argmax(s)), 0)
        self.assertEqual(s[1], 0.0)

    def test_unknown_terms_score_zero_and_empty_index_ok(self):
        self.assertTrue((rt.BM25([["a", "b"]]).scores(["zzz"]) == 0).all())
        self.assertEqual(len(rt.BM25([]).scores(["a"])), 0)


class RRFTests(unittest.TestCase):
    def test_fusion_prefers_items_ranked_well_in_both(self):
        # item 2 is 2nd in both lists; items 1 and 3 each lead only one list
        self.assertEqual(rt.rrf_fuse([[1, 2], [3, 2]])[0], 2)

    def test_weights_change_outcome(self):
        self.assertEqual(rt.rrf_fuse([[1, 2], [2, 1]], weights=[5, 1])[0], 1)
        self.assertEqual(rt.rrf_fuse([[1, 2], [2, 1]], weights=[1, 5])[0], 2)

    def test_k_and_weights_validated(self):
        with self.assertRaises(ValueError):
            rt.rrf_fuse([[1]], k=0)
        with self.assertRaises(ValueError):
            rt.rrf_fuse([[1], [2]], weights=[1])

    def test_deterministic_ties(self):
        self.assertEqual(rt.rrf_fuse([[5, 3]]), rt.rrf_fuse([[5, 3]]))


class IndexBasics(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            mk("IT-004", "Policy", "Tier 1 systems are backed up every four hours. Restore tests are quarterly."),
            mk("HR-001", "Policy", "Employees accrue 18 working days of annual leave per year.", dept="HR"),
            mk("FIN-005", "Policy", "Petty cash is limited to INR 10,000 per location.", dept="Finance"),
            mk("SEC-001", "Policy", "Restricted information requires explicit owner approval.", dept="Security", access="admin"),
        ]
        self.idx = rt.HybridIndex(self.chunks, rt.HashingEmbedder())

    def test_each_mode_finds_obvious_match(self):
        for mode in rt.HybridIndex.MODES:
            r = self.idx.search("how often are restore tests for backups run", mode=mode, top_k=2)
            self.assertEqual(r.results[0].chunk.doc_id, "IT-004", mode)

    def test_filters_applied_before_ranking(self):
        r = self.idx.search("restricted information owner approval", mode="bm25", top_k=4,
                            filters={"access_level": "employee"})
        self.assertNotIn("SEC-001", [x.chunk.doc_id for x in r.results])
        self.assertEqual(r.diagnostics["filtered_out"], 1)
        r2 = self.idx.search("annual leave", filters={"department": ["HR", "Finance"]}, top_k=4)
        self.assertEqual({x.chunk.doc_id for x in r2.results}, {"HR-001", "FIN-005"})

    def test_callable_filter_and_empty_results(self):
        r = self.idx.search("leave", filters=lambda c: c.doc_id == "HR-001", top_k=3)
        self.assertEqual(len(r.results), 1)
        self.assertEqual(self.idx.search("leave", filters={"department": "Nope"}).results, [])
        self.assertEqual(self.idx.search("   ").results, [])

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            self.idx.search("x", mode="fancy")
        with self.assertRaises(ValueError):
            self.idx.search("x", top_k=0)

    def test_top_k_larger_than_corpus(self):
        self.assertEqual(len(self.idx.search("leave", top_k=50).results), 4)

    def test_scores_and_diagnostics_present(self):
        r = self.idx.search("restore", top_k=2)
        self.assertIn("latency_ms", r.diagnostics)
        self.assertIsNotNone(r.results[0].dense_score)
        self.assertGreaterEqual(r.results[0].bm25_score, 0)


class DuplicatesAndDiversity(unittest.TestCase):
    def setUp(self):
        shared = "Exceptions must be documented with business reason and expiry date."
        self.chunks = [
            mk("A-1", "Policy", "Leave accrual rules for employees one", dept="HR"),
            mk("A-1", "Policy-2", "Leave accrual rules for employees two overflow detail", dept="HR"),
            mk("A-1", "Policy-3", "Leave accrual rules for employees three overflow detail", dept="HR"),
            mk("B-1", "Policy", "Leave accrual rules for contractors", dept="HR"),
            mk("C-1", "Exceptions", shared, dept="HR"),
            mk("D-1", "Exceptions", shared, dept="HR"),
            mk("E-1", "Exceptions", shared, dept="HR"),
        ]
        self.idx = rt.HybridIndex(self.chunks, rt.HashingEmbedder())

    def test_without_diversity_one_document_can_dominate(self):
        docs = [r.chunk.doc_id for r in self.idx.search("leave accrual rules employees", mode="bm25", top_k=3).results]
        self.assertEqual(docs.count("A-1"), 3)

    def test_diversity_demotes_but_reports_and_keeps_topk_full(self):
        r = self.idx.search("leave accrual rules employees", mode="bm25", top_k=3,
                            diversity=rt.DiversityConfig(max_per_doc=1, backfill=True))
        docs = [x.chunk.doc_id for x in r.results]
        self.assertEqual(len(r.results), 3)
        self.assertEqual(docs[0], "A-1")
        self.assertEqual(len(set(docs)), 3)                 # three distinct docs available -> three used
        self.assertTrue(r.diagnostics["demoted"])           # A-1's extra chunks are reported, not silent

    def test_backfill_when_not_enough_distinct_documents(self):
        small = rt.HybridIndex(self.chunks[:3], rt.HashingEmbedder())  # only A-1 exists
        r = small.search("leave accrual rules employees", mode="bm25", top_k=3,
                         diversity=rt.DiversityConfig(max_per_doc=1, backfill=True))
        self.assertEqual(len(r.results), 3)                 # nothing relevant lost
        self.assertTrue(any("backfilled" in x.note for x in r.results))
        self.assertEqual(len(r.diagnostics["backfilled"]), 2)

    def test_no_backfill_returns_fewer(self):
        small = rt.HybridIndex(self.chunks[:3], rt.HashingEmbedder())
        r = small.search("leave accrual rules employees", mode="bm25", top_k=3,
                         diversity=rt.DiversityConfig(max_per_doc=1, backfill=False))
        self.assertEqual(len(r.results), 1)

    def test_max_per_doc_two(self):
        r = self.idx.search("leave accrual rules employees", mode="bm25", top_k=3,
                            diversity=rt.DiversityConfig(max_per_doc=2))
        docs = [x.chunk.doc_id for x in r.results]
        self.assertLessEqual(docs.count("A-1"), 2)

    def test_identical_text_grouped_and_all_source_ids_kept(self):
        r = self.idx.search("exceptions documented business reason expiry", mode="bm25", top_k=2,
                            dedupe_identical=True)
        first = r.results[0]
        self.assertEqual(first.chunk.section, "Exceptions")
        sources = {first.chunk.doc_id, *first.also_matches}
        self.assertEqual(sources, {"C-1", "D-1", "E-1"})    # grouped, but every document still named
        self.assertEqual(len(r.diagnostics["identical_grouped"]), 2)

    def test_without_dedupe_identical_chunks_all_appear(self):
        r = self.idx.search("exceptions documented business reason expiry", mode="bm25", top_k=3)
        self.assertEqual({x.chunk.doc_id for x in r.results}, {"C-1", "D-1", "E-1"})


class ProxyEmbedder(unittest.TestCase):
    def test_normalised_deterministic_384(self):
        e = rt.HashingEmbedder()
        a, b = e.encode(["restore backup"]), e.encode(["restore backup"])
        self.assertEqual(a.shape, (1, 384))
        self.assertTrue(np.allclose(a, b))
        self.assertAlmostEqual(float(np.linalg.norm(a[0])), 1.0, places=5)
        self.assertEqual(float(np.linalg.norm(e.encode(["the of"])[0])), 0.0)  # all stopwords -> zero vector, no NaN


@unittest.skipUnless(os.environ.get("GATEWAY_RUN_MODEL_TESTS"), "set GATEWAY_RUN_MODEL_TESTS=1 (needs sentence-transformers + model download)")
class RealModel(unittest.TestCase):
    def test_minilm_is_384_dimensional_and_normalised(self):
        e = rt.SentenceTransformerEmbedder()
        v = e.encode(["annual leave policy"])
        self.assertEqual(v.shape, (1, 384))
        self.assertAlmostEqual(float(np.linalg.norm(v[0])), 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
