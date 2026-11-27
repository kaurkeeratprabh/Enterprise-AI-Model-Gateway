import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import eval_metrics as em  # noqa: E402


def ch(doc, h=None, dept="IT"):
    return NS(doc_ids=[doc], content_hash=h or f"h-{doc}", metadata={"department": dept})


class Metrics(unittest.TestCase):
    def test_hit_recall_precision(self):
        r = [ch("A"), ch("B"), ch("C")]
        self.assertEqual(em.hit_at_k(r, {"C"}, 2), 0.0)
        self.assertEqual(em.hit_at_k(r, {"C"}, 3), 1.0)
        self.assertEqual(em.recall_at_k(r, {"A", "C", "Z"}, 3), 2 / 3)
        self.assertEqual(em.precision_at_k(r, {"A", "C"}, 3), 2 / 3)

    def test_mrr(self):
        self.assertEqual(em.mrr([ch("A"), ch("B")], {"B"}), 0.5)
        self.assertEqual(em.mrr([ch("A")], {"Z"}), 0.0)

    def test_ndcg_hand_computed(self):
        # gold {B}; found at rank 2 -> dcg = 1/log2(3); ideal = 1/log2(2) = 1
        self.assertAlmostEqual(em.ndcg_at_k([ch("A"), ch("B")], {"B"}, 5), 1 / math.log2(3))
        self.assertEqual(em.ndcg_at_k([ch("B")], {"B"}, 5), 1.0)
        self.assertEqual(em.ndcg_at_k([ch("A")], {"B"}, 5), 0.0)

    def test_ndcg_repeat_chunks_of_same_doc_do_not_double_count(self):
        self.assertEqual(em.ndcg_at_k([ch("B", "x"), ch("B", "y")], {"B"}, 5), 1.0)

    def test_multi_doc_chunk_counts_for_every_owner(self):
        shared = NS(doc_ids=["A", "B"], content_hash="s", metadata={})
        self.assertEqual(em.recall_at_k([shared], {"A", "B"}, 1), 1.0)
        self.assertEqual(em.ndcg_at_k([shared], {"A", "B"}, 1), 1.0)

    def test_diversity_and_duplicates(self):
        r = [ch("A", "1"), ch("A", "2"), ch("B", "3"), ch("C", "3")]
        self.assertEqual(em.distinct_docs_at_k(r, 3), 2)
        self.assertEqual(em.distinct_docs_at_k(r, 4), 3)
        self.assertEqual(em.duplicate_chunks_at_k(r, 4), 1)
        self.assertEqual(em.duplicate_chunks_at_k(r, 3), 0)

    def test_dept_hit(self):
        r = [ch("A", dept="HR"), ch("B", dept="IT")]
        self.assertEqual(em.dept_hit_at_k(r, "IT", 1), 0.0)
        self.assertEqual(em.dept_hit_at_k(r, "IT", 2), 1.0)

    def test_empty_gold_rejected_and_stats(self):
        with self.assertRaises(ValueError):
            em.recall_at_k([], set(), 3)
        self.assertTrue(math.isnan(em.mean([])))
        self.assertEqual(em.percentile([1, 2, 3, 4, 5], 0.5), 3)
        self.assertEqual(em.percentile([1, 2], 0.95), 1.95)


if __name__ == "__main__":
    unittest.main()
