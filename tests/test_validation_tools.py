import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from benchmarks import dataset_audit as da  # noqa: E402
from benchmarks import validate_abstention_set as vs  # noqa: E402

HEAD = ["id", "question", "answerable", "category", "gold_doc_ids", "evidence_substrings", "related_doc_ids",
        "absent_terms", "reference_behaviour", "provenance", "review_status"]


def write_corpus(d):
    (d / "x-001.md").write_text("---\ndocument_id: X-001\ntitle: Alpha Policy\n---\n# Alpha Policy\n\n## Policy\nWidgets must be inspected weekly. We define terms here.\n", encoding="utf-8")


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEAD)
        w.writeheader()
        for r in rows:
            w.writerow({**{h: "" for h in HEAD}, "provenance": "t", "review_status": "proposed_unreviewed", **r})


class ValidatorCatchesProblems(unittest.TestCase):
    def run_case(self, rows):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            write_corpus(t)
            write_csv(t / "v.csv", rows)
            return vs.validate(t, t / "v.csv")

    def test_good_rows_pass(self):
        r = self.run_case([
            {"id": "1", "question": "How often are widgets checked?", "answerable": "true", "gold_doc_ids": "X-001", "evidence_substrings": "inspected weekly"},
            {"id": "2", "question": "What is the sprocket tolerance?", "answerable": "false", "related_doc_ids": "X-001", "absent_terms": "sprocket"}])
        self.assertEqual(r["errors"], [])

    def test_missing_evidence_title_leak_and_present_absent_term_are_errors(self):
        r = self.run_case([
            {"id": "1", "question": "What does the Alpha Policy say about widgets?", "answerable": "true", "gold_doc_ids": "X-001", "evidence_substrings": "inspected weekly"},
            {"id": "2", "question": "How often?", "answerable": "true", "gold_doc_ids": "X-001", "evidence_substrings": "inspected daily"},
            {"id": "3", "question": "Is there a widget rule?", "answerable": "false", "related_doc_ids": "X-001", "absent_terms": "widgets"},
            {"id": "4", "question": "Unknown id?", "answerable": "true", "gold_doc_ids": "Z-9", "evidence_substrings": "x"}])
        text = " ".join(r["errors"])
        self.assertIn("title verbatim", text)
        self.assertIn("evidence not found", text)
        self.assertIn("IS present", text)
        self.assertIn("not in corpus", text)

    def test_word_start_matching_does_not_flag_define_for_fine(self):
        r = self.run_case([{"id": "1", "question": "What is the fine?", "answerable": "false", "related_doc_ids": "X-001", "absent_terms": "fine"}])
        self.assertEqual(r["errors"], [])      # 'define' contains 'fine' but is not a word start

    def test_lexical_cue_warning(self):
        qa = [{"id": f"a{i}", "question": f"How is item{i} checked?", "answerable": "true", "gold_doc_ids": "X-001", "evidence_substrings": "inspected weekly"} for i in range(4)]
        qu = [{"id": f"u{i}", "question": f"What is the exact limit{i} in Zedland?", "answerable": "false", "related_doc_ids": "X-001", "absent_terms": f"limit{i}"} for i in range(4)]
        r = self.run_case(qa + qu)
        self.assertTrue(r["warnings"])


class AuditHelpers(unittest.TestCase):
    def test_shortcut_detection_and_rule_accuracy(self):
        rows = [{"question": "What about alpha?", "answerable": "true"}, {"question": "What about beta in Mars?", "answerable": "false"},
                {"question": "What about gamma in Mars?", "answerable": "false"}]
        self.assertEqual(da.keyword_rule_accuracy(rows, "mars"), (1.0, 3))
        toks = [t for t, _, _ in da.shortcut_tokens(["What about alpha?"], ["What about beta in Mars?", "What about gamma in Mars?"])]
        self.assertIn("mars", toks)

    def test_audit_refuses_output_inside_originals(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "corpus").mkdir()
            r = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "dataset_audit.py"), "--corpus", str(t / "corpus"),
                                "--eval", str(t), "--out", str(t / "inside")], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("outside", r.stderr + r.stdout)


@unittest.skipUnless(os.environ.get("GATEWAY_CORPUS_DIR"), "set GATEWAY_CORPUS_DIR")
class ShippedCandidateSet(unittest.TestCase):
    def test_shipped_candidate_set_validates_against_real_corpus(self):
        res = vs.validate(os.environ["GATEWAY_CORPUS_DIR"])
        self.assertEqual(res["errors"], [])
        self.assertEqual((res["answerable"], res["unanswerable"]), (26, 26))
        self.assertEqual(res["shortcut_tokens"], [])


if __name__ == "__main__":
    unittest.main()
