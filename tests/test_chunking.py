import ast
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import chunking as ck  # noqa: E402

CORPUS_ENV = "GATEWAY_CORPUS_DIR"  # optional: folder with the 48 corpus .md files


def load_repo_split():
    """Load split_into_chunks straight from backend/ingestion.py without importing sentence_transformers."""
    src = (ROOT / "backend" / "ingestion.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") in ("CHUNK_SIZE", "CHUNK_OVERLAP") for t in node.targets):
            exec(compile(ast.Module([node], []), "ingestion", "exec"), ns)
        if isinstance(node, ast.FunctionDef) and node.name == "split_into_chunks":
            exec(compile(ast.Module([node], []), "ingestion", "exec"), ns)
    return ns["split_into_chunks"]


DOC = """---
document_id: hr-001
department: HR
title: Annual Leave Policy
version: 1.0
status: active
---

# Annual Leave Policy

## Purpose
This document defines leave.

## Policy and procedure
Employees accrue 18 days. Leave must be requested five days ahead.

Managers approve leave based on coverage.

## Review and version history
| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-01-01 | Initial |
"""


class FrontMatterAndSections(unittest.TestCase):
    def test_front_matter_parsed(self):
        meta, body = ck.parse_front_matter(DOC)
        self.assertEqual(meta["department"], "HR")
        self.assertTrue(body.lstrip().startswith("# Annual Leave Policy"))

    def test_malformed_front_matter_is_ignored(self):
        meta, body = ck.parse_front_matter("---\nno closing marker\n# Title\ntext")
        self.assertEqual(meta, {})
        self.assertIn("no closing marker", body)

    def test_crlf_front_matter(self):
        meta, _ = ck.parse_front_matter(DOC.replace("\n", "\r\n"))
        self.assertEqual(meta.get("document_id"), "hr-001")

    def test_hash_inside_code_fence_is_not_heading(self):
        _, secs = ck.parse_sections("# T\n\n## A\n```\n# not a heading\n```\ntext\n")
        self.assertEqual([s.heading for s in secs], ["A"])

    def test_heading_path_nesting(self):
        _, secs = ck.parse_sections("# T\n\n## A\nx\n\n### A1\ny\n\n## B\nz\n")
        self.assertEqual(secs[1].path, ["T", "A", "A1"])
        self.assertEqual(secs[2].path, ["T", "B"])


class ChunkDocument(unittest.TestCase):
    def setUp(self):
        self.chunks = ck.chunk_document(DOC, "01_knowledge_corpus/hr-001_annual_leave_policy.md")

    def test_metadata_and_ids_preserved(self):
        for c in self.chunks:
            self.assertEqual(c.doc_id, "HR-001")
            self.assertEqual(c.doc_ids, ["HR-001"])
            self.assertEqual(c.metadata["department"], "HR")
            self.assertEqual(c.title, "Annual Leave Policy")
            self.assertTrue(c.chunk_id.startswith("HR-001#"))

    def test_policy_paragraphs_intact_and_one_chunk_per_section(self):
        policy = [c for c in self.chunks if c.section == "Policy and procedure"]
        self.assertEqual(len(policy), 1)
        self.assertIn("Leave must be requested five days ahead.\n\nManagers approve", policy[0].text)

    def test_contextual_header_only_in_embed_text(self):
        c = self.chunks[0]
        self.assertTrue(c.embed_text.startswith("Annual Leave Policy | Purpose\n"))
        self.assertNotIn("Annual Leave Policy |", c.text)

    def test_table_kept_whole(self):
        t = [c for c in self.chunks if c.section.startswith("Review")][0]
        self.assertIn("| 1.0 | 2026-01-01 | Initial |", t.text)
        self.assertIn("|---|---|---|", t.text)

    def test_heading_free_text_gets_single_section(self):
        cs = ck.chunk_document("Just some plain text.\n\nSecond paragraph.", "notes.txt")
        self.assertEqual(len(cs), 1)
        self.assertEqual(cs[0].section, "(document)")
        self.assertEqual(cs[0].doc_id, "notes")

    def test_empty_document_gives_no_chunks(self):
        self.assertEqual(ck.chunk_document("", "x.md"), [])
        self.assertEqual(ck.chunk_document("---\ndocument_id: A-1\n---\n", "x.md"), [])


class LongSections(unittest.TestCase):
    def test_long_section_splits_on_paragraph_boundaries(self):
        paras = [f"Paragraph {i}. " + ("word " * 40).strip() + "." for i in range(8)]
        doc = "# T\n\n## S\n" + "\n\n".join(paras) + "\n"
        cs = ck.chunk_document(doc, "a-1.md", ck.ChunkingConfig(max_chars=500))
        self.assertGreater(len(cs), 1)
        for c in cs:
            self.assertLessEqual(c.char_len, 500)
        joined = "\n\n".join(c.text for c in cs)
        for p in paras:                                   # no paragraph cut in half
            self.assertIn(p, joined)
            self.assertTrue(any(p in c.text for c in cs))

    def test_oversize_paragraph_splits_on_sentences(self):
        sentences = [f"Sentence number {i} is here." for i in range(60)]
        doc = "# T\n\n## S\n" + " ".join(sentences) + "\n"
        cs = ck.chunk_document(doc, "a-1.md", ck.ChunkingConfig(max_chars=300))
        self.assertGreater(len(cs), 1)
        for c in cs:
            self.assertLessEqual(c.char_len, 300)
            self.assertTrue(c.text.endswith("here."))      # ends on a sentence boundary
        self.assertEqual(" ".join(c.text for c in cs), " ".join(sentences))

    def test_long_table_repeats_header(self):
        rows = "\n".join(f"| {i} | 2026-01-01 | change {i} |" for i in range(60))
        doc = "# T\n\n## Hist\n| V | D | C |\n|---|---|---|\n" + rows + "\n"
        cs = ck.chunk_document(doc, "a-1.md", ck.ChunkingConfig(max_chars=400))
        self.assertGreater(len(cs), 1)
        for c in cs:
            self.assertTrue(c.text.startswith("| V | D | C |\n|---|---|---|"))


class Duplicates(unittest.TestCase):
    def _docs(self):
        common = "## Exceptions\nExceptions must be documented.\n"
        return [(f"d-00{i}.md", f"---\ndocument_id: D-00{i}\ntitle: Doc {i}\n---\n# Doc {i}\n\n## Policy\nUnique text {i}.\n\n{common}")
                for i in range(1, 4)]

    def test_flag_mode_keeps_everything_and_marks_shared(self):
        chunks, rep = ck.chunk_corpus(self._docs(), ck.ChunkingConfig(dedupe="flag"))
        self.assertEqual(len(chunks), 6)
        shared = [c for c in chunks if c.is_shared]
        self.assertEqual(len(shared), 3)
        self.assertTrue(all(c.shared_across == 3 for c in shared))
        self.assertEqual(rep["shared_unique_bodies"], 1)

    def test_collapse_mode_keeps_one_canonical_and_all_source_ids(self):
        chunks, rep = ck.chunk_corpus(self._docs(), ck.ChunkingConfig(dedupe="collapse"))
        self.assertEqual(len(chunks), 4)                    # 3 unique + 1 canonical shared
        canon = [c for c in chunks if c.is_shared]
        self.assertEqual(len(canon), 1)
        self.assertEqual(canon[0].doc_ids, ["D-001", "D-002", "D-003"])   # no source ID lost
        self.assertNotIn("Doc 1", canon[0].embed_text)      # neutral: not attributed to one document
        self.assertEqual(rep["chunks_before_dedupe"], 6)

    def test_exact_repeat_inside_one_document_removed(self):
        doc = "# T\n\n## S\nSame.\n\n## S\nSame.\n"
        self.assertEqual(len(ck.chunk_document(doc, "a-1.md")), 1)

    def test_invalid_dedupe_mode_rejected(self):
        with self.assertRaises(ValueError):
            ck.chunk_corpus(self._docs(), ck.ChunkingConfig(dedupe="bogus"))


class IntegrityMetric(unittest.TestCase):
    def test_unique_paragraph_rate_ignores_shared_boilerplate(self):
        docs = [("a-1.md", "# A\n\n## P\nUnique A text.\n\n## E\nShared text.\n"),
                ("b-1.md", "# B\n\n## P\nUnique B text.\n\n## E\nShared text.\n")]
        chunks, _ = ck.chunk_corpus(docs)
        r = ck.paragraph_integrity(docs, chunks)
        self.assertEqual((r["paragraphs"], r["unique_paragraphs"]), (4, 2))
        self.assertEqual(r["unique_intact_rate"], 1.0)
        broken = [c for c in chunks if "Unique A" not in c.text]   # drop A's unique chunk
        self.assertEqual(ck.paragraph_integrity(docs, broken)["unique_intact"], 1)


class BaselineEquivalence(unittest.TestCase):
    def test_baseline_split_matches_repository_function(self):
        repo_split = load_repo_split()
        samples = ["", "short", "word " * 1000, DOC, "a" * 1234, "x y  z\n\n" * 300]
        for s in samples:
            self.assertEqual(ck.baseline_split(s), repo_split(s))


@unittest.skipUnless(os.environ.get(CORPUS_ENV), f"set {CORPUS_ENV} to the 01_knowledge_corpus folder")
class RealCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = Path(os.environ[CORPUS_ENV])
        cls.docs = [(str(p), p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.md"))]

    def test_48_documents_and_all_ids_present(self):
        chunks, rep = ck.chunk_corpus(self.docs)
        self.assertEqual(rep["documents"], 48)
        self.assertEqual(len({c.doc_id for c in chunks}), 48)

    def test_paragraphs_fully_preserved_by_B_but_not_by_baseline(self):
        b, _ = ck.chunk_corpus(self.docs)
        a, _ = ck.baseline_chunk_corpus(self.docs)
        self.assertEqual(ck.paragraph_integrity(self.docs, b)["intact_rate"], 1.0)
        self.assertLess(ck.paragraph_integrity(self.docs, a)["intact_rate"], 0.9)
        self.assertEqual(ck.paragraph_integrity(self.docs, b)["unique_intact_rate"], 1.0)
        self.assertLess(ck.paragraph_integrity(self.docs, a)["unique_intact_rate"], 0.9)

    def test_collapse_loses_no_document_and_no_paragraph(self):
        c, rep = ck.chunk_corpus(self.docs, ck.ChunkingConfig(dedupe="collapse"))
        covered = {d for ch in c for d in ch.doc_ids}
        self.assertEqual(len(covered), 48)
        self.assertEqual(ck.paragraph_integrity(self.docs, c)["intact_rate"], 1.0)
        self.assertLess(rep["chunks"], rep["chunks_before_dedupe"])


if __name__ == "__main__":
    unittest.main()
