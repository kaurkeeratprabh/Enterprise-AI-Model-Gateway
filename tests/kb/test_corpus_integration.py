"""Integration test on the REAL 48-document corpus. Set GATEWAY_CORPUS_DIR to the 01_knowledge_corpus folder.

Uses the offline hashing proxy embedder, so retrieval assertions use BM25 only (embedder independent).
"""
import hashlib
import os
import unittest
from pathlib import Path

from tests.kb.helpers import KBTestCase
from backend import retrieval as rt
from backend.chunking import ChunkingConfig
from backend.kb import KBConfig, KnowledgeBase
from backend.kb.interfaces import role_filters

CORPUS = os.environ.get("GATEWAY_CORPUS_DIR")


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


@unittest.skipUnless(CORPUS, "set GATEWAY_CORPUS_DIR to the 01_knowledge_corpus folder")
class RealCorpus(KBTestCase):
    def setUp(self):
        super().setUp()
        self.corpus = Path(CORPUS)
        self.before = tree_hash(self.corpus)
        self.addCleanup(lambda: self.assertEqual(tree_hash(self.corpus), self.before, "corpus was modified!"))

    def test_ingests_all_48_documents_with_phase0_chunk_counts(self):
        rep = self.kb.ingest_directory(self.corpus)
        self.assertEqual(rep.counts(), {"added": 48})
        self.assertEqual(rep.notes, [])                                  # manifest and front matter agree
        self.assertTrue(all(not i.warnings for i in rep.items))
        self.assertEqual(self.kb.stats()["chunks"], 288)                 # Phase 0 report: B-flag = 288 chunks
        self.assertEqual(self.kb.snapshot("collapse", require_vectors=False).stats["chunks"], 100)   # B-collapse = 100
        self.assertEqual(self.kb.index_status()["state"], "current")
        self.assertTrue(self.kb.verify()["ok"])
        ids = [d.doc_id for d in self.kb.list_documents()]
        self.assertEqual(len(ids), 48)
        self.assertIn("HR-001", ids)
        self.assertEqual({d.access_level for d in self.kb.list_documents()}, {"employee"})      # all 'Internal'

    def test_metadata_matches_manifest_and_front_matter(self):
        self.kb.ingest_directory(self.corpus)
        d = self.kb.get_document("HR-001")
        self.assertEqual((d.title, d.department, d.version, d.status, d.classification, d.effective_date),
                         ("Annual Leave Policy", "HR", "1.0", "active", "Internal", "2026-01-01"))
        self.assertEqual(self.kb.get_front_matter("HR-001")["owner"], "HR Operations")

    def test_idempotent_and_stable_ids(self):
        self.kb.ingest_directory(self.corpus)
        ids1 = [c.chunk_id for d in self.kb.list_documents() for c in self.kb.get_chunks(d.doc_id)]
        gen = self.kb.generation()
        rep = self.kb.ingest_directory(self.corpus)
        self.assertEqual(rep.counts(), {"unchanged": 48})
        self.assertEqual(self.kb.generation(), gen)
        other = KnowledgeBase(KBConfig(data_dir=self.tmp / "second", embedder="hashing"), embedder=rt.HashingEmbedder())
        other.ingest_directory(self.corpus)
        self.assertEqual(ids1, [c.chunk_id for d in other.list_documents() for c in other.get_chunks(d.doc_id)])
        self.assertEqual(len(ids1), len(set(ids1)))

    def test_delete_then_reingest_restores_same_chunks(self):
        self.kb.ingest_directory(self.corpus)
        before = [c.chunk_id for c in self.kb.get_chunks("IT-003")]
        self.kb.delete_document("IT-003")
        self.assertEqual(self.kb.stats()["documents_active"], 47)
        self.assertEqual(self.kb.snapshot().stats["documents"], 47)
        self.kb.ingest_file(next(self.corpus.glob("it-003_*.md")))
        self.assertEqual([c.chunk_id for c in self.kb.get_chunks("IT-003")], before)
        self.assertEqual(self.kb.get_document("IT-003").revision, 2)

    def test_snapshot_feeds_hybrid_index_and_finds_the_right_document(self):
        self.kb.ingest_directory(self.corpus)
        snap = self.kb.snapshot()
        idx = rt.HybridIndex(snap.chunks, snap.embedder(fallback=rt.HashingEmbedder()))
        cases = {"annual leave accrue working days per calendar year": "HR-001",
                 "refund eligibility rules": "CS-002",
                 "multi-factor authentication standard": "SEC-002"}
        for q, want in cases.items():
            top = idx.search(q, mode="bm25", top_k=5, filters=role_filters("employee"))
            self.assertIn(want, [r.chunk.doc_id for r in top.results], q)

    def test_collapse_mode_keeps_all_48_owners_on_shared_chunks(self):
        kb = KnowledgeBase(self.cfg.with_(chunking=ChunkingConfig(dedupe="collapse")), embedder=rt.HashingEmbedder())
        kb.ingest_directory(self.corpus)
        snap = kb.snapshot()
        self.assertEqual(len(snap.chunks), 100)
        shared = [c for c in snap.chunks if c.doc_id == "(shared)"]
        self.assertEqual(len(shared), 4)
        self.assertTrue(all(len(c.doc_ids) == 48 for c in shared))
        self.assertEqual(snap.matrix.shape, (100, 384))

    def test_admin_only_override_hides_document_from_employee_filters(self):
        self.kb.ingest_directory(self.corpus)
        self.kb.set_access_level("SEC-006", "admin")
        snap = self.kb.snapshot()
        idx = rt.HybridIndex(snap.chunks, snap.embedder(fallback=rt.HashingEmbedder()))
        q = "password and secret management"
        emp = {r.chunk.doc_id for r in idx.search(q, mode="bm25", top_k=10, filters=role_filters("employee")).results}
        adm = {r.chunk.doc_id for r in idx.search(q, mode="bm25", top_k=10, filters=role_filters("admin")).results}
        self.assertNotIn("SEC-006", emp)
        self.assertIn("SEC-006", adm)


if __name__ == "__main__":
    unittest.main()
