"""Snapshot views (flag / collapse), access partitioning, and the pinned Phase 2 contract."""
import dataclasses
import inspect
import unittest

import numpy as np

from tests.kb.helpers import KBTestCase, make_doc
from backend import retrieval as rt
from backend.chunking import Chunk
from backend.kb import interfaces as I
from backend.kb.errors import IndexUnavailableError
from backend.kb.pipeline import KnowledgeBase


class Views(KBTestCase):
    def setUp(self):
        super().setUp()
        self.kb.ingest_bytes(make_doc("HR-001", "Annual Leave Policy", "HR", policy="Employees accrue 18 days of annual leave."), "a.md")
        self.kb.ingest_bytes(make_doc("IT-001", "Device Use", "IT", policy="Laptops are for business use."), "b.md")
        self.kb.ingest_bytes(make_doc("FIN-001", "Budget Rules", "Finance", classification="Confidential", policy="Budgets need CFO sign-off."), "c.md")

    def test_flag_view_keeps_every_chunk_and_marks_shared(self):
        s = self.kb.snapshot("flag")
        per_doc = {d: sum(1 for c in s.chunks if c.doc_id == d) for d in ("HR-001", "IT-001", "FIN-001")}
        self.assertEqual(len(s.chunks), sum(per_doc.values()))
        shared = [c for c in s.chunks if c.is_shared]
        self.assertTrue(shared)
        # shared counts are computed inside an access tier: employee docs share with 1 other, the admin doc with none
        self.assertTrue(all(c.shared_across == 2 for c in shared if c.metadata["access_level"] == "employee"))
        self.assertFalse([c for c in s.chunks if c.metadata["access_level"] == "admin" and c.is_shared])

    def test_collapse_never_merges_across_access_levels(self):
        s = self.kb.snapshot("collapse", require_vectors=False)
        for c in s.chunks:
            if c.doc_id == "(shared)":
                self.assertNotIn("FIN-001", c.doc_ids)                # admin-only document is never exposed via a shared chunk
                self.assertEqual(sorted(c.doc_ids), ["HR-001", "IT-001"])
                self.assertEqual(c.metadata["access_level"], "employee")
                self.assertNotIn("department", c.metadata)            # differs between owners -> dropped, not guessed
                self.assertEqual(c.metadata["status"], "active")      # same for all owners -> kept
        self.assertEqual(sum(c.doc_id == "(shared)" for c in s.chunks), 4)
        self.assertTrue(any(c.doc_id == "FIN-001" and c.section == "Responsibilities" for c in s.chunks))

    def test_collapse_loses_no_document_id(self):
        flag_docs = {c.doc_id for c in self.kb.snapshot("flag").chunks}
        coll = self.kb.snapshot("collapse", require_vectors=False)
        seen = {d for c in coll.chunks for d in c.doc_ids}
        self.assertEqual(seen, flag_docs)

    def test_status_partition_collapsed_chunk_never_inherits_other_documents_status(self):
        self.kb.ingest_bytes(make_doc("HR-002", "Old Policy", "HR", status="superseded", policy="Old."), "d.md")
        for c in self.kb.snapshot("collapse", require_vectors=False).chunks:
            if c.doc_id == "(shared)" and "HR-002" in c.doc_ids:
                self.assertEqual(c.metadata["status"], "superseded")
        owners_active = [c for c in self.kb.snapshot("collapse", require_vectors=False).chunks if c.doc_id == "(shared)" and c.metadata.get("status") == "active"]
        self.assertTrue(owners_active)
        self.assertTrue(all("HR-002" not in c.doc_ids for c in owners_active))

    def test_matrix_rows_align_with_chunks_in_both_modes(self):
        emb = rt.HashingEmbedder()
        for mode in ("flag", "collapse"):
            self.kb.config = self.cfg.with_(chunking=type(self.cfg.chunking)(dedupe=mode))
            self.kb.sync_index()
            s = self.kb.snapshot()
            self.assertEqual(s.matrix.shape, (len(s.chunks), 384))
            np.testing.assert_allclose(s.matrix, emb.encode([c.embed_text for c in s.chunks]), atol=1e-6)

    def test_snapshot_fingerprint_changes_only_when_content_changes(self):
        f1 = self.kb.snapshot().fingerprint
        self.kb.ingest_bytes(make_doc("HR-001", "Annual Leave Policy", "HR", policy="Employees accrue 18 days of annual leave."), "a.md")
        self.assertEqual(self.kb.snapshot().fingerprint, f1)                       # unchanged ingest
        self.kb.set_access_level("IT-001", "employee")                              # no-op
        self.assertEqual(self.kb.snapshot().fingerprint, f1)
        self.kb.ingest_bytes(make_doc("HR-001", "Annual Leave Policy", "HR", version="1.1", policy="Employees accrue 20 days."), "a.md")
        self.assertNotEqual(self.kb.snapshot().fingerprint, f1)

    def test_snapshot_requires_vectors_unless_told_otherwise(self):
        self.kb.ingest_bytes(make_doc("HR-005", "Extra", "HR", policy="Extra."), "e.md", sync_index=False)
        with self.assertRaises(IndexUnavailableError):
            self.kb.snapshot()
        s = self.kb.snapshot(require_vectors=False)
        self.assertIsNone(s.matrix)
        self.assertTrue(len(s.chunks) > 0)
        with self.assertRaises(IndexUnavailableError):
            s.embedder()


class Phase2Consumption(KBTestCase):
    """Proves the contract is sufficient to build the existing HybridIndex with role filtering, without re-embedding."""

    def setUp(self):
        super().setUp()
        self.kb.ingest_bytes(make_doc("HR-001", "Annual Leave Policy", "HR", policy="Employees accrue eighteen days of annual leave."), "a.md")
        self.kb.ingest_bytes(make_doc("FIN-001", "Executive Bonus Plan", "Finance", classification="Confidential",
                                      policy="Executive bonus payouts require board approval."), "c.md")

    def _index(self, snap):
        class Counting(rt.HashingEmbedder):
            calls = []

            def encode(s, texts):
                Counting.calls.append(list(texts))
                return super().encode(texts)
        fb = Counting()
        return rt.HybridIndex(snap.chunks, snap.embedder(fallback=fb)), Counting

    def test_hybrid_index_builds_from_snapshot_without_reembedding_corpus(self):
        snap = self.kb.snapshot()
        idx, Counting = self._index(snap)
        self.assertEqual(Counting.calls, [])                                   # chunk texts served from persisted vectors
        resp = idx.search("annual leave days", mode="hybrid_rrf", top_k=3)
        self.assertEqual(Counting.calls, [["annual leave days"]])               # only the query reaches the real embedder
        self.assertEqual(resp.results[0].chunk.doc_id, "HR-001")

    def test_role_filter_is_applied_before_ranking(self):
        idx, _ = self._index(self.kb.snapshot())
        q = "executive bonus payouts board approval"
        emp = idx.search(q, mode="bm25", top_k=10, filters=I.role_filters("employee"))
        adm = idx.search(q, mode="bm25", top_k=10, filters=I.role_filters("admin"))
        self.assertNotIn("FIN-001", {r.chunk.doc_id for r in emp.results})
        self.assertGreater(emp.diagnostics["filtered_out"], 0)
        self.assertEqual(adm.results[0].chunk.doc_id, "FIN-001")
        self.assertEqual(I.role_filters(None), {"access_level": ["employee"]})
        self.assertEqual(I.role_filters("???"), {"access_level": ["employee"]})
        self.assertEqual(I.role_filters("admin"), {"access_level": ["employee", "admin"]})

    def test_status_and_department_filters_work_on_persisted_metadata(self):
        idx, _ = self._index(self.kb.snapshot())
        r = idx.search("leave", mode="bm25", top_k=10, filters={"department": "HR", "status": "active"})
        self.assertTrue(r.results and all(x.chunk.metadata["department"] == "HR" for x in r.results))

    def test_collapse_snapshot_also_builds(self):
        self.kb.config = self.cfg.with_(chunking=type(self.cfg.chunking)(dedupe="collapse"))
        self.kb.sync_index()
        idx, _ = self._index(self.kb.snapshot())
        self.assertTrue(idx.search("annual leave", mode="hybrid_rrf", top_k=3).results)


class Contract(unittest.TestCase):
    """Pins names, signatures and field sets Phase 2 depends on. Changing any of them must be a deliberate decision."""

    EXPECTED = {
        "generation": [],
        "snapshot": [("dedupe", None), ("require_vectors", True)],
        "list_documents": [("include_deleted", False), ("role", None)],
        "get_document": [("doc_id", inspect.Parameter.empty)],
        "get_chunks": [("doc_id", inspect.Parameter.empty)],
        "get_chunk": [("chunk_id", inspect.Parameter.empty), ("dedupe", None)],
        "index_status": [],
    }

    @staticmethod
    def _params(fn):
        return [(p.name, p.default) for p in list(inspect.signature(fn).parameters.values())[1:]]

    def test_reader_protocol_methods_and_signatures(self):
        got = {n: self._params(f) for n, f in inspect.getmembers(I.KnowledgeBaseReader, inspect.isfunction) if not n.startswith("_")}
        self.assertEqual(got, self.EXPECTED)

    def test_knowledge_base_implements_the_protocol_with_identical_parameters(self):
        for name, expected in self.EXPECTED.items():
            self.assertEqual(self._params(getattr(KnowledgeBase, name)), expected, name)

    def test_field_sets(self):
        def f(c): return [x.name for x in dataclasses.fields(c)]
        self.assertEqual(f(I.IndexSnapshot), ["generation", "dedupe", "chunks", "matrix", "embedder_model", "dim", "fingerprint", "stats"])
        self.assertEqual(f(I.DocumentInfo), ["doc_id", "title", "lifecycle", "revision", "content_hash", "version", "status", "department",
                                             "classification", "effective_date", "access_level", "access_level_source", "source_path",
                                             "size_bytes", "chunk_count", "chunking_fingerprint", "created_at", "updated_at",
                                             "deleted_at", "warnings"])
        self.assertEqual(f(I.IngestResult), ["doc_id", "action", "revision", "content_hash", "access_level", "chunk_count", "chunks_added",
                                             "chunks_removed", "chunks_unchanged", "warnings", "operation_id", "source_path", "index"])
        self.assertEqual(f(Chunk)[:8], ["chunk_id", "doc_id", "doc_ids", "title", "section", "heading_path", "part_index", "n_parts"])

    def test_runtime_instance_check(self):
        import tempfile
        from backend.kb import KBConfig
        with tempfile.TemporaryDirectory() as d:
            kb = KnowledgeBase(KBConfig(data_dir=d, embedder="none"))
            self.assertIsInstance(kb, I.KnowledgeBaseReader)

    def test_index_status_keys(self):
        import tempfile
        from backend.kb import KBConfig
        with tempfile.TemporaryDirectory() as d:
            st = KnowledgeBase(KBConfig(data_dir=d, embedder="none")).index_status()
        self.assertEqual(set(st), {"state", "generation", "dedupe", "chunks", "vectors_missing", "vectors_orphaned", "vector_model",
                                   "vector_dim", "built_at", "embedder_configured", "embedder_error", "error"})
        self.assertEqual(st["state"], "empty")

    def test_roles(self):
        self.assertEqual(I.allowed_access_levels("admin"), ["employee", "admin"])
        self.assertEqual(I.allowed_access_levels("employee"), ["employee"])
        self.assertEqual(I.allowed_access_levels("anything"), ["employee"])


if __name__ == "__main__":
    unittest.main()
