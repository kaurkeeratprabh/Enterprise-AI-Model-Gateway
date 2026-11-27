import json
import unittest
from unittest import mock

from tests.kb.helpers import KBTestCase, make_doc
from backend.chunking import ChunkingConfig
from backend.kb.errors import DocumentNotFoundError, InvalidArgumentError, StorageError


class DeleteAndRestore(KBTestCase):
    def setUp(self):
        super().setUp()
        self.kb.ingest_bytes(make_doc("HR-001"), "a.md")
        self.kb.ingest_bytes(make_doc("IT-001", "Device Use", "IT", policy="Devices only for work."), "b.md")

    def test_soft_delete_removes_chunks_vectors_and_search_view_but_keeps_history(self):
        before = self.kb.snapshot().stats["chunks"]
        r = self.kb.delete_document("HR-001", actor="admin")
        self.assertEqual(r["action"], "deleted")
        self.assertEqual(r["index"]["state"], "current")
        self.assertEqual(r["index"]["sync"]["removed"], before - self.kb.snapshot().stats["chunks"])
        self.assertEqual([d.doc_id for d in self.kb.list_documents()], ["IT-001"])
        self.assertEqual([d.lifecycle for d in self.kb.list_documents(include_deleted=True)], ["deleted", "active"])
        self.assertNotIn("HR-001", {c.doc_id for c in self.kb.snapshot().chunks})
        with self.assertRaises(DocumentNotFoundError):
            self.kb.get_chunks("HR-001")
        self.assertIn("18 working days", self.kb.get_source_text("HR-001", 1))      # audit trail retained
        self.assertEqual(self.kb.delete_document("HR-001")["action"], "unchanged")  # idempotent
        self.assertTrue(self.kb.verify()["ok"])

    def test_restore_after_delete_is_a_new_revision(self):
        self.kb.delete_document("HR-001")
        r = self.kb.ingest_bytes(make_doc("HR-001"), "a.md")
        self.assertEqual((r.action, r.revision), ("restored", 2))
        self.assertEqual(len(self.kb.get_chunks("HR-001")), r.chunk_count)
        self.assertEqual(self.kb.get_document("HR-001").lifecycle, "active")

    def test_purge_removes_everything_including_blobs(self):
        self.kb.ingest_bytes(make_doc("HR-001", version="1.1", policy="Changed."), "a.md")
        self.kb.delete_document("HR-001", purge=True)
        self.assertEqual([d.doc_id for d in self.kb.list_documents(include_deleted=True)], ["IT-001"])
        with self.assertRaises(DocumentNotFoundError):
            self.kb.get_document("HR-001")
        self.assertEqual(len(list(self.kb.store.blobs_dir.glob("*.md"))), 1)
        self.assertEqual(len([p for p in self.kb.store.chunks_dir.glob("HR-001__*")]), 0)
        self.assertTrue(self.kb.verify()["ok"])

    def test_purge_of_soft_deleted_document(self):
        self.kb.delete_document("HR-001")
        self.assertEqual(self.kb.delete_document("HR-001", purge=True)["action"], "purged")

    def test_delete_unknown(self):
        with self.assertRaises(DocumentNotFoundError):
            self.kb.delete_document("NOPE-1")

    def test_generation_increases_on_every_change(self):
        g = [self.kb.generation()]
        self.kb.delete_document("HR-001"); g.append(self.kb.generation())
        self.kb.ingest_bytes(make_doc("HR-001"), "a.md"); g.append(self.kb.generation())
        self.kb.set_access_level("HR-001", "admin"); g.append(self.kb.generation())
        self.kb.reindex_document("HR-001"); g.append(self.kb.generation())
        self.assertEqual(g, sorted(set(g)))


class Reindex(KBTestCase):
    def test_reindex_after_chunking_config_change(self):
        self.kb.ingest_bytes(make_doc("HR-001", policy="Sentence one is here. " * 40), "a.md")
        old = self.kb.get_chunks("HR-001")
        self.assertEqual(self.kb.stats()["documents_with_stale_chunking"], [])
        small = self.new_kb()
        small.config = self.cfg.with_(chunking=ChunkingConfig(max_chars=200))
        self.assertEqual(small.stats()["documents_with_stale_chunking"], ["HR-001"])
        r = small.reindex_document("HR-001")
        self.assertEqual((r.action, r.revision), ("reindexed", 1))                 # same content: no new revision
        new = small.get_chunks("HR-001")
        self.assertGreater(len(new), len(old))
        self.assertTrue(all(c.char_len <= 200 for c in new if c.section == "Policy and procedure"))
        self.assertEqual(small.stats()["documents_with_stale_chunking"], [])
        self.assertEqual(small.index_status()["state"], "current")
        self.assertTrue(small.verify()["ok"], small.verify())

    def test_reindex_unknown_or_deleted(self):
        with self.assertRaises(DocumentNotFoundError):
            self.kb.reindex_document("X-1")
        self.kb.ingest_bytes(make_doc(), "a.md")
        self.kb.delete_document("HR-001")
        with self.assertRaises(DocumentNotFoundError):
            self.kb.reindex_document("HR-001")

    def test_reindex_all_and_rebuild_index(self):
        self.kb.ingest_bytes(make_doc("HR-001"), "a.md")
        self.kb.ingest_bytes(make_doc("IT-001", "Device Use", "IT", policy="Devices."), "b.md")
        rep = self.kb.reindex_all()
        self.assertEqual(rep.counts(), {"reindexed": 2})
        out = self.kb.rebuild_index()
        self.assertEqual(out["sync"]["added"], out["chunks"])                       # force => everything recomputed
        self.assertEqual(out["state"], "current")
        out = self.kb.rebuild_index(rechunk=True)
        self.assertEqual(out["rechunk"], {"reindexed": 2})

    def test_reindex_preserves_explicit_access_level(self):
        self.kb.ingest_bytes(make_doc(), "a.md", access_level="admin")
        self.assertEqual(self.kb.reindex_document("HR-001").access_level, "admin")


class AccessChange(KBTestCase):
    def test_set_access_level_updates_chunk_metadata_without_reembedding(self):
        self.kb.ingest_bytes(make_doc(), "a.md")
        r = self.kb.set_access_level("HR-001", "admin")
        self.assertEqual((r.action, r.revision, r.access_level), ("metadata_updated", 1, "admin"))
        self.assertEqual({c.metadata["access_level"] for c in self.kb.get_chunks("HR-001")}, {"admin"})
        self.assertEqual(r.index["sync"]["added"], 0)
        self.assertEqual(self.kb.set_access_level("HR-001", "admin").action, "unchanged")
        with self.assertRaises(InvalidArgumentError):
            self.kb.set_access_level("HR-001", "root")
        with self.assertRaises(DocumentNotFoundError):
            self.kb.set_access_level("NOPE-1", "admin")


class CrashSafety(KBTestCase):
    def test_failure_before_commit_leaves_previous_state_intact(self):
        self.kb.ingest_bytes(make_doc(), "a.md")
        before = self.kb.get_document("HR-001")
        files_before = sorted(p.name for p in self.kb.store.chunks_dir.iterdir())
        with mock.patch.object(type(self.kb.store), "write_catalog", side_effect=StorageError("disk full")):
            with self.assertRaises(StorageError):
                self.kb.ingest_bytes(make_doc(version="1.1", policy="Changed."), "a.md")
        self.assertEqual(self.kb.get_document("HR-001"), before)
        self.assertEqual(sorted(p.name for p in self.kb.store.chunks_dir.iterdir()), files_before)   # new chunk file removed
        self.assertTrue(self.kb.verify()["ok"])
        self.assertFalse((self.kb.store.root / "catalog.lock").exists())                           # lock released

    def test_verify_detects_corruption_and_gc_removes_orphans(self):
        self.kb.ingest_bytes(make_doc(), "a.md")
        (self.kb.store.chunks_dir / "STRAY__abc.json").write_text("[]")
        (self.kb.store.blobs_dir / ("0" * 64 + ".md")).write_text("x")
        v = self.kb.verify()
        self.assertFalse(v["ok"])
        self.assertEqual(v["orphans"]["chunk_files"], ["STRAY__abc.json"])
        self.kb.collect_garbage()
        self.assertTrue(self.kb.verify()["ok"])
        # corrupt the live chunk file
        rec = self.kb.store.read_catalog().documents["HR-001"]
        (self.kb.store.chunks_dir / rec["chunk_file"]).write_text("{broken")
        v = self.kb.verify()
        self.assertFalse(v["ok"])
        self.assertTrue(any("HR-001" in i for i in v["issues"]))

    def test_corrupt_vector_file_is_reported_and_repaired_by_sync(self):
        self.kb.ingest_bytes(make_doc(), "a.md")
        self.kb.vectors.path.write_bytes(b"garbage")
        self.assertEqual(self.kb.index_status()["state"], "corrupt")
        self.assertEqual(self.kb.sync_index()["state"], "current")

    def test_audit_log_records_changes_without_document_text(self):
        self.kb.ingest_bytes(make_doc(), "a.md", actor="alice")
        self.kb.delete_document("HR-001", actor="bob")
        raw = self.kb.store.audit_path.read_text()
        events = [json.loads(x) for x in raw.splitlines()]
        self.assertEqual([(e["event"], e["actor"]) for e in events], [("ingest", "alice"), ("delete", "bob")])
        self.assertNotIn("18 working days", raw)


if __name__ == "__main__":
    unittest.main()
