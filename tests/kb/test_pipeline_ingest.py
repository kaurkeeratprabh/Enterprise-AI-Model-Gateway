import json
import threading
import unittest

from tests.kb.helpers import KBTestCase, make_doc
from backend.kb.errors import (DocumentIdConflictError, DuplicateContentError, InvalidArgumentError,
                               ParseError, PathNotAllowedError, UnsupportedFormatError)


class IngestSingle(KBTestCase):
    def test_add_persists_document_chunks_and_index(self):
        r = self.kb.ingest_bytes(make_doc(), "hr-001_annual_leave_policy.md", actor="alice")
        self.assertEqual((r.doc_id, r.action, r.revision, r.access_level), ("HR-001", "added", 1, "employee"))
        self.assertEqual(r.chunks_added, r.chunk_count)
        self.assertGreaterEqual(r.chunk_count, 5)
        self.assertEqual(r.index["state"], "current")
        chunks = self.kb.get_chunks("HR-001")
        self.assertEqual(len(chunks), r.chunk_count)
        self.assertTrue(all(c.chunk_id.startswith("HR-001#") and c.doc_id == "HR-001" for c in chunks))
        self.assertEqual(chunks[0].metadata["department"], "HR")
        self.assertEqual(chunks[0].metadata["access_level"], "employee")
        self.assertEqual(chunks[0].metadata["doc_revision"], "1")
        self.assertEqual(self.kb.get_document("HR-001").title, "Annual Leave Policy")

    def test_survives_restart(self):
        self.kb.ingest_bytes(make_doc(), "a.md")
        kb2 = self.new_kb()
        self.assertEqual([d.doc_id for d in kb2.list_documents()], ["HR-001"])
        self.assertEqual(kb2.index_status()["state"], "current")
        self.assertEqual(kb2.snapshot().stats["documents"], 1)

    def test_ids_are_deterministic_across_independent_stores(self):
        self.kb.ingest_bytes(make_doc(), "a.md")
        other = self.tmp / "other"
        from backend.kb import KBConfig, KnowledgeBase
        from backend.retrieval import HashingEmbedder
        kb2 = KnowledgeBase(KBConfig(data_dir=other, embedder="hashing"), embedder=HashingEmbedder())
        kb2.ingest_bytes(make_doc(eol="\r\n"), "different_name.md")        # CRLF + other file name
        self.assertEqual([c.chunk_id for c in self.kb.get_chunks("HR-001")], [c.chunk_id for c in kb2.get_chunks("HR-001")])
        self.assertEqual(self.kb.get_document("HR-001").content_hash, kb2.get_document("HR-001").content_hash)

    def test_reingest_identical_is_unchanged_and_writes_nothing(self):
        self.kb.ingest_bytes(make_doc(), "a.md")
        gen = self.kb.generation()
        r = self.kb.ingest_bytes(make_doc(eol="\r\n"), "a.md")          # same text, different line endings
        self.assertEqual((r.action, r.revision), ("unchanged", 1))
        self.assertEqual(self.kb.generation(), gen)

    def test_update_creates_new_revision_and_keeps_history(self):
        self.kb.ingest_bytes(make_doc(), "a.md")
        r = self.kb.ingest_bytes(make_doc(version="1.1", policy="Full-time employees accrue 20 working days of annual leave."), "a.md")
        self.assertEqual((r.action, r.revision), ("updated", 2))
        self.assertGreaterEqual(r.chunks_added, 1)
        self.assertGreaterEqual(r.chunks_unchanged, 3)                 # the shared sections did not change
        revs = self.kb.get_revisions("HR-001")
        self.assertEqual([x["revision"] for x in revs], [1, 2])
        self.assertIn("18 working days", self.kb.get_source_text("HR-001", 1))
        self.assertIn("20 working days", self.kb.get_source_text("HR-001"))
        self.assertTrue(any("20 working days" in c.text for c in self.kb.get_chunks("HR-001")))
        self.assertFalse(any("18 working days" in c.text for c in self.kb.get_chunks("HR-001")))

    def test_update_warns_when_version_not_bumped(self):
        self.kb.ingest_bytes(make_doc(), "a.md")
        r = self.kb.ingest_bytes(make_doc(policy="Changed text."), "a.md")
        self.assertTrue(any("version is still '1.0'" in w for w in r.warnings))
        r = self.kb.ingest_bytes(make_doc(version="0.9", policy="Changed again."), "a.md")
        self.assertTrue(any("went backwards" in w for w in r.warnings))

    def test_update_embeds_only_new_chunks(self):
        counting = []

        class Counting(type(self.kb._embedder)):
            def encode(s, texts):
                counting.extend(texts)
                return super().encode(texts)
        self.kb._embedder = Counting()
        self.kb.ingest_bytes(make_doc(), "a.md")
        counting.clear()
        self.kb.ingest_bytes(make_doc(version="1.1", policy="Different policy sentence."), "a.md")
        self.assertEqual(len(counting), 1)                              # only the changed policy chunk, not the whole document

    def test_duplicate_body_under_new_id_is_rejected_then_allowed(self):
        self.kb.ingest_bytes(make_doc("HR-001"), "a.md")
        with self.assertRaises(DuplicateContentError) as cm:
            self.kb.ingest_bytes(make_doc("HR-009"), "b.md")
        self.assertEqual(cm.exception.details["existing_doc_id"], "HR-001")
        self.assertEqual([d.doc_id for d in self.kb.list_documents()], ["HR-001"])
        r = self.kb.ingest_bytes(make_doc("HR-009"), "b.md", allow_duplicate_content=True)
        self.assertEqual(r.action, "added")

    def test_deleted_doc_does_not_block_duplicate_check(self):
        self.kb.ingest_bytes(make_doc("HR-001"), "a.md")
        self.kb.delete_document("HR-001")
        self.assertEqual(self.kb.ingest_bytes(make_doc("HR-009"), "b.md").action, "added")

    def test_case_only_id_collision_rejected(self):
        # IDs inferred from a file stem (no front matter, no <letters>-<digits> prefix) are not upper-cased by the chunker
        self.kb.ingest_bytes(make_doc(front=False), "employee_handbook.md")
        with self.assertRaises(DocumentIdConflictError):
            self.kb.ingest_bytes(make_doc(front=False, policy="Other text."), "Employee_Handbook.md")
        self.assertEqual([d.doc_id for d in self.kb.list_documents()], ["employee_handbook"])

    def test_invalid_inputs_raise_typed_errors_and_store_nothing(self):
        for data, name, exc in [(b"", "a.md", ParseError), (b"\xff\xfe", "a.md", ParseError),
                                (make_doc(), "a.docx", UnsupportedFormatError)]:
            with self.assertRaises(exc):
                self.kb.ingest_bytes(data, name)
        with self.assertRaises(InvalidArgumentError):
            self.kb.ingest_bytes(make_doc(), "a.md", access_level="root")
        self.assertEqual(self.kb.list_documents(include_deleted=True), [])
        self.assertEqual(self.kb.generation(), 0)

    def test_failed_ingest_is_audited_without_content(self):
        with self.assertRaises(ParseError):
            self.kb.ingest_bytes(b"", "a.md", actor="mallory")
        ev = self.kb.audit_log()[-1]
        self.assertEqual((ev["outcome"], ev["actor"], ev["error_code"]), ("failed", "mallory", "parse_error"))

    def test_classification_drives_access_and_explicit_is_sticky(self):
        r = self.kb.ingest_bytes(make_doc("FIN-009", classification="Confidential", policy="Secret numbers."), "a.md")
        self.assertEqual(r.access_level, "admin")
        self.kb.ingest_bytes(make_doc("HR-001"), "b.md", access_level="admin")
        r = self.kb.ingest_bytes(make_doc("HR-001", version="1.1", policy="New."), "b.md")        # no explicit level now
        self.assertEqual(r.access_level, "admin")                                                  # sticky
        self.assertEqual(self.kb.get_document("HR-001").access_level_source, "explicit")

    def test_sticky_explicit_is_tightened_by_stricter_classification(self):
        self.kb.ingest_bytes(make_doc("HR-001"), "b.md", access_level="employee")
        r = self.kb.ingest_bytes(make_doc("HR-001", classification="Restricted", policy="New."), "b.md")
        self.assertEqual(r.access_level, "admin")
        self.assertTrue(any("tightened" in w for w in r.warnings))

    def test_no_index_mode_leaves_index_stale_and_sync_fixes_it(self):
        r = self.kb.ingest_bytes(make_doc(), "a.md", sync_index=False)
        self.assertEqual(r.index, {})
        self.assertEqual(self.kb.index_status()["state"], "stale")
        self.assertEqual(self.kb.sync_index()["state"], "current")

    def test_embedder_failure_does_not_block_ingestion(self):
        from backend.kb import KBConfig, KnowledgeBase
        kb = KnowledgeBase(self.cfg.with_(embedder="minilm"))      # sentence-transformers absent here OR present: force failure below
        kb._embedder, kb._embedder_error = None, "ImportError: simulated"
        r = kb.ingest_bytes(make_doc(), "a.md")
        self.assertEqual(r.action, "added")
        self.assertEqual(r.index["state"], "stale")
        self.assertIn("simulated", r.index["sync"]["error"])
        self.assertEqual(len(kb.get_chunks("HR-001")), r.chunk_count)

    def test_concurrent_ingest_of_different_documents(self):
        errs = []

        def go(i):
            try:
                self.kb.ingest_bytes(make_doc(f"HR-{i:03d}", title=f"Title {i}", policy=f"Unique policy {i}."), f"{i}.md")
            except Exception as e:  # pragma: no cover
                errs.append(e)
        ts = [threading.Thread(target=go, args=(i,)) for i in range(1, 7)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(errs, [])
        self.assertEqual(len(self.kb.list_documents()), 6)
        self.assertTrue(self.kb.verify()["ok"], self.kb.verify())


class ConfigTests(KBTestCase):
    def test_string_paths_are_accepted(self):
        from backend.kb import KBConfig, KnowledgeBase
        cfg = KBConfig(data_dir=str(self.tmp / "s"), corpus_root=str(self.tmp / "corpus"), embedder="none")
        kb = KnowledgeBase(cfg)
        kb.ingest_bytes(make_doc(), "a.md")
        self.assertEqual(kb.stats()["data_dir"], "s")

    def test_invalid_config_values_rejected(self):
        from backend.kb import KBConfig
        for kw in ({"embedder": "gpt"}, {"default_access_level": "root"}, {"classification_map": {"x": "root"}}):
            with self.assertRaises(ValueError):
                KBConfig(**kw)

    def test_from_env(self):
        from backend.kb import KBConfig
        c = KBConfig.from_env({"KB_DATA_DIR": str(self.tmp), "KB_EMBEDDER": "HASHING", "KB_DEDUPE": "collapse", "KB_MAX_CHARS": "500"})
        self.assertEqual((c.embedder, c.dedupe, c.chunking.max_chars, c.corpus_root), ("hashing", "collapse", 500, None))


class IngestDirectory(KBTestCase):
    def test_batch_isolates_bad_files_and_reports_each(self):
        self.write("hr-001_a.md", make_doc("HR-001"))
        self.write("it-001_b.md", make_doc("IT-001", "Device Use", "IT", policy="Devices."))
        self.write("bad_utf8.md", b"\xff\xfe\x00\x00bad")
        self.write("empty.md", b"")
        self.write("notes.txt", b"ignored: not markdown")
        self.write("deep.md", make_doc("FAC-001", "Visitors", "Facilities", policy="Visitors sign in."), sub="nested/dir")
        rep = self.kb.ingest_directory(self.tmp / "corpus")
        self.assertEqual(rep.counts(), {"added": 3, "failed": 2})
        failed = {i.source_path: i.error_code for i in rep.items if i.outcome == "failed"}
        self.assertEqual(failed, {"bad_utf8.md": "parse_error", "empty.md": "parse_error"})
        self.assertEqual({i.source_path for i in rep.items if i.outcome == "added"}, {"hr-001_a.md", "it-001_b.md", "nested/dir/deep.md"})
        self.assertEqual(rep.index["state"], "current")                  # index synced once at the end

    def test_second_run_is_idempotent(self):
        self.write("hr-001_a.md", make_doc("HR-001"))
        self.kb.ingest_directory(self.tmp / "corpus")
        gen = self.kb.generation()
        rep = self.kb.ingest_directory(self.tmp / "corpus")
        self.assertEqual(rep.counts(), {"unchanged": 1})
        self.assertEqual(self.kb.generation(), gen)
        self.assertEqual(rep.index["sync"]["added"], 0)

    def test_two_files_with_the_same_document_id_both_fail(self):
        self.write("a.md", make_doc("HR-001", policy="Version A."))
        self.write("b.md", make_doc("HR-001", policy="Version B."))
        self.write("c.md", make_doc("HR-002", "Other", policy="Other."))
        rep = self.kb.ingest_directory(self.tmp / "corpus")
        self.assertEqual(rep.counts(), {"failed": 2, "added": 1})
        self.assertTrue(all(i.error_code == "document_id_conflict" for i in rep.items if i.outcome == "failed"))
        self.assertEqual([d.doc_id for d in self.kb.list_documents()], ["HR-002"])

    def test_hidden_files_are_skipped(self):
        self.write(".hidden.md", make_doc("HR-001"))
        rep = self.kb.ingest_directory(self.tmp / "corpus")
        self.assertEqual(rep.counts(), {"skipped": 1})

    def test_manifest_cross_check_is_advisory(self):
        self.write("hr-001_a.md", make_doc("HR-001"))
        self.write("corpus_manifest.csv",
                   b"document_id,department,title,version,status,path,classification,effective_date\n"
                   b"HR-001,Finance,Annual Leave Policy,1.0,active,x,Internal,2026-01-01\n"
                   b"HR-777,HR,Ghost,1.0,active,x,Internal,2026-01-01\n")
        rep = self.kb.ingest_directory(self.tmp / "corpus")
        self.assertEqual(rep.counts(), {"added": 1})                     # never blocks
        self.assertTrue(any("HR-001: manifest department='Finance'" in n for n in rep.notes))
        self.assertTrue(any("HR-777" in n and "no matching file" in n for n in rep.notes))

    def test_not_a_directory(self):
        with self.assertRaises(InvalidArgumentError):
            self.kb.ingest_directory(self.tmp / "nope")

    def test_corpus_path_is_confined_to_corpus_root(self):
        self.write("hr-001_a.md", make_doc("HR-001"))
        self.assertEqual(self.kb.ingest_corpus_path("").counts(), {"added": 1})
        for bad in ("..", "../..", "/etc", "nested/../.."):
            with self.subTest(bad=bad):
                with self.assertRaises(PathNotAllowedError):
                    self.kb.ingest_corpus_path(bad)

    def test_corpus_path_disabled_without_corpus_root(self):
        from backend.kb import KBConfig, KnowledgeBase
        kb = KnowledgeBase(KBConfig(data_dir=self.tmp / "d2", embedder="none"))
        with self.assertRaises(InvalidArgumentError):
            kb.ingest_corpus_path("")


if __name__ == "__main__":
    unittest.main()
