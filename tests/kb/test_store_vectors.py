import json
import os
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from tests.kb.helpers import KBTestCase
from backend.kb.errors import IndexUnavailableError, StorageError
from backend.kb.ids import embed_key
from backend.kb.store import FileKBStore, FileLock, atomic_write_json
from backend.kb.vectors import StoredVectorEmbedder, VectorStore
from backend.retrieval import HashingEmbedder


class CountingEmbedder(HashingEmbedder):
    def __init__(self):
        super().__init__()
        self.texts = []

    def encode(self, texts):
        self.texts.extend(texts)
        return super().encode(texts)


class FileLockTests(KBTestCase):
    def test_mutual_exclusion_and_release(self):
        p = self.tmp / "x.lock"
        with FileLock(p, timeout_s=1):
            self.assertTrue(p.exists())
            with self.assertRaises(StorageError):
                FileLock(p, timeout_s=0.1).acquire()
        self.assertFalse(p.exists())

    def test_stale_lock_is_broken(self):
        p = self.tmp / "x.lock"
        p.write_text("999999 old")
        os.utime(p, (time.time() - 1000, time.time() - 1000))
        with FileLock(p, timeout_s=1, stale_s=10):
            pass

    def test_threads_serialise(self):
        p, counter, errs = self.tmp / "c.lock", {"n": 0, "max": 0, "cur": 0}, []

        def work():
            try:
                for _ in range(5):
                    with FileLock(p, timeout_s=10):
                        counter["cur"] += 1
                        counter["max"] = max(counter["max"], counter["cur"])
                        time.sleep(0.001)
                        counter["cur"] -= 1
            except Exception as e:  # pragma: no cover
                errs.append(e)
        ts = [threading.Thread(target=work) for _ in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(errs, [])
        self.assertEqual(counter["max"], 1)


class StoreTests(KBTestCase):
    def test_atomic_write_leaves_no_tmp_files_and_replaces_content(self):
        p = self.tmp / "a.json"
        atomic_write_json(p, {"a": 1})
        atomic_write_json(p, {"a": 2})
        self.assertEqual(json.loads(p.read_text()), {"a": 2})
        self.assertEqual([x.name for x in self.tmp.glob("*.tmp")], [])

    def test_corrupt_catalog_is_a_storage_error_not_an_empty_catalog(self):
        s = FileKBStore(self.tmp / "d")
        s.catalog_path.write_text("{not json")
        with self.assertRaises(StorageError):
            s.read_catalog()

    def test_unsupported_schema_version_rejected(self):
        s = FileKBStore(self.tmp / "d")
        s.catalog_path.write_text(json.dumps({"schema_version": 99, "documents": {}}))
        with self.assertRaises(StorageError):
            s.read_catalog()

    def test_unwritable_data_dir_is_a_storage_error(self):
        f = self.tmp / "afile"
        f.write_text("x")
        with self.assertRaises(StorageError):
            FileKBStore(f / "sub")

    def test_blob_roundtrip_is_idempotent(self):
        s = FileKBStore(self.tmp / "d")
        s.write_blob("ab" * 32, "héllo")
        s.write_blob("ab" * 32, "héllo")
        self.assertEqual(s.read_blob("ab" * 32), "héllo")
        with self.assertRaises(StorageError):
            s.read_blob("cd" * 32)


class VectorStoreTests(KBTestCase):
    def setUp(self):
        super().setUp()
        self.vs = VectorStore(FileKBStore(self.tmp / "d"), batch_size=2)
        self.emb = CountingEmbedder()
        self.needed = {embed_key(t): t for t in ("alpha text", "beta text", "gamma text")}

    def test_embeds_only_missing_and_reuses_the_rest(self):
        r1 = self.vs.sync(self.needed, self.emb)
        self.assertEqual((r1.added, r1.reused, r1.removed), (3, 0, 0))
        self.emb.texts.clear()
        more = dict(self.needed)
        more[embed_key("delta text")] = "delta text"
        r2 = self.vs.sync(more, self.emb)
        self.assertEqual((r2.added, r2.reused), (1, 3))
        self.assertEqual(self.emb.texts, ["delta text"])

    def test_noop_sync_does_not_embed_or_rewrite(self):
        self.vs.sync(self.needed, self.emb)
        m = self.vs.path.stat().st_mtime_ns
        self.emb.texts.clear()
        r = self.vs.sync(self.needed, self.emb)
        self.assertEqual((r.added, r.removed), (0, 0))
        self.assertEqual(self.emb.texts, [])
        self.assertEqual(self.vs.path.stat().st_mtime_ns, m)

    def test_orphans_are_pruned_without_an_embedder(self):
        self.vs.sync(self.needed, self.emb)
        keep = dict(list(self.needed.items())[:1])
        r = self.vs.sync(keep, None)
        self.assertEqual((r.removed, r.missing_after), (2, 0))
        self.assertEqual(self.vs.load().keys, list(keep))

    def test_missing_without_embedder_is_reported_not_raised(self):
        r = self.vs.sync(self.needed, None)
        self.assertEqual(r.missing_after, 3)

    def test_vector_matches_text_and_is_row_aligned(self):
        self.vs.sync(self.needed, self.emb)
        vs = self.vs.load()
        for i, k in enumerate(vs.keys):
            np.testing.assert_allclose(vs.matrix[i], HashingEmbedder().encode([self.needed[k]])[0])

    def test_model_change_recomputes_everything(self):
        self.vs.sync(self.needed, self.emb)

        class Other(HashingEmbedder):
            def __init__(self):
                super().__init__()
                self.model_name = "other-model"
        r = self.vs.sync(self.needed, Other())
        self.assertTrue(r.model_changed)
        self.assertEqual((r.added, r.reused), (3, 0))
        self.assertEqual(self.vs.load().model_name, "other-model")

    def test_failing_embedder_keeps_previous_vectors(self):
        self.vs.sync(self.needed, self.emb)

        class Boom(HashingEmbedder):
            def encode(self, texts):
                raise RuntimeError("model crashed")
        more = {**self.needed, embed_key("new"): "new"}
        r = self.vs.sync(more, Boom())
        self.assertIn("RuntimeError", r.error)
        self.assertEqual((r.added, r.missing_after), (0, 1))
        self.assertEqual(len(self.vs.load().keys), 3)

    def test_nan_output_is_rejected(self):
        class Nan(HashingEmbedder):
            def encode(self, texts):
                return np.full((len(texts), 384), np.nan, dtype=np.float32)
        r = self.vs.sync(self.needed, Nan())
        self.assertTrue(r.error)
        self.assertFalse(self.vs.path.exists())

    def test_corrupt_file_raises_on_load_and_is_replaced_by_sync(self):
        self.vs.path.write_bytes(b"not an npz")
        with self.assertRaises(IndexUnavailableError):
            self.vs.load()
        r = self.vs.sync(self.needed, self.emb)
        self.assertEqual(r.added, 3)
        self.assertEqual(len(self.vs.load().keys), 3)

    def test_force_recomputes_all(self):
        self.vs.sync(self.needed, self.emb)
        self.emb.texts.clear()
        r = self.vs.sync(self.needed, self.emb, force=True)
        self.assertEqual(r.added, 3)
        self.assertEqual(len(self.emb.texts), 3)


class StoredVectorEmbedderTests(unittest.TestCase):
    def test_known_text_served_from_store_unknown_text_goes_to_fallback(self):
        base = CountingEmbedder()
        v = base.encode(["known"])[0]
        base.texts.clear()
        e = StoredVectorEmbedder({embed_key("known"): v}, "m", 384, fallback=base)
        out = e.encode(["known", "query"])
        np.testing.assert_allclose(out[0], v)
        self.assertEqual(base.texts, ["query"])

    def test_no_fallback_raises(self):
        e = StoredVectorEmbedder({}, "m", 384)
        with self.assertRaises(IndexUnavailableError):
            e.encode(["x"])


if __name__ == "__main__":
    unittest.main()
