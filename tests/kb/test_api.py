"""HTTP tests for /admin/kb/*. Need ``fastapi`` and ``httpx`` (TestClient); skipped cleanly otherwise.

Uses the standalone app (login + Phase 1 router) so ``sentence-transformers`` is not required.
"""
import io
import unittest

try:
    import fastapi  # noqa: F401
    import httpx    # noqa: F401
    HAVE_WEB = True
except ImportError:
    HAVE_WEB = False

from tests.kb.helpers import KBTestCase, make_doc


@unittest.skipUnless(HAVE_WEB, "pip install fastapi httpx to run the API tests")
class AdminKbApi(KBTestCase):
    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient
        from backend.kb.app import create_standalone_app
        self.client = TestClient(create_standalone_app(self.kb))
        self.admin = {"Authorization": "Bearer " + self.client.post("/login", json={"username": "admin", "password": "Admin@123"}).json()["access_token"]}
        self.emp = {"Authorization": "Bearer " + self.client.post("/login", json={"username": "employee", "password": "Employee@123"}).json()["access_token"]}

    def upload(self, data=None, name="hr-001_a.md", headers=None, **form):
        return self.client.post("/admin/kb/documents", headers=headers or self.admin,
                                files={"file": (name, io.BytesIO(data if data is not None else make_doc()), "text/markdown")}, data=form)

    # -- auth ---------------------------------------------------------------------------
    def test_requires_admin(self):
        for method, url in [("get", "/admin/kb/documents"), ("get", "/admin/kb/stats"), ("delete", "/admin/kb/documents/HR-001"),
                            ("post", "/admin/kb/index/sync"), ("get", "/admin/kb/audit")]:
            self.assertIn(getattr(self.client, method)(url).status_code, (401, 403))     # no token
            self.assertEqual(getattr(self.client, method)(url, headers=self.emp).status_code, 403)
        self.assertEqual(self.upload(headers=self.emp).status_code, 403)
        self.assertEqual(self.kb.list_documents(), [])

    # -- ingest -------------------------------------------------------------------------
    def test_upload_201_then_200_unchanged_then_update(self):
        r = self.upload()
        self.assertEqual(r.status_code, 201, r.text)
        body = r.json()
        self.assertEqual((body["doc_id"], body["action"], body["revision"], body["index"]["state"]), ("HR-001", "added", 1, "current"))
        r = self.upload()
        self.assertEqual((r.status_code, r.json()["action"]), (200, "unchanged"))
        r = self.upload(make_doc(version="1.1", policy="Changed."))
        self.assertEqual((r.status_code, r.json()["action"], r.json()["revision"]), (200, "updated", 2))

    def test_upload_errors_have_stable_codes(self):
        cases = [(b"", "a.md", 422, "parse_error"), (b"\xff\xfe", "a.md", 422, "parse_error"), (make_doc(), "a.pdf", 415, "unsupported_format")]
        for data, name, status, code in cases:
            r = self.upload(data, name)
            self.assertEqual((r.status_code, r.json()["detail"]["code"]), (status, code))
        r = self.upload(make_doc(), access_level="root")
        self.assertEqual((r.status_code, r.json()["detail"]["code"]), (400, "invalid_argument"))

    def test_upload_too_large_is_413(self):
        self.kb.config = self.cfg.with_(max_bytes=50)
        r = self.upload(make_doc())
        self.assertEqual((r.status_code, r.json()["detail"]["code"]), (413, "payload_too_large"))

    def test_duplicate_content_409_and_override(self):
        self.upload(make_doc("HR-001"))
        r = self.upload(make_doc("HR-009"), name="b.md")
        self.assertEqual((r.status_code, r.json()["detail"]["code"]), (409, "duplicate_content"))
        self.assertEqual(self.upload(make_doc("HR-009"), name="b.md", allow_duplicate_content="true").status_code, 201)

    def test_filename_cannot_escape_via_path_segments(self):
        r = self.upload(make_doc(), name="../../etc/hr-001_x.md")
        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.json()["source_path"], "hr-001_x.md")

    def test_ingest_directory(self):
        self.write("hr-001_a.md", make_doc())
        r = self.client.post("/admin/kb/ingest-directory", headers=self.admin, json={})
        self.assertEqual((r.status_code, r.json()["counts"]), (200, {"added": 1}))
        r = self.client.post("/admin/kb/ingest-directory", headers=self.admin, json={"subdir": "../.."})
        self.assertEqual((r.status_code, r.json()["detail"]["code"]), (403, "path_not_allowed"))

    # -- read / manage -------------------------------------------------------------------
    def test_list_get_chunks_source_revisions(self):
        self.upload()
        self.upload(make_doc("IT-001", "Device Use", "IT", policy="Devices."), name="it-001_b.md")
        r = self.client.get("/admin/kb/documents", headers=self.admin, params={"department": "IT"})
        self.assertEqual([d["doc_id"] for d in r.json()["documents"]], ["IT-001"])
        d = self.client.get("/admin/kb/documents/HR-001", headers=self.admin).json()
        self.assertEqual((d["title"], d["front_matter"]["owner"], len(d["revisions"])), ("Annual Leave Policy", "HR Operations", 1))
        c = self.client.get("/admin/kb/documents/HR-001/chunks", headers=self.admin).json()
        self.assertTrue(c["count"] and "text" not in c["chunks"][0])
        c = self.client.get("/admin/kb/documents/HR-001/chunks", headers=self.admin, params={"include_text": "true"}).json()
        self.assertIn("text", c["chunks"][0])
        self.assertIn("18 working days", self.client.get("/admin/kb/documents/HR-001/source", headers=self.admin).json()["text"])
        self.assertEqual(self.client.get("/admin/kb/documents/NOPE-1", headers=self.admin).status_code, 404)

    def test_patch_access_delete_reindex(self):
        self.upload()
        r = self.client.patch("/admin/kb/documents/HR-001", headers=self.admin, json={"access_level": "admin"})
        self.assertEqual((r.status_code, r.json()["action"]), (200, "metadata_updated"))
        self.assertEqual(self.client.patch("/admin/kb/documents/HR-001", headers=self.admin, json={"access_level": "x"}).status_code, 400)
        self.assertEqual(self.client.post("/admin/kb/documents/HR-001/reindex", headers=self.admin).json()["action"], "reindexed")
        r = self.client.delete("/admin/kb/documents/HR-001", headers=self.admin)
        self.assertEqual((r.status_code, r.json()["action"]), (200, "deleted"))
        self.assertEqual(self.client.delete("/admin/kb/documents/NOPE-1", headers=self.admin).status_code, 404)
        self.assertEqual(self.client.get("/admin/kb/documents/HR-001/chunks", headers=self.admin).status_code, 404)
        self.assertEqual(self.client.delete("/admin/kb/documents/HR-001", headers=self.admin, params={"purge": "true"}).json()["action"], "purged")

    def test_index_stats_verify_audit(self):
        self.upload()
        self.assertEqual(self.client.get("/admin/kb/index/status", headers=self.admin).json()["state"], "current")
        self.assertEqual(self.client.post("/admin/kb/index/sync", headers=self.admin).json()["state"], "current")
        self.assertEqual(self.client.post("/admin/kb/index/rebuild", headers=self.admin).json()["state"], "current")
        self.assertEqual(self.client.post("/admin/kb/index/rebuild", headers=self.admin, json={"rechunk": True}).json()["rechunk"], {"reindexed": 1})
        self.assertEqual(self.client.get("/admin/kb/stats", headers=self.admin).json()["documents_active"], 1)
        self.assertTrue(self.client.get("/admin/kb/verify", headers=self.admin).json()["ok"])
        self.assertEqual(self.client.get("/admin/kb/audit", headers=self.admin).json()["events"][0]["event"], "ingest")

    def test_unexpected_error_returns_generic_500_without_internals(self):
        from unittest import mock
        with mock.patch.object(type(self.kb), "stats", side_effect=RuntimeError("secret path /srv/x")):
            r = self.client.get("/admin/kb/stats", headers=self.admin)
        self.assertEqual((r.status_code, r.json()["detail"]["code"]), (500, "internal_error"))
        self.assertNotIn("secret", r.text)


@unittest.skipUnless(HAVE_WEB, "needs fastapi")
class ErrorMapping(unittest.TestCase):
    def test_to_http_error(self):
        from backend.kb.api import to_http_error
        from backend.kb.errors import DocumentNotFoundError, DuplicateContentError
        e = to_http_error(DocumentNotFoundError("nope", doc_id="X"))
        self.assertEqual((e.status_code, e.detail["code"], e.detail["details"]), (404, "document_not_found", {"doc_id": "X"}))
        self.assertEqual(to_http_error(DuplicateContentError("dup")).status_code, 409)
        self.assertEqual(to_http_error(ValueError("boom")).status_code, 500)


if __name__ == "__main__":
    unittest.main()
