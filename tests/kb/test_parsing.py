import unittest

from tests.kb.helpers import make_doc, KBTestCase  # noqa: F401  (sets sys.path)
from backend.kb import parsing
from backend.kb.config import KBConfig
from backend.kb.errors import (InvalidArgumentError, ParseError, PayloadTooLargeError, UnsupportedFormatError)
from backend.kb.ids import text_digest, validate_doc_id

CFG = KBConfig()


class ParseDocument(unittest.TestCase):
    def test_extracts_metadata_like_the_corpus(self):
        d = parsing.parse_document(make_doc(), "hr-001_annual_leave_policy.md", CFG)
        self.assertEqual(d.doc_id, "HR-001")
        self.assertEqual((d.title, d.department, d.version, d.status, d.classification, d.effective_date),
                         ("Annual Leave Policy", "HR", "1.0", "active", "Internal", "2026-01-01"))
        self.assertEqual(d.front_matter["owner"], "HR Operations")
        self.assertEqual(d.warnings, [])

    def test_doc_id_is_upper_cased_from_front_matter(self):
        d = parsing.parse_document(make_doc(doc_id="hr-001"), "x.md", CFG)
        self.assertEqual(d.doc_id, "HR-001")

    def test_doc_id_from_filename_prefix_when_no_front_matter(self):
        d = parsing.parse_document(make_doc(front=False), "it-009_something.md", CFG)
        self.assertEqual(d.doc_id, "IT-009")
        self.assertTrue(any("no 'document_id'" in w for w in d.warnings))
        self.assertTrue(any("missing front-matter fields" in w for w in d.warnings))

    def test_title_falls_back_to_h1(self):
        d = parsing.parse_document(make_doc(front=False), "it-009_x.md", CFG)
        self.assertEqual(d.title, "Annual Leave Policy")

    def test_filename_and_front_matter_id_mismatch_warns(self):
        d = parsing.parse_document(make_doc(doc_id="HR-002"), "hr-001_x.md", CFG)
        self.assertEqual(d.doc_id, "HR-002")
        self.assertTrue(any("differs from file-name prefix" in w for w in d.warnings))

    def test_crlf_and_bom_do_not_change_the_content_hash(self):
        a = parsing.parse_document(make_doc(eol="\n"), "a.md", CFG)
        b = parsing.parse_document(make_doc(eol="\r\n"), "a.md", CFG)
        c = parsing.parse_document(b"\xef\xbb\xbf" + make_doc(eol="\r\n"), "a.md", CFG)
        self.assertEqual(a.content_hash, b.content_hash)
        self.assertEqual(a.content_hash, c.content_hash)
        self.assertNotIn("\r", b.text)

    def test_body_hash_ignores_front_matter(self):
        a = parsing.parse_document(make_doc(doc_id="HR-001"), "a.md", CFG)
        b = parsing.parse_document(make_doc(doc_id="HR-009"), "b.md", CFG)
        self.assertNotEqual(a.content_hash, b.content_hash)
        self.assertEqual(a.body_hash, b.body_hash)

    def test_invalid_effective_date_warns(self):
        raw = make_doc().replace(b"effective_date: 2026-01-01", b"effective_date: 01/01/2026")
        d = parsing.parse_document(raw, "a.md", CFG)
        self.assertTrue(any("not an ISO date" in w for w in d.warnings))

    def test_unclosed_front_matter_warns(self):
        d = parsing.parse_document(b"---\ndocument_id: X-1\n# Title\ntext body here", "x-1_a.md", CFG)
        self.assertTrue(any("malformed or unclosed" in w for w in d.warnings))

    def test_rejections(self):
        cases = [
            (b"", "a.md", ParseError), (b"   \n\n", "a.md", ParseError),
            (b"\xff\xfe\x00bad", "a.md", ParseError),                      # not UTF-8
            (b"hello\x00world", "a.md", ParseError),                       # NUL = binary
            (make_doc(), "a.pdf", UnsupportedFormatError), (make_doc(), "a.txt", UnsupportedFormatError),
            (make_doc(), "", InvalidArgumentError),
            (b"---\ndocument_id: X-1\n---\n", "x.md", ParseError),          # front matter only
            (make_doc(doc_id="bad id!"), "a.md", ParseError),
            (make_doc(doc_id="../etc"), "a.md", ParseError),
        ]
        for data, name, exc in cases:
            with self.subTest(name=name, head=data[:12]):
                with self.assertRaises(exc):
                    parsing.parse_document(data, name, CFG)

    def test_size_limit(self):
        with self.assertRaises(PayloadTooLargeError):
            parsing.parse_document(b"x" * 50, "a.md", CFG.with_(max_bytes=10))

    def test_source_path_is_normalised_and_never_absolute(self):
        d = parsing.parse_document(make_doc(), "\\sub\\dir\\hr-001_x.md", CFG)
        self.assertEqual(d.source_path, "sub/dir/hr-001_x.md")


class DocIdValidation(unittest.TestCase):
    def test_valid_and_invalid(self):
        for ok in ("HR-001", "a", "X_1.2", "A" * 64):
            self.assertEqual(validate_doc_id(ok), ok)
        for bad in ("", "-x", "a b", "a/b", "a\\b", "A" * 65, "UNKNOWN", "shared", "..", "x.", "é-1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ParseError):
                    validate_doc_id(bad)


class AccessLevel(unittest.TestCase):
    def test_resolution_order(self):
        r = parsing.resolve_access_level
        self.assertEqual(r("admin", "Internal", CFG), ("admin", "explicit"))
        self.assertEqual(r(None, "Internal", CFG), ("employee", "classification"))
        self.assertEqual(r(None, "CONFIDENTIAL", CFG), ("admin", "classification"))
        self.assertEqual(r(None, "", CFG), ("employee", "default"))

    def test_unknown_classification_fails_closed(self):
        self.assertEqual(parsing.resolve_access_level(None, "Top Banana", CFG), ("admin", "classification"))

    def test_invalid_explicit_value_is_an_error_not_a_silent_downgrade(self):
        with self.assertRaises(InvalidArgumentError):
            parsing.resolve_access_level("superuser", "Internal", CFG)


class Digest(unittest.TestCase):
    def test_digest_is_newline_and_bom_insensitive_but_content_sensitive(self):
        self.assertEqual(text_digest("a\r\nb\n"), text_digest("﻿a\nb"))
        self.assertNotEqual(text_digest("a b"), text_digest("a  b"))


if __name__ == "__main__":
    unittest.main()
