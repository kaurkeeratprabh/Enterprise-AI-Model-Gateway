import contextlib
import io
import json
import unittest

from tests.kb.helpers import KBTestCase, make_doc
from backend.kb.__main__ import main


class Cli(KBTestCase):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--data-dir", str(self.tmp / "clidata"), "--embedder", "hashing", *args])
        return code, (json.loads(out.getvalue()) if out.getvalue().strip() else None), err.getvalue()

    def test_end_to_end(self):
        self.write("hr-001_a.md", make_doc())
        code, out, _ = self.run_cli("ingest", str(self.tmp / "corpus"))
        self.assertEqual((code, out["counts"]), (0, {"added": 1}))
        self.assertEqual(self.run_cli("ingest", str(self.tmp / "corpus"))[1]["counts"], {"unchanged": 1})
        self.assertEqual([d["doc_id"] for d in self.run_cli("list")[1]], ["HR-001"])
        self.assertEqual(self.run_cli("show", "HR-001")[1]["revision"], 1)
        self.assertEqual(self.run_cli("index", "status")[1]["state"], "current")
        self.assertEqual(self.run_cli("verify")[0], 0)
        self.assertEqual(self.run_cli("set-access", "HR-001", "admin")[1]["access_level"], "admin")
        self.assertEqual(self.run_cli("delete", "HR-001")[1]["action"], "deleted")
        self.assertEqual(self.run_cli("stats")[1]["documents_deleted"], 1)

    def test_errors_exit_nonzero_with_json_on_stderr(self):
        code, out, err = self.run_cli("show", "NOPE-1")
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(err)["error"]["code"], "document_not_found")

    def test_batch_with_failures_exits_3(self):
        self.write("ok.md", make_doc())
        self.write("bad.md", b"")
        self.assertEqual(self.run_cli("ingest", str(self.tmp / "corpus"))[0], 3)


if __name__ == "__main__":
    unittest.main()
