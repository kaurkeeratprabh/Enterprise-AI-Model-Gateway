"""Guards that the existing public surface of the repository is unchanged by Phase 0 prep.

AST-based on purpose: importing backend.main needs FastAPI / sentence-transformers, which may be absent in CI.
(Runtime API tests that use FastAPI's TestClient are Phase 1+ work and need those packages installed.)
"""
import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def tree(name):
    return ast.parse((ROOT / "backend" / name).read_text(encoding="utf-8"))


def routes(module):
    found = set()
    for node in ast.walk(module):
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in ("get", "post", "put", "delete"):
                    found.add((d.func.attr.upper(), d.args[0].value))
    return found


class ExistingApiUnchanged(unittest.TestCase):
    def test_main_routes_still_present(self):
        expected = {("GET", "/"), ("POST", "/login"), ("GET", "/me"), ("GET", "/health"), ("GET", "/models"),
                    ("POST", "/generate"), ("POST", "/search"), ("POST", "/ask")}
        self.assertTrue(expected <= routes(tree("main.py")), expected - routes(tree("main.py")))

    def test_admin_routes_still_present(self):
        expected = {("GET", "/documents"), ("POST", "/upload"), ("GET", "/policy"), ("POST", "/policy")}
        self.assertTrue(expected <= routes(tree("admin.py")))

    def test_vector_search_signature(self):
        fn = next(n for n in tree("vector_search.py").body if isinstance(n, ast.FunctionDef) and n.name == "search")
        self.assertEqual([a.arg for a in fn.args.args], ["query", "top_k", "role"])
        self.assertEqual([ast.literal_eval(d) for d in fn.args.defaults], [3, "employee"])

    def test_ingestion_entry_points_still_present(self):
        names = {n.name for n in tree("ingestion.py").body if isinstance(n, ast.FunctionDef)}
        self.assertTrue({"ingest_documents", "split_into_chunks", "extract_text"} <= names)

    def test_new_modules_have_no_heavy_import_side_effects(self):
        for name in ("chunking.py", "retrieval.py", "eval_metrics.py"):
            top_level = [n for n in tree(name).body if isinstance(n, (ast.Import, ast.ImportFrom))]
            mods = {(n.module if isinstance(n, ast.ImportFrom) else n.names[0].name).split(".")[0] for n in top_level}
            self.assertFalse(mods & {"sentence_transformers", "torch", "fastapi", "requests"}, (name, mods))


if __name__ == "__main__":
    unittest.main()
