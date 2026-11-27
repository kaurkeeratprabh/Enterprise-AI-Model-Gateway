"""Guards the Phase 1 hard constraints: nothing existing is modified, no route is shadowed."""
import ast
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST = json.loads((Path(__file__).parent / "phase0_manifest.json").read_text())["files"]


def routes(path):
    out = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    prefix = ""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "APIRouter":
            for kw in node.value.keywords:
                if kw.arg == "prefix":
                    prefix = kw.value.value
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in ("get", "post", "put", "patch", "delete"):
                    out.add((d.func.attr.upper(), prefix + d.args[0].value))
    return out


class ExistingFilesUntouched(unittest.TestCase):
    def test_every_original_file_is_byte_identical(self):
        changed = []
        for rel, digest in MANIFEST.items():
            p = ROOT / rel
            if not p.exists():
                changed.append(f"MISSING {rel}")
            elif hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                changed.append(f"MODIFIED {rel}")
        self.assertEqual(changed, [])

    def test_protected_set_covers_chunking_retrieval_phase0_scripts_and_legacy_store(self):
        for rel in ("backend/chunking.py", "backend/retrieval.py", "backend/main.py", "backend/admin.py", "backend/vector_search.py",
                    "backend/ingestion.py", "benchmarks/retrieval_eval.py", "documentation/knowledge_base/processed_documents.json"):
            self.assertIn(rel, MANIFEST)

    def test_package_name_does_not_shadow_existing_modules(self):
        self.assertTrue((ROOT / "backend" / "ingestion.py").exists())
        self.assertFalse((ROOT / "backend" / "ingestion").exists())     # a package of that name would hide ingestion.py


class RoutesDoNotCollide(unittest.TestCase):
    def test_new_routes_live_under_admin_kb_and_clash_with_nothing(self):
        existing = routes(ROOT / "backend" / "main.py") | routes(ROOT / "backend" / "admin.py")   # admin.py routes include their /admin prefix
        new = routes(ROOT / "backend" / "kb" / "api.py")
        self.assertTrue(new)
        self.assertTrue(all(p.startswith("/admin/kb/") for _, p in new), new)
        self.assertFalse(new & existing)
        self.assertTrue({("POST", "/admin/upload"), ("GET", "/admin/documents"), ("POST", "/login"), ("POST", "/ask"),
                         ("POST", "/search"), ("GET", "/health")} <= existing)

    def test_expected_endpoint_set(self):
        new = routes(ROOT / "backend" / "kb" / "api.py")
        self.assertEqual(new, {
            ("POST", "/admin/kb/documents"), ("POST", "/admin/kb/ingest-directory"), ("GET", "/admin/kb/documents"),
            ("GET", "/admin/kb/documents/{doc_id}"), ("GET", "/admin/kb/documents/{doc_id}/chunks"),
            ("GET", "/admin/kb/documents/{doc_id}/source"), ("PATCH", "/admin/kb/documents/{doc_id}"),
            ("DELETE", "/admin/kb/documents/{doc_id}"), ("POST", "/admin/kb/documents/{doc_id}/reindex"),
            ("GET", "/admin/kb/index/status"), ("POST", "/admin/kb/index/sync"), ("POST", "/admin/kb/index/rebuild"),
            ("GET", "/admin/kb/stats"), ("GET", "/admin/kb/verify"), ("GET", "/admin/kb/audit")})

    def test_every_route_requires_admin(self):
        tree = ast.parse((ROOT / "backend" / "kb" / "api.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and any(isinstance(d, ast.Call) and getattr(d.func, "attr", "") in ("get", "post", "patch", "delete") for d in node.decorator_list):
                self.assertIn("require_admin", ast.dump(node.args), node.name)


class ImportWeight(unittest.TestCase):
    def test_core_package_does_not_import_heavy_or_web_dependencies(self):
        for name in ("config", "errors", "ids", "parsing", "store", "vectors", "interfaces", "pipeline"):
            tree = ast.parse((ROOT / "backend" / "kb" / f"{name}.py").read_text())
            mods = set()
            for n in tree.body:
                if isinstance(n, ast.Import):
                    mods |= {a.name.split(".")[0] for a in n.names}
                elif isinstance(n, ast.ImportFrom) and not n.level:
                    mods.add((n.module or "").split(".")[0])
            self.assertFalse(mods & {"fastapi", "sentence_transformers", "torch", "requests", "starlette"}, (name, mods))


if __name__ == "__main__":
    unittest.main()
