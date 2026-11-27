"""Shared test fixtures: synthetic corpus documents shaped like the real 01_knowledge_corpus files."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from backend.kb.config import KBConfig            # noqa: E402
from backend.kb.pipeline import KnowledgeBase     # noqa: E402
from backend.retrieval import HashingEmbedder     # noqa: E402

SHARED = """## Responsibilities
- **Process owner:** Maintains this document, reviews exceptions, and approves updates.
- **Approver:** Reviews requests within their delegated authority and records the decision.

## Exceptions
Exceptions must be documented with the business reason, risk assessment, approving role, and expiry date.

## Evidence and records
Relevant approvals, tickets, forms, and supporting records must be stored in the approved business system.

## Review and version history
| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-01-01 | Initial assessment corpus release |
"""


def make_doc(doc_id="HR-001", title="Annual Leave Policy", dept="HR", version="1.0", status="active",
             classification="Internal", policy="Full-time employees accrue 18 working days of annual leave per year.",
             eol="\n", front=True):
    fm = (f"---\ndocument_id: {doc_id}\ndepartment: {dept}\ntitle: {title}\nversion: {version}\nstatus: {status}\n"
          f"effective_date: 2026-01-01\nowner: {dept} Operations\nclassification: {classification}\n"
          f"review_cycle: 6 months\n---\n\n") if front else ""
    text = (f"{fm}# {title}\n\n## Purpose\nThis document defines the internal requirements for {title.lower()}.\n\n"
            f"## Policy and procedure\n{policy}\n\n{SHARED}")
    return text.replace("\n", eol).encode("utf-8")


class KBTestCase(unittest.TestCase):
    """Fresh temp data dir + hashing-proxy embedder per test (offline, deterministic)."""
    dedupe = "flag"

    def setUp(self):
        from backend.chunking import ChunkingConfig
        self.tmp = Path(tempfile.mkdtemp(prefix="kbtest_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cfg = KBConfig(data_dir=self.tmp / "data", corpus_root=self.tmp / "corpus", embedder="hashing",
                            chunking=ChunkingConfig(dedupe=self.dedupe), lock_timeout_s=5)
        (self.tmp / "corpus").mkdir()
        self.kb = KnowledgeBase(self.cfg, embedder=HashingEmbedder())

    def write(self, name, data, sub=""):
        d = self.tmp / "corpus" / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(data)
        return d / name

    def new_kb(self, **kw):
        return KnowledgeBase(self.cfg, embedder=kw.pop("embedder", HashingEmbedder()))
