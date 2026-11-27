"""Command line: ``python -m backend.kb <command>``. Prints JSON. Exit code 0 ok, 1 error, 3 batch with failures."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import KBConfig
from .errors import KBError
from .pipeline import KnowledgeBase


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m backend.kb", description=__doc__)
    p.add_argument("--data-dir", help="override KB_DATA_DIR")
    p.add_argument("--embedder", choices=["minilm", "hashing", "none"], help="override KB_EMBEDDER")
    p.add_argument("--dedupe", choices=["flag", "collapse"], help="override KB_DEDUPE")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest", help="ingest a folder of .md files")
    a.add_argument("path")
    a.add_argument("--access-level", choices=["employee", "admin"])
    a.add_argument("--no-recursive", action="store_true")
    a.add_argument("--allow-duplicate-content", action="store_true")
    a.add_argument("--no-index", action="store_true", help="skip embedding (index stays stale)")
    f = sub.add_parser("ingest-file", help="ingest one .md file")
    f.add_argument("path")
    f.add_argument("--access-level", choices=["employee", "admin"])
    f.add_argument("--allow-duplicate-content", action="store_true")
    f.add_argument("--force", action="store_true")
    f.add_argument("--no-index", action="store_true")
    sub.add_parser("list").add_argument("--include-deleted", action="store_true")
    for name in ("show", "chunks", "reindex-doc"):
        sub.add_parser(name).add_argument("doc_id")
    d = sub.add_parser("delete")
    d.add_argument("doc_id")
    d.add_argument("--purge", action="store_true")
    s = sub.add_parser("set-access")
    s.add_argument("doc_id")
    s.add_argument("access_level", choices=["employee", "admin"])
    sub.add_parser("reindex-all")
    i = sub.add_parser("index")
    i.add_argument("action", choices=["status", "sync", "rebuild"])
    i.add_argument("--rechunk", action="store_true")
    for name in ("stats", "verify", "gc"):
        sub.add_parser(name)
    au = sub.add_parser("audit")
    au.add_argument("--limit", type=int, default=50)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = KBConfig.from_env()
    if args.data_dir:
        cfg = cfg.with_(data_dir=Path(args.data_dir))
    if args.embedder:
        cfg = cfg.with_(embedder=args.embedder)
    if args.dedupe:
        cfg = cfg.with_(chunking=cfg.chunking.__class__(**{**cfg.chunking.__dict__, "dedupe": args.dedupe}))
    kb = KnowledgeBase(cfg)
    code = 0
    try:
        c = args.cmd
        if c == "ingest":
            out = kb.ingest_directory(args.path, recursive=not args.no_recursive, access_level=args.access_level, actor="cli",
                                      allow_duplicate_content=args.allow_duplicate_content, sync_index=not args.no_index)
            code = 3 if out.counts().get("failed") else 0
            out = out.to_dict()
        elif c == "ingest-file":
            out = kb.ingest_file(args.path, access_level=args.access_level, actor="cli", force=args.force,
                                 allow_duplicate_content=args.allow_duplicate_content, sync_index=not args.no_index).to_dict()
        elif c == "list":
            out = [d.to_dict() for d in kb.list_documents(include_deleted=args.include_deleted)]
        elif c == "show":
            out = {**kb.get_document(args.doc_id).to_dict(), "revisions": kb.get_revisions(args.doc_id)}
        elif c == "chunks":
            out = [{"chunk_id": x.chunk_id, "section": x.section, "chars": x.char_len, "is_shared": x.is_shared} for x in kb.get_chunks(args.doc_id)]
        elif c == "delete":
            out = kb.delete_document(args.doc_id, purge=args.purge, actor="cli")
        elif c == "set-access":
            out = kb.set_access_level(args.doc_id, args.access_level, actor="cli").to_dict()
        elif c == "reindex-doc":
            out = kb.reindex_document(args.doc_id, actor="cli").to_dict()
        elif c == "reindex-all":
            out = kb.reindex_all(actor="cli").to_dict()
        elif c == "index":
            out = {"status": kb.index_status, "sync": kb.sync_index}.get(args.action, lambda: kb.rebuild_index(rechunk=args.rechunk, actor="cli"))()
        elif c == "stats":
            out = kb.stats()
        elif c == "verify":
            out = kb.verify()
            code = 0 if out["ok"] else 1
        elif c == "gc":
            out = kb.collect_garbage()
        else:
            out = kb.audit_log(args.limit)
    except KBError as exc:
        print(json.dumps({"error": exc.to_dict()}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    return code


if __name__ == "__main__":
    sys.exit(main())
