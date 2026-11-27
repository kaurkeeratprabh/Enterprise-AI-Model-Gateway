"""Section-aware document chunking (pure standard library, no ML dependencies).

Design goals (see documentation/phase0_prep_report.md):
  * Never cut a policy paragraph, list or table in the middle unless a single
    block is larger than ``max_chars`` (then split on sentence / table-row
    boundaries, never mid-sentence).
  * Keep the document ID, title, heading path and front-matter metadata on
    every chunk so citations can be produced later.
  * Make duplicate text visible and controllable instead of silently
    indexing the same sentence 48 times.

The existing ``backend/ingestion.py`` is NOT modified by this module. Wiring it
into the ingestion pipeline is Phase 1 work.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

FRONT_MATTER_RE = re.compile(r"\A\ufeff?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
DOC_ID_FROM_NAME_RE = re.compile(r"^([A-Za-z]+-\d+)")

METADATA_KEYS = ("department", "version", "status", "effective_date",
                 "classification", "owner", "review_cycle")


# ----------------------------------------------------------------------------------
# Configuration and data structures
# ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class ChunkingConfig:
    max_chars: int = 1000          # ~250 tokens: stays under MiniLM's 256 word-piece limit
    contextual_header: bool = True  # prepend "Title | Section" to the text used for embedding/BM25
    shared_min_docs: int = 2        # a body is "shared" if identical in >= this many documents
    dedupe: str = "flag"            # "flag" keep everything & mark | "collapse" keep one canonical chunk


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_ids: List[str]              # == [doc_id] unless this is a collapsed shared chunk
    title: str
    section: str
    heading_path: List[str]
    part_index: int
    n_parts: int
    text: str                       # the original body text (what a user may be shown as evidence)
    embed_text: str                 # text used for dense + BM25 indexing (may include header)
    content_hash: str
    char_len: int
    source_path: str
    metadata: Dict[str, str] = field(default_factory=dict)
    shared_across: int = 1          # number of distinct documents containing this exact body
    is_shared: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------------
def normalize_ws(text: str) -> str:
    return " ".join(text.split())


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_ws(text).lower().encode("utf-8")).hexdigest()


def parse_front_matter(text: str) -> Tuple[Dict[str, str], str]:
    """Return (metadata, body). Malformed/absent front matter -> ({}, full text)."""
    m = FRONT_MATTER_RE.match(text)
    if not m:
        return {}, text
    meta: Dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line or line.lstrip().startswith("#"):
            continue
        key, _, value = line.partition(":")
        meta[key.strip().lower()] = value.strip().strip("\"'")
    return meta, text[m.end():]


@dataclass
class Section:
    heading: str
    level: int
    path: List[str]
    text: str


def parse_sections(body: str) -> Tuple[str, List[Section]]:
    """Split a Markdown body into sections. Returns (h1_title, sections).

    '#' lines inside fenced code blocks are not headings. Text before the first
    sub-heading is kept as an '(introduction)' section when it is non-empty.
    """
    title = ""
    sections: List[Section] = []
    stack: List[Tuple[int, str]] = []
    cur_heading, cur_level, cur_path = "(introduction)", 0, []
    buf: List[str] = []
    in_fence = False

    def flush():
        text = "\n".join(buf).strip("\n")
        if text.strip():
            sections.append(Section(cur_heading, cur_level, list(cur_path), text.strip()))
        buf.clear()

    for line in body.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue
        m = None if in_fence else HEADING_RE.match(line)
        if not m:
            buf.append(line)
            continue
        level, heading = len(m.group(1)), m.group(2).strip()
        if level == 1 and not title:
            flush()
            title = heading
            stack = [(1, heading)]
            cur_heading, cur_level, cur_path = "(introduction)", 1, [heading]
            continue
        flush()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        cur_heading, cur_level, cur_path = heading, level, [h for _, h in stack]
    flush()
    return title, sections


def split_blocks(text: str) -> List[str]:
    """Split on blank lines into paragraph/list/table/code blocks (fences stay whole)."""
    blocks, buf, in_fence = [], [], False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        if not in_fence and not line.strip():
            if buf:
                blocks.append("\n".join(buf).strip())
                buf = []
            continue
        buf.append(line)
    if buf:
        blocks.append("\n".join(buf).strip())
    return [b for b in blocks if b]


def _split_long_block(block: str, max_chars: int) -> List[str]:
    """Split one oversize block without cutting mid-sentence (or mid-table-row)."""
    lines = block.splitlines()
    if len(lines) >= 3 and all(l.lstrip().startswith("|") for l in lines):
        header, rows = lines[:2], lines[2:]
        parts, cur = [], list(header)
        for row in rows:
            if len("\n".join(cur + [row])) > max_chars and len(cur) > 2:
                parts.append("\n".join(cur))
                cur = list(header)
            cur.append(row)
        parts.append("\n".join(cur))
        return parts
    units = SENTENCE_RE.split(block) if "\n" not in block else [l for l in lines if l.strip()]
    parts, cur = [], ""
    for unit in units:
        while len(unit) > max_chars:                       # pathological: no boundary available
            cut = unit.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if cur:
                parts.append(cur.strip())
                cur = ""
            parts.append(unit[:cut].strip())
            unit = unit[cut:].strip()
        joiner = "\n" if "\n" in block else " "
        if cur and len(cur) + len(joiner) + len(unit) > max_chars:
            parts.append(cur.strip())
            cur = unit
        else:
            cur = (cur + joiner + unit) if cur else unit
    if cur.strip():
        parts.append(cur.strip())
    return parts


def pack_blocks(blocks: Sequence[str], max_chars: int) -> List[str]:
    """Greedily pack whole blocks into parts <= max_chars; split a block only if it alone exceeds it."""
    parts, cur = [], ""
    for block in blocks:
        pieces = [block] if len(block) <= max_chars else _split_long_block(block, max_chars)
        for piece in pieces:
            if cur and len(cur) + 2 + len(piece) > max_chars:
                parts.append(cur)
                cur = piece
            else:
                cur = (cur + "\n\n" + piece) if cur else piece
    if cur:
        parts.append(cur)
    return parts


# ----------------------------------------------------------------------------------
# Document -> chunks
# ----------------------------------------------------------------------------------
def infer_doc_id(meta: Dict[str, str], source_path: str) -> str:
    if meta.get("document_id"):
        return meta["document_id"].strip().upper()
    name = re.split(r"[\\/]", source_path)[-1]
    m = DOC_ID_FROM_NAME_RE.match(name)
    return m.group(1).upper() if m else re.sub(r"\.[^.]+$", "", name) or "UNKNOWN"


def chunk_document(text: str, source_path: str, config: Optional[ChunkingConfig] = None) -> List[Chunk]:
    """Chunk one document (Markdown with optional front matter, or plain text)."""
    cfg = config or ChunkingConfig()
    meta, body = parse_front_matter(text)
    h1, sections = parse_sections(body)
    doc_id = infer_doc_id(meta, source_path)
    title = meta.get("title") or h1 or re.sub(r"\.[^.]+$", "", re.split(r"[\\/]", source_path)[-1])
    if not sections and body.strip():
        sections = [Section("(document)", 0, [], body.strip())]
    elif not h1 and all(s.level == 0 for s in sections):   # plain text, no headings at all
        for s in sections:
            s.heading = "(document)"
    keep_meta = {k: meta[k] for k in METADATA_KEYS if k in meta}

    chunks: List[Chunk] = []
    seen_in_doc = set()
    for sec in sections:
        parts = pack_blocks(split_blocks(sec.text), cfg.max_chars)
        parts = [p for p in parts if p.strip()]
        for pi, part in enumerate(parts):
            h = content_hash(part)
            if (h, sec.heading) in seen_in_doc:           # exact repeat inside one document
                continue
            seen_in_doc.add((h, sec.heading))
            header = f"{title} | {sec.heading}\n" if cfg.contextual_header else ""
            slug = re.sub(r"[^a-z0-9]+", "-", sec.heading.lower()).strip("-") or "section"
            chunks.append(Chunk(
                chunk_id=f"{doc_id}#{len(chunks):02d}-{slug}",
                doc_id=doc_id, doc_ids=[doc_id], title=title, section=sec.heading,
                heading_path=sec.path, part_index=pi, n_parts=len(parts),
                text=part, embed_text=header + part, content_hash=h, char_len=len(part),
                source_path=source_path, metadata=dict(keep_meta)))
    return chunks


def annotate_shared(chunks: List[Chunk], min_docs: int = 2) -> Dict[str, List[str]]:
    """Mark chunks whose exact body occurs in >= min_docs distinct documents. Returns hash -> doc_ids."""
    owners: Dict[str, List[str]] = {}
    for c in chunks:
        owners.setdefault(c.content_hash, [])
        if c.doc_id not in owners[c.content_hash]:
            owners[c.content_hash].append(c.doc_id)
    for c in chunks:
        n = len(owners[c.content_hash])
        c.shared_across = n
        c.is_shared = n >= min_docs
    return owners


def collapse_shared(chunks: List[Chunk], owners: Dict[str, List[str]]) -> List[Chunk]:
    """Keep ONE canonical chunk per shared body and record every source document in ``doc_ids``.

    The canonical chunk is document-neutral (no title in embed_text) so it is not
    attributed to an arbitrary document. No source document ID is lost.
    """
    out, done = [], set()
    for c in chunks:
        if not c.is_shared:
            out.append(c)
            continue
        if c.content_hash in done:
            continue
        done.add(c.content_hash)
        neutral = Chunk(**{**c.to_dict(),
                           "chunk_id": f"SHARED#{c.content_hash[:10]}-{re.sub(r'[^a-z0-9]+', '-', c.section.lower()).strip('-')}",
                           "doc_id": "(shared)", "doc_ids": sorted(owners[c.content_hash]),
                           "title": "(shared across documents)",
                           "embed_text": f"{c.section}\n{c.text}"})
        out.append(neutral)
    return out


def chunk_corpus(documents: Iterable[Tuple[str, str]], config: Optional[ChunkingConfig] = None
                 ) -> Tuple[List[Chunk], dict]:
    """documents: iterable of (source_path, text). Returns (chunks, report)."""
    cfg = config or ChunkingConfig()
    chunks: List[Chunk] = []
    n_docs = 0
    for path, text in documents:
        n_docs += 1
        chunks.extend(chunk_document(text, path, cfg))
    owners = annotate_shared(chunks, cfg.shared_min_docs)
    before = len(chunks)
    shared_chunks = sum(c.is_shared for c in chunks)
    if cfg.dedupe == "collapse":
        chunks = collapse_shared(chunks, owners)
    elif cfg.dedupe != "flag":
        raise ValueError("dedupe must be 'flag' or 'collapse'")
    report = {"documents": n_docs, "chunks_before_dedupe": before, "chunks": len(chunks),
              "shared_chunks_flagged": shared_chunks,
              "shared_unique_bodies": sum(1 for h, d in owners.items() if len(d) >= cfg.shared_min_docs),
              "mean_chars": round(sum(c.char_len for c in chunks) / max(1, len(chunks)), 1),
              "max_chars_seen": max((c.char_len for c in chunks), default=0),
              "dedupe": cfg.dedupe, "max_chars": cfg.max_chars}
    return chunks, report


# ----------------------------------------------------------------------------------
# Baseline (existing repository chunker), reproduced for A/B comparison
# ----------------------------------------------------------------------------------
def baseline_split(text: str, chunk_size: int = 500, overlap: int = 80) -> List[str]:
    """Behaviour-identical copy of backend/ingestion.py:split_into_chunks (verified by a unit test)."""
    text = " ".join(text.split())
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def baseline_chunk_corpus(documents: Iterable[Tuple[str, str]]) -> Tuple[List[Chunk], dict]:
    """Chunker 'A': what the current ingestion would produce for raw Markdown (front matter included)."""
    chunks: List[Chunk] = []
    n_docs = 0
    for path, text in documents:
        n_docs += 1
        meta, _ = parse_front_matter(text)
        doc_id = infer_doc_id(meta, path)
        keep_meta = {k: meta[k] for k in METADATA_KEYS if k in meta}
        parts = baseline_split(text)
        for i, p in enumerate(parts):
            chunks.append(Chunk(chunk_id=f"{doc_id}#{i:02d}", doc_id=doc_id, doc_ids=[doc_id],
                                title=meta.get("title", ""), section="", heading_path=[],
                                part_index=i, n_parts=len(parts), text=p, embed_text=p,
                                content_hash=content_hash(p), char_len=len(p), source_path=path,
                                metadata=dict(keep_meta)))
    owners = annotate_shared(chunks, 2)
    return chunks, {"documents": n_docs, "chunks_before_dedupe": len(chunks), "chunks": len(chunks),
                    "shared_chunks_flagged": sum(c.is_shared for c in chunks),
                    "shared_unique_bodies": sum(1 for d in owners.values() if len(d) >= 2),
                    "mean_chars": round(sum(c.char_len for c in chunks) / max(1, len(chunks)), 1),
                    "max_chars_seen": max((c.char_len for c in chunks), default=0),
                    "dedupe": "none", "max_chars": 500}


# ----------------------------------------------------------------------------------
# Quality measure: are source paragraphs preserved whole?
# ----------------------------------------------------------------------------------
def paragraph_integrity(documents: Sequence[Tuple[str, str]], chunks: Sequence[Chunk]) -> dict:
    """How often are source paragraphs preserved whole inside one chunk of their own document?

    * ``intact_rate``: over ALL body paragraphs (headings excluded).
    * ``unique_intact_rate``: only over paragraphs whose text occurs in exactly one document. These carry the
      document-specific policy content; shared boilerplate paragraphs are excluded.
    Whitespace is normalised on both sides so the measure is fair for every chunker. Chunks are looked up by
    ``doc_ids`` so collapsed shared chunks still count for every owning document.
    """
    by_doc: Dict[str, List[str]] = {}
    for c in chunks:
        for d in c.doc_ids:
            by_doc.setdefault(d, []).append(normalize_ws(c.text))
    parsed = []
    para_docs: Dict[str, set] = {}
    for path, text in documents:
        meta, body = parse_front_matter(text)
        doc_id = infer_doc_id(meta, path)
        _, secs = parse_sections(body)
        paras = [normalize_ws(b) for s in secs for b in split_blocks(s.text)]
        parsed.append((doc_id, paras))
        for p in paras:
            para_docs.setdefault(p, set()).add(doc_id)
    total = intact = u_total = u_intact = doc_all_intact = 0
    for doc_id, paras in parsed:
        ok = [any(p in ct for ct in by_doc.get(doc_id, [])) for p in paras]
        total += len(paras)
        intact += sum(ok)
        for p, good in zip(paras, ok):
            if len(para_docs[p]) == 1:
                u_total += 1
                u_intact += good
        doc_all_intact += all(ok) if paras else True
    return {"paragraphs": total, "intact": intact, "intact_rate": round(intact / max(1, total), 4),
            "unique_paragraphs": u_total, "unique_intact": u_intact,
            "unique_intact_rate": round(u_intact / max(1, u_total), 4),
            "documents": len(documents), "documents_fully_intact": doc_all_intact}
