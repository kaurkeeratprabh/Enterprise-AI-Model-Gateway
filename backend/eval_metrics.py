"""Retrieval metrics (pure Python). Relevance is defined at DOCUMENT level.

Input is the ranked list of retrieved CHUNKS (top-K chunks, best first); each chunk lists its
source document(s) in ``doc_ids``. Conventions (stated so reports are unambiguous):

* Recall@K    = |gold docs found in the top-K chunks| / |gold docs|
* Hit@K       = 1 if at least one gold doc is found in the top-K chunks
* Precision@K = |distinct gold docs found in top-K chunks| / K   (bounded by |gold|/K)
* MRR         = 1 / (chunk rank of the first chunk from any gold doc), 0 if none in the list
* nDCG@K      = binary gains, a gold doc gains only at its FIRST chunk (repeat chunks of the same
                doc add nothing), ideal ranking puts each gold doc once at the top
* distinct_docs@K = number of different source documents among the top-K chunks (diversity)
* duplicate_chunks@K = chunks in the top-K whose text is identical to a higher-ranked one
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence, Set


def _docs(chunk) -> Sequence[str]:
    return chunk.doc_ids


def hit_at_k(chunks: Sequence, gold: Set[str], k: int) -> float:
    return 1.0 if any(set(_docs(c)) & gold for c in chunks[:k]) else 0.0


def recall_at_k(chunks: Sequence, gold: Set[str], k: int) -> float:
    if not gold:
        raise ValueError("recall requires at least one gold document")
    found = {d for c in chunks[:k] for d in _docs(c)} & gold
    return len(found) / len(gold)


def precision_at_k(chunks: Sequence, gold: Set[str], k: int) -> float:
    found = {d for c in chunks[:k] for d in _docs(c)} & gold
    return len(found) / k


def mrr(chunks: Sequence, gold: Set[str]) -> float:
    for rank, c in enumerate(chunks, 1):
        if set(_docs(c)) & gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(chunks: Sequence, gold: Set[str], k: int) -> float:
    if not gold:
        raise ValueError("nDCG requires at least one gold document")
    seen: Set[str] = set()
    dcg = 0.0
    for rank, c in enumerate(chunks[:k], 1):
        new = (set(_docs(c)) & gold) - seen
        if new:
            seen |= new
            dcg += len(new) / math.log2(rank + 1)    # a multi-doc chunk can reveal several gold docs
    ideal_n = min(len(gold), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_n + 1))
    return min(1.0, dcg / idcg)


def distinct_docs_at_k(chunks: Sequence, k: int) -> int:
    return len({c.doc_ids[0] for c in chunks[:k]})


def duplicate_chunks_at_k(chunks: Sequence, k: int) -> int:
    seen, dup = set(), 0
    for c in chunks[:k]:
        if c.content_hash in seen:
            dup += 1
        seen.add(c.content_hash)
    return dup


def dept_hit_at_k(chunks: Sequence, department: str, k: int) -> float:
    return 1.0 if any(c.metadata.get("department") == department for c in chunks[:k]) else 0.0


def mean(values: Iterable[float]) -> float:
    v = list(values)
    return sum(v) / len(v) if v else float("nan")


def percentile(values: Sequence[float], p: float) -> float:
    v = sorted(values)
    if not v:
        return float("nan")
    pos = (len(v) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)
