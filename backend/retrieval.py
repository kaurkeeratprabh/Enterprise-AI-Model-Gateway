"""Dense + BM25 + Reciprocal Rank Fusion retrieval with duplicate and diversity handling.

* Keeps the project's NumPy vector approach (decision D1): vectors live in one in-memory matrix.
* Works with any object that has ``encode(list[str]) -> np.ndarray`` (L2-normalised rows).
  ``SentenceTransformerEmbedder`` is the real model (all-MiniLM-L6-v2, 384-d).
  ``HashingEmbedder`` is an offline lexical PROXY used for tests / CI only; numbers produced with
  it must never be reported as MiniLM results.
* ``backend/vector_search.py`` and its ``search()`` API are untouched; this is an additive module.
* Metadata filters (department, access_level, status ...) are applied BEFORE ranking, so a
  restricted chunk can never occupy a slot in any ranking.
* Nothing is dropped silently: duplicates and diversity-demoted chunks are listed in
  ``SearchResponse.diagnostics``.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384

STOPWORDS = frozenset(
    "a an the of to in on for and or is are be been was were what which who how when where why can could "
    "should would must do does did if it its this that these those by with as at from before after into "
    "than then there their they them you your i we our".split())
TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str, drop_stop: bool = False) -> List[str]:
    toks = TOKEN_RE.findall(text.lower())
    return [t for t in toks if t not in STOPWORDS] if drop_stop else toks


# ----------------------------------------------------------------------------------
# Embedders
# ----------------------------------------------------------------------------------
class SentenceTransformerEmbedder:
    """Real embedding model. Lazy import so the module works without torch installed."""

    def __init__(self, model_name: str = EMBED_MODEL_NAME, expected_dim: Optional[int] = EMBED_DIM):
        from sentence_transformers import SentenceTransformer  # noqa: WPS433
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        probe = self.model.encode(["dimension probe"], normalize_embeddings=True)
        self.dim = int(probe.shape[1])
        if expected_dim is not None and self.dim != expected_dim:
            raise ValueError(f"{model_name} produced {self.dim}-d vectors, expected {expected_dim}")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False),
                          dtype=np.float32)


class HashingEmbedder:
    """Deterministic offline lexical proxy (hashed TF-IDF-like bag of words). TEST/CI ONLY."""
    is_proxy = True

    def __init__(self, dim: int = 384):
        self.dim, self.model_name = dim, "hashing-proxy"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, text in enumerate(texts):
            for tok in tokenize(text, drop_stop=True):
                h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "little")
                out[r, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


# ----------------------------------------------------------------------------------
# BM25 (Lucene-style non-negative IDF, k1=1.5, b=0.75) with an inverted index
# ----------------------------------------------------------------------------------
class BM25:
    def __init__(self, token_lists: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.n = k1, b, len(token_lists)
        self.doc_len = np.array([len(t) for t in token_lists], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        self.postings: Dict[str, List[tuple]] = defaultdict(list)
        for i, toks in enumerate(token_lists):
            for term, tf in Counter(toks).items():
                self.postings[term].append((i, tf))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float64)
        if not self.n:
            return s
        for term in set(query_tokens):
            for i, tf in self.postings.get(term, ()):
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                s[i] += self.idf[term] * tf * (self.k1 + 1) / norm
        return s


# ----------------------------------------------------------------------------------
# Fusion
# ----------------------------------------------------------------------------------
def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60,
             weights: Optional[Sequence[float]] = None) -> List[int]:
    """Reciprocal Rank Fusion. Ties are broken by index so results are deterministic."""
    if k < 1:
        raise ValueError("rrf k must be >= 1")
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking is required")
    score: Dict[int, float] = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        for rank, idx in enumerate(ranking, 1):
            score[idx] += w / (k + rank)
    return sorted(score, key=lambda i: (-score[i], i))


# ----------------------------------------------------------------------------------
# Search API
# ----------------------------------------------------------------------------------
Filters = Union[None, Dict[str, Union[str, Sequence[str]]], Callable[[object], bool]]


@dataclass(frozen=True)
class DiversityConfig:
    """Limit how many chunks of ONE document may occupy the top-k.

    max_per_doc : chunks of the same document allowed before further ones are demoted.
    backfill    : if True, demoted chunks refill remaining slots (in rank order) when there are not
                  enough distinct documents; top_k is then always filled, nothing relevant is lost.
                  If False, the result may contain fewer than top_k chunks.
    """
    max_per_doc: int = 1
    backfill: bool = True


@dataclass
class SearchResult:
    chunk: object
    rank: int
    score: float                       # fused/ranking score for the mode used
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    also_matches: List[str] = field(default_factory=list)   # doc IDs of identical-text duplicates grouped here
    note: str = ""                     # e.g. "backfilled after diversity demotion"


@dataclass
class SearchResponse:
    results: List[SearchResult]
    diagnostics: dict


class HybridIndex:
    MODES = ("dense", "bm25", "hybrid_rrf")

    def __init__(self, chunks: Sequence, embedder, index_field: str = "embed_text"):
        self.chunks = list(chunks)
        self.embedder = embedder
        texts = [getattr(c, index_field) for c in self.chunks]
        t0 = time.perf_counter()
        self.matrix = embedder.encode(texts) if texts else np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.encode_seconds = time.perf_counter() - t0
        if len(self.chunks) and self.matrix.shape[0] != len(self.chunks):
            raise ValueError("embedder returned a different number of vectors than chunks")
        self.bm25 = BM25([tokenize(t) for t in texts])

    # -- filtering ------------------------------------------------------------------
    def _mask(self, filters: Filters) -> np.ndarray:
        if filters is None:
            return np.ones(len(self.chunks), dtype=bool)
        if callable(filters):
            return np.array([bool(filters(c)) for c in self.chunks], dtype=bool)

        def ok(c) -> bool:
            for key, wanted in filters.items():
                have = c.metadata.get(key) if key not in ("doc_id", "section", "title") else getattr(c, key)
                allowed = [wanted] if isinstance(wanted, str) else list(wanted)
                if have not in allowed:
                    return False
            return True
        return np.array([ok(c) for c in self.chunks], dtype=bool)

    # -- search ---------------------------------------------------------------------
    def search(self, query: str, mode: str = "hybrid_rrf", top_k: int = 5, filters: Filters = None,
               rrf_k: int = 60, weights: Sequence[float] = (1.0, 1.0),
               diversity: Optional[DiversityConfig] = None, dedupe_identical: bool = False,
               candidate_pool: int = 100) -> SearchResponse:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        t0 = time.perf_counter()
        mask = self._mask(filters)
        allowed = np.flatnonzero(mask)
        diag: dict = {"mode": mode, "top_k": top_k, "candidates_after_filter": int(len(allowed)),
                      "filtered_out": int(len(self.chunks) - len(allowed)), "diversity": None,
                      "identical_grouped": [], "demoted": [], "backfilled": []}
        if len(allowed) == 0 or not query.strip():
            diag["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            return SearchResponse([], diag)

        q = self.embedder.encode([query])[0]
        dense = self.matrix @ q
        bm = self.bm25.scores(tokenize(query, drop_stop=True))
        allowed_list = allowed.tolist()
        d_rank = sorted(allowed_list, key=lambda i: (-dense[i], i))
        b_rank = [i for i in sorted(allowed_list, key=lambda i: (-bm[i], i)) if bm[i] > 0]

        if mode == "dense":
            ranking, score_of = d_rank, {i: float(dense[i]) for i in d_rank}
        elif mode == "bm25":
            b_set = set(b_rank)                 # zero-score chunks follow, in dense order, so top_k can fill
            ranking = b_rank + [i for i in d_rank if i not in b_set]
            score_of = {i: float(bm[i]) for i in ranking}
        else:
            ranking = rrf_fuse([d_rank[:candidate_pool], b_rank[:candidate_pool]], k=rrf_k, weights=weights)
            score_of = defaultdict(float)
            for w, rk in zip(weights, (d_rank[:candidate_pool], b_rank[:candidate_pool])):
                for r, i in enumerate(rk, 1):
                    score_of[i] += w / (rrf_k + r)
            # chunks outside both candidate pools can never matter for top_k <= pool; keep order stable
        selected = self._select(ranking, top_k, diversity, dedupe_identical, diag)
        results = []
        for rank, (idx, also, note) in enumerate(selected, 1):
            results.append(SearchResult(chunk=self.chunks[idx], rank=rank, score=float(score_of.get(idx, 0.0)),
                                        dense_score=float(dense[idx]), bm25_score=float(bm[idx]),
                                        also_matches=also, note=note))
        docs = [c for r in results for c in [r.chunk.doc_ids[0]]]
        diag["distinct_docs_in_top_k"] = len(set(docs))
        diag["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        return SearchResponse(results, diag)

    # -- duplicate + diversity selection ---------------------------------------------
    def _select(self, ranking, top_k, diversity, dedupe_identical, diag):
        """Pick top_k chunks. Returns [(chunk_idx, also_matches, note)].

        Pass 1 walks the ranking: skips identical-text repeats of an already chosen chunk (recorded, not
        lost), and defers chunks of a document that already holds ``max_per_doc`` slots.
        Pass 2 (backfill) refills empty slots from the deferred chunks in rank order.
        Pass 3 attaches ALL remaining identical-text matches (anywhere in the ranking) to the chosen chunk.
        """
        chosen: List[tuple] = []
        seen_hash: Dict[str, int] = {}
        per_doc: Counter = Counter()
        deferred: List[int] = []
        if diversity is not None:
            diag["diversity"] = {"max_per_doc": diversity.max_per_doc, "backfill": diversity.backfill}
        for idx in ranking:
            if len(chosen) >= top_k:
                break
            c = self.chunks[idx]
            if dedupe_identical and c.content_hash in seen_hash:
                continue                                    # grouped in pass 3
            key = c.doc_ids[0]
            if diversity is not None and per_doc[key] >= diversity.max_per_doc:
                deferred.append(idx)
                diag["demoted"].append({"chunk_id": c.chunk_id, "doc_id": key,
                                        "reason": f"document already holds {diversity.max_per_doc} slot(s)"})
                continue
            per_doc[key] += 1
            seen_hash[c.content_hash] = len(chosen)
            chosen.append((idx, [], ""))
        if diversity is not None and diversity.backfill and len(chosen) < top_k:
            for idx in deferred:
                if len(chosen) >= top_k:
                    break
                c = self.chunks[idx]
                if dedupe_identical and c.content_hash in seen_hash:
                    continue
                seen_hash[c.content_hash] = len(chosen)
                chosen.append((idx, [], "backfilled after diversity demotion"))
                diag["backfilled"].append(c.chunk_id)
        diag["demoted"] = [d for d in diag["demoted"] if d["chunk_id"] not in set(diag["backfilled"])]
        if dedupe_identical:
            chosen_idx = {i for i, _, _ in chosen}
            for idx in ranking:
                c = self.chunks[idx]
                pos = seen_hash.get(c.content_hash)
                if pos is None or idx in chosen_idx:
                    continue
                owner_idx, also, _ = chosen[pos]
                for d in c.doc_ids:
                    if d not in also and d not in self.chunks[owner_idx].doc_ids:
                        also.append(d)
                diag["identical_grouped"].append({"chunk_id": c.chunk_id,
                                                  "grouped_under": self.chunks[owner_idx].chunk_id})
        return chosen
