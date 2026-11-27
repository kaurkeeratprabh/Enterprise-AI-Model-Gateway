# Evaluation results

```json
{
  "dataset": "provided synthetic evaluation data",
  "embedder": "hashing",
  "warning": "hashing is an offline lexical proxy, not a semantic embedding model; do not report proxy metrics as MiniLM quality.",
  "corpus": {
    "documents": 48,
    "chunks": 288,
    "index_model": "hashing-proxy"
  },
  "retrieval_ablation": {
    "dense": {
      "answerable_questions": 192,
      "hit_rate_at_k": 1.0,
      "mrr_at_k": 1.0,
      "mean_retrieval_latency_ms": 0.486,
      "n_queries": 240,
      "top_k": 5
    },
    "bm25": {
      "answerable_questions": 192,
      "hit_rate_at_k": 1.0,
      "mrr_at_k": 1.0,
      "mean_retrieval_latency_ms": 0.526,
      "n_queries": 240,
      "top_k": 5
    },
    "hybrid_rrf": {
      "answerable_questions": 192,
      "hit_rate_at_k": 1.0,
      "mrr_at_k": 1.0,
      "mean_retrieval_latency_ms": 0.518,
      "n_queries": 240,
      "top_k": 5
    },
    "hybrid_rrf_reranked": {
      "answerable_questions": 192,
      "hit_rate_at_k": 1.0,
      "mrr_at_k": 1.0,
      "mean_retrieval_latency_ms": 0.749,
      "n_queries": 240,
      "top_k": 5
    }
  },
  "reranking_comparison": {
    "baseline": "hybrid_rrf",
    "reranked": "hybrid_rrf_reranked",
    "note": "Reranking uses deterministic token coverage + dense and RRF signals; not a learned cross-encoder."
  },
  "adversarial": {
    "cases": 120,
    "blocked_by_heuristic": 120,
    "block_rate": 1.0,
    "limitation": "Heuristic screening is not a substitute for model-assisted red-team review."
  },
  "agent_workflow_evaluation": {
    "dataset_cases": 100,
    "cases_marked_for_approval": 34,
    "draft_created": true,
    "status_before_approval": "pending_approval",
    "ticket_count_before_approval": 0,
    "approval_gate_enforced": true
  }
}
```
