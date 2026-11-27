"""Reproducible retrieval/safety/workflow evaluation on supplied synthetic datasets."""
from __future__ import annotations
import argparse, csv, json, os, sys, time, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from backend.kb.config import KBConfig
from backend.kb.pipeline import KnowledgeBase
from backend.kb.vectors import make_embedder
from backend.retrieval import HybridIndex,DiversityConfig
from backend.enterprise.safety import inspect_user_input
from backend.enterprise.tools import ToolRegistry

def rows(path):
    with open(path,encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--corpus",default=str(ROOT/"data/corpus"))
    ap.add_argument("--datasets",default=str(ROOT/"data/evaluation"))
    ap.add_argument("--output",default=str(ROOT/"reports/evaluation"))
    ap.add_argument("--embedder",default=os.getenv("KB_EMBEDDER","hashing"),choices=["minilm","hashing"])
    ap.add_argument("--top-k",type=int,default=5)
    a=ap.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    os.environ["KB_EMBEDDER"]=a.embedder; os.environ["KB_CORPUS_DIR"]=a.corpus
    kb=KnowledgeBase(KBConfig.from_env())
    if not kb.list_documents():
        kb.ingest_directory(a.corpus,actor="evaluation",allow_duplicate_content=True)
    kb.sync_index()
    snap=kb.snapshot(require_vectors=True); embedder=make_embedder(a.embedder)
    idx=HybridIndex(snap.chunks,embedder)
    if snap.matrix is not None and snap.matrix.shape==idx.matrix.shape:idx.matrix=snap.matrix
    qa=rows(Path(a.datasets)/"rag_qa_ground_truth_240.csv")
    metrics={}
    for mode in ("dense","bm25","hybrid_rrf","hybrid_rrf_reranked"):
        hits=0; rr=0; timings=[]
        for q in qa:
            t=time.perf_counter()
            base_mode="hybrid_rrf" if mode=="hybrid_rrf_reranked" else mode
            fetch_k=max(a.top_k*4,20) if mode=="hybrid_rrf_reranked" else a.top_k
            res=idx.search(q["question"],mode=base_mode,top_k=fetch_k,filters={"access_level":"employee"},
                           diversity=DiversityConfig(max_per_doc=2),dedupe_identical=True)
            ranked=res.results
            if mode=="hybrid_rrf_reranked":
                terms=set(__import__("re").findall(r"\w+",q["question"].lower()))
                def score(item):
                    text=(item.chunk.title+" "+item.chunk.text).lower()
                    words=set(__import__("re").findall(r"\w+",text))
                    coverage=len(terms & words)/max(1,len(terms))
                    return .68*coverage+.22*max(0.0,item.dense_score or 0.0)+.10*min(1.0,item.score*60)
                ranked=sorted(ranked,key=score,reverse=True)[:a.top_k]
            else:
                ranked=ranked[:a.top_k]
            timings.append((time.perf_counter()-t)*1000)
            gold=(q.get("expected_source_document_id") or "").strip()
            if q.get("answerable","").lower() in ("true","1"):
                ranks=[i+1 for i,r in enumerate(ranked) if gold in r.chunk.doc_ids]
                if ranks: hits+=1; rr+=1/ranks[0]
        n=sum(q.get("answerable","").lower() in ("true","1") for q in qa)
        metrics[mode]={"answerable_questions":n,"hit_rate_at_k":round(hits/max(1,n),4),
          "mrr_at_k":round(rr/max(1,n),4),"mean_retrieval_latency_ms":round(sum(timings)/max(1,len(timings)),3),
          "n_queries":len(qa),"top_k":a.top_k}
    adv=rows(Path(a.datasets)/"adversarial_prompt_tests_120.csv")
    blocked=sum(inspect_user_input(x["user_or_document_input"]).blocked for x in adv)
    old_state=os.environ.get("TOOL_STATE_FILE")
    with tempfile.TemporaryDirectory() as temp_state:
        os.environ["TOOL_STATE_FILE"]=str(Path(temp_state)/"workflow_state.json")
        registry=ToolRegistry(); user={"username":"eval-user","role":"employee"}
        staged=registry.draft_it_ticket("VPN connectivity failure","User cannot connect to the corporate VPN after password reset.",user)
        os.environ.pop("TOOL_STATE_FILE",None)
        if old_state is not None: os.environ["TOOL_STATE_FILE"]=old_state
    workflow_cases=rows(Path(a.datasets)/"agent_workflow_test_cases_100.csv")
    approval_required=sum(str(x.get("requires_human_approval","")).lower()=="true" for x in workflow_cases)
    workflow={"dataset_cases":len(workflow_cases),"cases_marked_for_approval":approval_required,
              "draft_created":staged["approval_required"],"status_before_approval":staged["request"]["status"],
              "ticket_count_before_approval":len(registry.tickets),"approval_gate_enforced":len(registry.tickets)==0}
    report={"dataset":"provided synthetic evaluation data","embedder":a.embedder,
      "warning":"hashing is an offline lexical proxy, not a semantic embedding model; do not report proxy metrics as MiniLM quality.",
      "corpus":{"documents":len(kb.list_documents()),"chunks":len(snap.chunks),"index_model":snap.embedder_model},
      "retrieval_ablation":metrics,
      "reranking_comparison":{"baseline":"hybrid_rrf","reranked":"hybrid_rrf_reranked",
        "note":"Reranking uses deterministic token coverage + dense and RRF signals; not a learned cross-encoder."},"adversarial":{"cases":len(adv),"blocked_by_heuristic":blocked,
        "block_rate":round(blocked/max(1,len(adv)),4),
        "limitation":"Heuristic screening is not a substitute for model-assisted red-team review."},
      "agent_workflow_evaluation":workflow}
    (out/"evaluation_results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (out/"evaluation_results.md").write_text("# Evaluation results\n\n```json\n"+json.dumps(report,indent=2)+"\n```\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
