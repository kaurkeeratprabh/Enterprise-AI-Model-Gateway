"""Live model-backed RAG evaluation. Requires a running Ollama model and populated KB."""
from __future__ import annotations
import argparse,csv,json,os,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
def norm(s):return set(re.findall(r"[a-z0-9]+",s.lower()))
def f1(pred,ref):
    p,r=norm(pred),norm(ref)
    if not p or not r:return 0.0
    overlap=len(p&r); precision=overlap/len(p); recall=overlap/len(r)
    return 2*precision*recall/(precision+recall) if precision+recall else 0.0
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset",default=str(ROOT/"data/evaluation/rag_qa_ground_truth_240.csv"))
    ap.add_argument("--output",default=str(ROOT/"reports/evaluation/live_generation_results.json"))
    ap.add_argument("--model",default=None)
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    from backend.enterprise.rag import rag
    from backend.model_gateway_v2 import gateway
    with open(args.dataset,encoding="utf-8-sig") as f: cases=list(csv.DictReader(f))
    if args.limit:cases=cases[:args.limit]
    user={"username":"evaluation","role":"employee"}
    class ModelOverride:
        def generate(self,prompt):return gateway.generate(prompt,args.model,"local")
    rows=[];abstain_correct=0;answerable_n=0;correct_cites=0;pred_cites=0;gold_cites=0;f1s=[]
    for c in cases:
        result=rag.answer(c["question"],user,ModelOverride(),top_k=5)
        expected=c.get("expected_source_document_id","").strip()
        is_answerable=c.get("answerable","").lower() in ("true","1")
        abstained=bool(result.get("abstained"))
        abstain_correct += (not abstained) if is_answerable else abstained
        if is_answerable:
            answerable_n+=1;f1s.append(f1(result.get("answer",""),c.get("reference_answer","")))
        citations={x["doc_id"] for x in result.get("citations",[])}
        if expected:gold_cites+=1
        pred_cites+=len(citations)
        if expected in citations:correct_cites+=1
        rows.append({"question_id":c.get("question_id"),"answerable":is_answerable,"abstained":abstained,
                     "expected_document":expected,"citations":sorted(citations),"token_f1":round(f1(result.get("answer",""),c.get("reference_answer","")),4) if is_answerable else None,
                     "trace_id":result.get("trace_id"),"latency_ms":result.get("latency_ms")})
    n=len(cases)
    report={"model":args.model or os.getenv("OLLAMA_MODEL","qwen2.5:1.5b"),"n":n,
      "abstention_accuracy":round(abstain_correct/max(1,n),4),
      "answerable_token_f1_mean":round(sum(f1s)/max(1,len(f1s)),4),
      "citation_precision":round(correct_cites/max(1,pred_cites),4),
      "citation_recall":round(correct_cites/max(1,gold_cites),4),
      "warning":"Token overlap is a lexical proxy for answer similarity, not a semantic judge or faithfulness proof.",
      "rows":rows}
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2))
if __name__=="__main__":main()
