"""Additive v2 application; keeps Phase 0/1 compatibility files unchanged."""
import os
from pathlib import Path
from fastapi import FastAPI,Depends,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from .auth_v2 import login_user,get_current_user,require_admin
from .kb.api import router as kb_router
from .auth import get_current_user as legacy_get_user,require_admin as legacy_require_admin
from .model_gateway_v2 import gateway
from .enterprise.rag import rag
from .enterprise.telemetry import telemetry
from .enterprise.tools import tools
app=FastAPI(title="Enterprise AI Model Gateway",description="Secure local-first hybrid GenAI platform",version="2.0.0")
origins=[x.strip() for x in os.getenv("CORS_ORIGINS","http://localhost:8000,http://127.0.0.1:8000").split(",") if x.strip()]
app.add_middleware(CORSMiddleware,allow_origins=origins,allow_credentials=True,allow_methods=["GET","POST","PATCH","DELETE"],allow_headers=["Authorization","Content-Type","X-Trace-ID"])
# Phase 1 admin routers retain their dependency objects; map them to the hardened v2 token verifier.
app.dependency_overrides[legacy_get_user]=get_current_user
app.dependency_overrides[legacy_require_admin]=require_admin
app.include_router(kb_router)
class LoginRequest(BaseModel): username:str; password:str
class AskRequest(BaseModel):
    question:str=Field(min_length=2,max_length=2000); top_k:int=Field(default=5,ge=1,le=10); department:str|None=None
class SearchRequest(BaseModel):
    query:str=Field(min_length=2,max_length=2000); top_k:int=Field(default=5,ge=1,le=10); department:str|None=None
class GenerateRequest(BaseModel): prompt:str=Field(min_length=1,max_length=5000); model:str|None=None; route:str="local"
class TicketDraft(BaseModel): title:str=Field(min_length=5,max_length=120); description:str=Field(min_length=10,max_length=2000)
class ApprovalRequest(BaseModel): approval_id:str=Field(min_length=10,max_length=64)
class FeedbackRequest(BaseModel):
    trace_id:str=Field(min_length=8,max_length=64); rating:int=Field(ge=1,le=5); comment:str|None=Field(default=None,max_length=1000)
@app.get("/")
def root():return {"message":"Enterprise AI Model Gateway is running.","version":"2.0.0"}
@app.post("/login")
def login(req:LoginRequest):return login_user(req.username,req.password)
@app.get("/me")
def me(user=Depends(get_current_user)):return {"username":user["username"],"role":user["role"]}
@app.get("/health")
def health():
    try:models=gateway.list_models(); status="online"
    except HTTPException:models=[];status="offline"
    return {"application":"online","ollama":status,"models":models,"routing":"local-first","version":"2.0.0"}
@app.get("/models")
def models(user=Depends(get_current_user)):return {"models":gateway.list_models()}
@app.post("/generate")
def generate(req:GenerateRequest,user=Depends(get_current_user)):
    if req.route=="cloud" and user["role"]!="admin":raise HTTPException(403,"Only administrators may select cloud routing.")
    allowed=set(os.getenv("ALLOWED_LOCAL_MODELS","qwen2.5:1.5b,llama3.2:1b").split(","))
    if req.route!="cloud" and req.model and req.model not in allowed:raise HTTPException(400,"Local model is not allowlisted.")
    return {**gateway.generate(req.prompt,req.model,req.route),"route":req.route}
@app.post("/ask")
def ask(req:AskRequest,user=Depends(get_current_user)):return rag.answer(req.question,user,gateway,req.top_k,req.department)
@app.post("/search")
def search(req:SearchRequest,user=Depends(get_current_user)):
    hits,diag=rag.retrieve(req.query,user,req.top_k,req.department);return {"results":hits,"diagnostics":diag}
@app.get("/tools")
def list_tools(user=Depends(get_current_user)):return {"tools":tools.list_tools()}
@app.post("/tools/search-policy")
def search_policy(req:SearchRequest,user=Depends(get_current_user)):
    return tools.search_policy(req.query,lambda q,u,top_k:rag.retrieve(q,u,top_k)[0],user)
@app.post("/tools/draft-it-ticket")
def draft_ticket(req:TicketDraft,user=Depends(get_current_user)):
    try:return tools.draft_it_ticket(req.title,req.description,user)
    except (ValueError,PermissionError) as e:raise HTTPException(400,str(e))
@app.get("/admin/approvals")
def approvals(user=Depends(require_admin)):return {"pending":tools.pending_approvals()}
@app.post("/admin/approvals/approve")
def approve(req:ApprovalRequest,user=Depends(require_admin)):
    try:return tools.approve(req.approval_id,user)
    except KeyError as e:raise HTTPException(404,str(e))
    except ValueError as e:raise HTTPException(409,str(e))
@app.get("/admin/tools/tickets")
def approved_tickets(user=Depends(require_admin)):return {"tickets":list(tools.tickets)}
@app.get("/admin/observability")
def observability(user=Depends(require_admin)):return telemetry.snapshot()
@app.get("/admin/system")
def system(user=Depends(require_admin)):return {"knowledge_base":rag.kb.stats(),"index":rag.kb.index_status(),"telemetry":telemetry.snapshot()}
@app.post("/admin/ingest")
def ingest(user=Depends(require_admin)):
    try:return rag.ingest_corpus()
    except Exception:raise HTTPException(500,"Corpus ingestion failed; inspect server logs.")
@app.post("/feedback")
def feedback(req:FeedbackRequest,user=Depends(get_current_user)):
    telemetry.record("feedback",trace_id=req.trace_id,actor=user["username"],rating=req.rating,comment=req.comment or "")
    return {"status":"recorded"}
front=Path(__file__).resolve().parent.parent/"frontend_v2"
if front.exists():app.mount("/app",StaticFiles(directory=str(front),html=True),name="frontend")
