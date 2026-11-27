"""Two least-privilege workflows. Mutations are staged and require explicit confirmation."""
from __future__ import annotations
import time, uuid, json, os
from pathlib import Path
from threading import RLock
from .telemetry import telemetry
class ToolRegistry:
    def __init__(self):
        self.pending={}; self.tickets=[]; self.lock=RLock()
        self.path=Path(os.getenv("TOOL_STATE_FILE","data/telemetry/tool_state.json"))
        try:
            saved=json.loads(self.path.read_text(encoding="utf-8"))
            self.pending=saved.get("pending",{}); self.tickets=saved.get("tickets",[])
        except (OSError,ValueError,TypeError):
            pass
    def _persist(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"pending":self.pending,"tickets":self.tickets},indent=2),encoding="utf-8")
        tmp.replace(self.path)
    def list_tools(self):
        return [
          {"name":"search_policy","class":"read_only","description":"Search accessible company policy and procedure documents."},
          {"name":"draft_it_ticket","class":"state_change","description":"Prepare an IT ticket; no ticket is created until approved."}
        ]
    def search_policy(self, query, rag_search, user):
        if not isinstance(query,str) or not 3 <= len(query) <= 500: raise ValueError("query must be 3-500 characters")
        hits=rag_search(query,user,top_k=4)
        return {"results":[{"doc_id":h["doc_id"],"title":h["title"],"snippet":h["snippet"],"score":h["score"]} for h in hits]}
    def draft_it_ticket(self, title, description, user):
        if user.get("role") not in ("employee","admin"): raise PermissionError("Authenticated employee role required.")
        if not isinstance(title,str) or not 5 <= len(title.strip()) <= 120: raise ValueError("title must be 5-120 characters")
        if not isinstance(description,str) or not 10 <= len(description.strip()) <= 2000: raise ValueError("description must be 10-2000 characters")
        if any(x in (title+description).lower() for x in ("password is","api_key=","token=")): raise ValueError("Potential secret detected.")
        item={"approval_id":uuid.uuid4().hex,"status":"pending_approval","tool":"create_it_ticket",
              "requested_by":user.get("username"),"title":title.strip(),"description":description.strip(),"created_at":time.time()}
        with self.lock: self.pending[item["approval_id"]]=item; self._persist()
        telemetry.record("tool_staged",tool="create_it_ticket",actor=user.get("username"))
        return {"message":"Ticket draft prepared. No ticket has been created.","approval_required":True,"request":item}
    def approve(self, approval_id, user):
        if user.get("role")!="admin": raise PermissionError("Only an administrator may approve ticket creation.")
        with self.lock:
            item=self.pending.get(approval_id)
            if not item: raise KeyError("Pending approval not found.")
            if item["status"]!="pending_approval": raise ValueError("Approval is no longer pending.")
            item={**item,"status":"approved","approved_by":user.get("username"),"approved_at":time.time()}
            self.pending[approval_id]=item; self.tickets.append(item); self._persist()
        telemetry.record("tool_approved",tool="create_it_ticket",actor=user.get("username"))
        return item
    def pending_approvals(self):
        with self.lock: return [dict(x) for x in self.pending.values() if x["status"]=="pending_approval"]
tools=ToolRegistry()
