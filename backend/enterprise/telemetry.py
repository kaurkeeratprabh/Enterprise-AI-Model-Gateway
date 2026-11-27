"""Minimal structured observability with in-process aggregates and JSONL audit events."""
from __future__ import annotations
import json, logging, os, threading, time, uuid
from collections import Counter, deque
from pathlib import Path
log=logging.getLogger("gateway.telemetry")
class Telemetry:
    def __init__(self, path=None):
        self.path=Path(path or os.getenv("TELEMETRY_FILE","data/telemetry/events.jsonl"))
        self.lock=threading.Lock(); self.events=deque(maxlen=5000); self.counts=Counter()
    def record(self, event, **fields):
        row={"trace_id":fields.pop("trace_id",uuid.uuid4().hex),"event":event,"timestamp":time.time(),**fields}
        with self.lock:
            self.events.append(row); self.counts[event]+=1
            try:
                self.path.parent.mkdir(parents=True,exist_ok=True)
                with self.path.open("a",encoding="utf-8") as f: f.write(json.dumps(row,default=str)+"\n")
            except OSError: log.exception("telemetry persistence failed")
        return row
    def snapshot(self):
        with self.lock:
            rows=list(self.events)
        asks=[r for r in rows if r["event"]=="ask"]
        lat=[r.get("latency_ms",0) for r in asks]
        lat.sort()
        def pct(p): return round(lat[min(len(lat)-1,int((len(lat)-1)*p))],2) if lat else 0
        citation_rate=round(sum(bool(r.get("citations")) for r in asks)/len(asks),3) if asks else 0
        feedback=[r.get("rating",0) for r in rows if r["event"]=="feedback"]
        fallback_count=sum(1 for r in rows if r["event"]=="model_fallback")
        alerts=[]
        if len(asks)>=10 and citation_rate<float(os.getenv("MIN_CITATION_RATE_ALERT","0.70")):
            alerts.append("citation_rate_below_threshold")
        if lat and pct(.95)>float(os.getenv("P95_LATENCY_ALERT_MS","30000")):
            alerts.append("p95_latency_above_threshold")
        if len(asks)>=10 and sum(bool(r.get("abstained")) for r in asks)/len(asks)>float(os.getenv("ABSTENTION_RATE_ALERT","0.65")):
            alerts.append("abstention_rate_above_threshold")
        return {"event_counts":dict(self.counts),"requests":len(asks),"avg_latency_ms":round(sum(lat)/len(lat),2) if lat else 0,
                "p50_latency_ms":pct(.50),"p95_latency_ms":pct(.95),"citation_rate":citation_rate,
                "abstentions":sum(bool(r.get("abstained")) for r in asks),"fallbacks":fallback_count,
                "feedback_count":len(feedback),"feedback_avg":round(sum(feedback)/len(feedback),2) if feedback else None,
                "quality_alerts":alerts,"recent_events":rows[-50:]}
telemetry=Telemetry()
