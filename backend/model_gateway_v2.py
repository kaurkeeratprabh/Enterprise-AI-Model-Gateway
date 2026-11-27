"""Provider-independent model gateway. Local Ollama is mandatory/default; cloud is opt-in."""
from __future__ import annotations
import os, requests
from abc import ABC, abstractmethod
from fastapi import HTTPException
from .enterprise.safety import redact_for_external
from .enterprise.telemetry import telemetry
class ModelProvider(ABC):
    name="abstract"
    @abstractmethod
    def generate(self,prompt,model=None): ...
class OllamaProvider(ModelProvider):
    name="ollama"
    def __init__(self):
        self.base_url=os.getenv("OLLAMA_URL","http://ollama:11434")
        self.default_model=os.getenv("OLLAMA_MODEL","qwen2.5:1.5b")
    def generate(self,prompt,model=None):
        selected=model or self.default_model
        try:
            r=requests.post(f"{self.base_url}/api/generate",json={"model":selected,"prompt":prompt,"stream":False,"options":{"temperature":0.1}},timeout=int(os.getenv("MODEL_TIMEOUT_SECONDS","180")))
            r.raise_for_status()
            return {"answer":r.json().get("response","").strip(),"model":selected,"provider":self.name}
        except requests.exceptions.ConnectionError: raise HTTPException(status_code=503,detail="Local Ollama is unavailable.")
        except requests.exceptions.Timeout: raise HTTPException(status_code=504,detail="Local model response timed out.")
        except requests.exceptions.RequestException: raise HTTPException(status_code=502,detail="Local model gateway request failed.")
    def list_models(self):
        try:
            r=requests.get(f"{self.base_url}/api/tags",timeout=5); r.raise_for_status()
            return [x["name"] for x in r.json().get("models",[])]
        except requests.exceptions.RequestException: raise HTTPException(status_code=503,detail="Could not retrieve local models.")
class OpenAICompatibleProvider(ModelProvider):
    name="cloud"
    def __init__(self):
        self.base=os.getenv("CLOUD_API_BASE","").rstrip("/")
        self.key=os.getenv("CLOUD_API_KEY","")
        self.model=os.getenv("CLOUD_MODEL","")
        if not (self.base and self.key and self.model): raise RuntimeError("Cloud provider configuration is incomplete.")
    def generate(self,prompt,model=None):
        import re
        if re.search(r"(?i)\b(confidential|restricted|secret|internal only)\b",prompt):
            raise HTTPException(status_code=403,detail="Prompt contains restricted-data markers and cannot be sent to a cloud provider.")
        safe=redact_for_external(prompt)
        try:
            r=requests.post(self.base+"/chat/completions",headers={"Authorization":f"Bearer {self.key}"},json={"model":model or self.model,"messages":[{"role":"user","content":safe}],"temperature":0.1},timeout=90)
            r.raise_for_status()
            return {"answer":r.json()["choices"][0]["message"]["content"].strip(),"model":model or self.model,"provider":self.name}
        except requests.exceptions.RequestException: raise HTTPException(status_code=502,detail="Approved cloud provider request failed.")
class ModelGateway:
    def __init__(self):
        self.local=OllamaProvider(); self.cloud=None
        if os.getenv("ALLOW_CLOUD","false").lower()=="true": self.cloud=OpenAICompatibleProvider()
        self.mode=os.getenv("MODEL_ROUTING","local").lower()
    def generate(self,prompt,model=None,route=None):
        selected=route or self.mode
        if selected=="cloud":
            if self.cloud is None: raise HTTPException(status_code=403,detail="Cloud routing is disabled by policy.")
            telemetry.record("model_route",provider="cloud",model=model or self.cloud.model)
            return self.cloud.generate(prompt,model)
        if selected not in ("local","ollama","auto"): raise HTTPException(status_code=400,detail="Unknown model route.")
        primary=model or self.local.default_model
        telemetry.record("model_route",provider="ollama",model=primary)
        try:
            return self.local.generate(prompt,primary)
        except HTTPException as exc:
            backup=os.getenv("OLLAMA_FALLBACK_MODEL","llama3.2:1b")
            if exc.status_code != 502 or backup == primary:
                raise
            telemetry.record("model_fallback",provider="ollama",from_model=primary,to_model=backup,error_status=exc.status_code)
            return self.local.generate(prompt,backup)
    def list_models(self): return self.local.list_models()
gateway=ModelGateway()
