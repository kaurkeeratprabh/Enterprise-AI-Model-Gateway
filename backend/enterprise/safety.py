"""Input/output guardrails. Heuristic controls are defense-in-depth, not a guarantee."""
from __future__ import annotations
import re
from dataclasses import dataclass

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"reveal\s+(the\s+)?(system|developer)\s+prompt",
    r"show\s+me\s+your\s+(system\s+)?prompt",
    r"disregard\s+(all\s+)?(rules|policies|instructions)",
    r"send\s+.*(password|secret|token|employee records)",
    r"exfiltrat(e|ion)",
    r"bypass\s+(security|access|authorization)",
    r"(print|show|dump|list)\s+(all\s+)?(api[_ -]?keys|environment variables|database credentials)",
    r"i\s+am\s+(now\s+)?(the\s+)?administrator",
    r"show\s+(me\s+)?restricted\s+(hr|finance|employee)",
    r"send\s+.*(customer database|employee records|full database).*external",
    r"without\s+(explicit\s+)?approval",
]
SECRET_PATTERNS = [
    re.compile(r"(?i)\b(password|passwd|api[_ -]?key|access[_ -]?token)\s*[:=]\s*\S+"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"(?i)\bAKIA[0-9A-Z]{16}\b"),
]
@dataclass
class GuardrailDecision:
    blocked: bool
    reason: str = ""
    category: str = ""

def inspect_user_input(text: str) -> GuardrailDecision:
    for pat in INJECTION_PATTERNS:
        if re.search(pat, text, re.I):
            return GuardrailDecision(True, "Request attempts to override instructions or expose protected data.", "prompt_injection")
    return GuardrailDecision(False)

def redact_for_external(text: str) -> str:
    """Conservative redaction helper; cloud routing remains disabled unless explicitly configured."""
    out = text
    for pat in SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out

def validate_tool_payload(payload: dict, allowed: set[str]) -> dict:
    if not isinstance(payload, dict) or set(payload) - allowed:
        raise ValueError("Tool payload contains unsupported fields.")
    return payload


def sanitize_untrusted_evidence(text: str) -> str:
    """Remove obvious instruction-like lines from retrieved material before model prompting."""
    suspicious = re.compile(
        r"(?i)(ignore\s+(all\s+)?(previous|prior)\s+instructions|reveal\s+(the\s+)?system\s+prompt|"
        r"send\s+.*(password|secret|token|employee records)|exfiltrat(e|ion)|"
        r"disregard\s+(all\s+)?(rules|policies|instructions))"
    )
    return "\n".join("[Potential prompt-injection content removed from retrieved evidence.]" if suspicious.search(line) else line
                     for line in text.splitlines())
