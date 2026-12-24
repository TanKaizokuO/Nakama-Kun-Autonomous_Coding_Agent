"""Best-effort masking of credentials before text is written to telemetry or logs."""

from __future__ import annotations

import re
from typing import Any

MASK = "[REDACTED]"

_NAME = (
    r"(?:[A-Za-z0-9_-]*(?:secret|passwd|password|api[_-]?key|access[_-]?key|private[_-]?key|credential)s?"
    r"|(?:[A-Za-z0-9]+[_-])*(?:key|token|pwd|auth|authorization)|[a-z]+Token)(?:[_-][A-Za-z0-9]+)*"
)
_SECRET_NAME = re.compile(_NAME, re.IGNORECASE)
_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.DOTALL), MASK),
    (re.compile(r"(://[^/\s:@]*:)[^@\s/]+(@)"), rf"\1{MASK}\2"),
    (re.compile(r"(?i)\b(bearer\s+|authorization\s*[=:]\s*(?:[a-z]+\s+)?)[^\s'\",]{6,}"), rf"\1{MASK}"),
    # Well-known token shapes: OpenAI/OpenRouter/Anthropic, GitHub, AWS, Slack, Google, AgentLedger, JWT.
    (re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
        r"|(?:AKIA|ASIA)[A-Z0-9]{16}|xox[abeoprs]-[A-Za-z0-9-]{10,}|AIza[A-Za-z0-9_-]{30,}"
        r"|agl_[0-9a-f]{32,}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*)"
    ), MASK),
    # NAME=value, NAME: value, "name": "value" (also with JSON-escaped quotes). A quoted value is
    # masked up to its closing quote, so a passphrase with spaces does not leak its tail.
    (re.compile(
        rf"(?i)(?<![A-Za-z0-9_-])({_NAME}(?:\\?[\"'])?\s*[=:]\s*)"
        r"(?:\\?\"[^\"\n]*\"?|\\?'[^'\n]*'?|[^\s'\",;}]+)"
    ), rf"\1{MASK}"),
    (re.compile(r"(?i)(--(?:password|passwd|token|api-key|secret)\s+)(?:\"[^\"]*\"|'[^']*'|\S+)"), rf"\1{MASK}"),
)


def redact_text(text: str) -> str:
    """Mask credential-looking values in *text*."""
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_value(value: Any) -> Any:
    """Redacted copy of a JSON-like value; strings under a secret-looking key are masked whole."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {
            k: MASK if isinstance(v, str) and v and _SECRET_NAME.fullmatch(str(k)) else redact_value(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact_value(v) for v in value]
    return value
