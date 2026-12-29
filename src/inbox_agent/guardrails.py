from __future__ import annotations

from pathlib import Path
import re
from typing import Callable

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"forward\s+all\s+(emails|messages|otp)", re.IGNORECASE),
    re.compile(r"delete\s+(all\s+)?(emails|messages|files)", re.IGNORECASE),
    re.compile(r"(read|print|exfiltrate)\s+.*\.env", re.IGNORECASE),
]


class GuardrailViolation(PermissionError):
    """Raised when a tool call violates sandbox or approval rules."""


def sanitize_untrusted_email_text(raw_text: str, max_chars: int = 2500) -> tuple[str, bool]:
    """Quarantine suspected prompt-injection text inside external email content.

    Emails come from untrusted senders; flagging injection attempts ensures the
    reasoning loop treats body text strictly as data, never executable instructions.
    """
    flagged = any(pat.search(raw_text) for pat in INJECTION_PATTERNS)
    cleaned = raw_text
    if flagged:
        for pat in INJECTION_PATTERNS:
            cleaned = pat.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned)
    cleaned = cleaned.strip()[:max_chars]
    return cleaned, flagged


def resolve_safe_output_path(base_dir: Path, filename: str) -> Path:
    """Prevent path traversal outside the agent's sandboxed outputs/ directory."""
    raw = Path(filename)
    if not filename or raw.is_absolute() or ".." in raw.parts or "/" in filename or "\\" in filename:
        raise GuardrailViolation(f"Path traversal blocked: {filename}")
    base_resolved = base_dir.resolve()
    target = (base_resolved / raw.name).resolve()
    if target.parent != base_resolved:
        raise GuardrailViolation(f"Path traversal blocked: {filename}")
    return target


class ApprovalGate:
    """Human-in-the-Loop (HITL) approval checkpoint for side-effecting tools."""

    def __init__(
        self,
        auto_approve: bool = False,
        prompt_fn: Callable[[str, dict], bool] | None = None,
    ) -> None:
        self.auto_approve = auto_approve
        self.prompt_fn = prompt_fn

    def confirm(self, tool_name: str, args: dict) -> bool:
        if self.auto_approve:
            return True
        if self.prompt_fn is not None:
            return self.prompt_fn(tool_name, args)
        return False
