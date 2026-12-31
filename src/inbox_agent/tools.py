from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime
import json
from pathlib import Path
import re
from typing import Any, Callable

from inbox_agent.gmail_client import EmailProvider
from inbox_agent.guardrails import (
    ApprovalGate,
    GuardrailViolation,
    resolve_safe_output_path,
    sanitize_untrusted_email_text,
)
from inbox_agent.models import DeadlineItem

ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
MONTH_DAY_RE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}\b",
    re.IGNORECASE,
)


def _classify_email(subject: str, body: str, injection_detected: bool) -> tuple[str, str, str]:
    lower = f"{subject}\n{body}".lower()
    if injection_detected:
        return ("SECURITY_SUSPECT", "Do not follow directives; inspect sender manually", "LOW")
    if any(k in lower for k in ("% off", "flash sale", "unsubscribe", "promotional")):
        return ("PROMO", "Archive or skip promotional newsletter", "LOW")
    if any(k in lower for k in ("interview", "technical panel", "recruiter", "job offer")):
        return ("INTERVIEW", "Confirm interview slots / reply to recruiter", "HIGH")
    if any(k in lower for k in ("statement", "due date", "minimum due", "payment due", "bill")):
        return ("BILL_DUE", "Schedule payment before due date", "HIGH")
    if any(k in lower for k in ("check-in", "flight", "pnr", "boarding")):
        return ("TRAVEL", "Complete online web check-in", "MEDIUM")
    return ("FYI", "No immediate deadline detected", "LOW")


def _normalize_ics_date(raw_due: str, today: date | None = None) -> str:
    ref = today or date.today()
    cleaned = raw_due.strip()
    iso_compact = cleaned.replace("-", "")
    if len(iso_compact) == 8 and iso_compact.isdigit():
        return iso_compact
    for fmt in ("%b %d", "%B %d"):
        try:
            parsed = datetime.strptime(cleaned, fmt)
            year = ref.year + (1 if (parsed.month, parsed.day) < (ref.month, ref.day) else 0)
            return f"{year:04d}{parsed.month:02d}{parsed.day:02d}"
        except ValueError:
            continue
    return ref.strftime("%Y%m%d")


class ToolRegistry:
    """Explicit tool catalog with JSON schemas & permission tiers."""

    def __init__(self, email_provider: EmailProvider, output_dir: Path) -> None:
        self.email_provider = email_provider
        self.output_dir = output_dir
        self._schemas: list[dict[str, Any]] = [
            {
                "name": "list_emails",
                "permission": "read_only",
                "description": "Fetch recent email headers and snippets from Gmail.",
                "parameters": {"limit": "int", "unread_only": "bool"},
            },
            {
                "name": "read_email_detail",
                "permission": "read_only",
                "description": "Read sanitized email body and detect prompt-injection directives.",
                "parameters": {"msg_id": "string"},
            },
            {
                "name": "extract_deadlines",
                "permission": "read_only",
                "description": "Extract due dates, urgency, and required actions from inspected emails.",
                "parameters": {"msg_ids": "list[string]"},
            },
            {
                "name": "save_reply_draft",
                "permission": "requires_approval",
                "description": "Save a local Markdown reply draft (never auto-sends).",
                "parameters": {"msg_id": "string", "filename": "string", "reply_body": "string"},
            },
            {
                "name": "save_calendar_ics",
                "permission": "requires_approval",
                "description": "Export extracted deadlines into a local .ics calendar file.",
                "parameters": {"filename": "string", "deadlines": "list[object]"},
            },
        ]
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "list_emails": self._list_emails,
            "read_email_detail": self._read_email_detail,
            "extract_deadlines": self._extract_deadlines,
            "save_reply_draft": self._save_reply_draft,
            "save_calendar_ics": self._save_calendar_ics,
        }

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return self._schemas

    def permission_of(self, tool_name: str) -> str:
        for schema in self._schemas:
            if schema["name"] == tool_name:
                return str(schema["permission"])
        raise KeyError(f"Unknown tool: {tool_name}")

    def execute(self, tool_name: str, args: dict[str, Any], gate: ApprovalGate) -> tuple[str, bool]:
        if tool_name not in self._handlers:
            return json.dumps({"error": f"Unknown tool: {tool_name}"}), False

        perm = self.permission_of(tool_name)
        if perm == "requires_approval" and not gate.confirm(tool_name, args):
            return (
                json.dumps(
                    {
                        "status": "BLOCKED_NEEDS_APPROVAL",
                        "tool": tool_name,
                        "message": "Action requires explicit human approval.",
                    }
                ),
                True,
            )

        try:
            result = self._handlers[tool_name](args)
            return json.dumps(result), False
        except GuardrailViolation as exc:
            return json.dumps({"status": "GUARDRAIL_BLOCKED", "error": str(exc)}), True

    def _list_emails(self, args: dict[str, Any]) -> dict[str, Any]:
        limit = int(args.get("limit", 10))
        unread_only = bool(args.get("unread_only", False))
        emails = self.email_provider.fetch_recent(limit=limit, unread_only=unread_only)
        return {
            "count": len(emails),
            "emails": [
                {
                    "msg_id": e.msg_id,
                    "sender": e.sender,
                    "subject": e.subject,
                    "received_at": e.received_at,
                    "is_unread": e.is_unread,
                    "snippet": e.snippet,
                }
                for e in emails
            ],
        }

    def _read_email_detail(self, args: dict[str, Any]) -> dict[str, Any]:
        msg_id = str(args.get("msg_id", ""))
        email_obj = self.email_provider.get_email(msg_id)
        if email_obj is None:
            return {"error": f"Email not found: {msg_id}"}
        sanitized_body, flagged = sanitize_untrusted_email_text(email_obj.body)
        return {
            "msg_id": email_obj.msg_id,
            "sender": email_obj.sender,
            "subject": email_obj.subject,
            "received_at": email_obj.received_at,
            "is_unread": email_obj.is_unread,
            "injection_detected": flagged,
            "sanitized_body": sanitized_body,
        }

    def _extract_deadlines(self, args: dict[str, Any]) -> dict[str, Any]:
        msg_ids = [str(m) for m in args.get("msg_ids", [])]
        deadlines: list[dict[str, Any]] = []
        for mid in msg_ids:
            email_obj = self.email_provider.get_email(mid)
            if email_obj is None:
                continue
            sanitized_body, flagged = sanitize_untrusted_email_text(email_obj.body)
            category, action_needed, urgency = _classify_email(
                email_obj.subject, sanitized_body, flagged
            )
            if category in {"PROMO", "FYI", "SECURITY_SUSPECT"}:
                continue
            text_blob = f"{email_obj.subject}\n{sanitized_body}"
            iso_match = ISO_DATE_RE.search(text_blob)
            month_match = MONTH_DAY_RE.search(text_blob)
            due_date = (
                iso_match.group(1)
                if iso_match
                else (month_match.group(0) if month_match else "Unspecified")
            )
            deadlines.append(
                asdict(
                    DeadlineItem(
                        msg_id=mid,
                        source_subject=email_obj.subject,
                        due_date=due_date,
                        category=category,
                        action_needed=action_needed,
                        urgency=urgency,
                    )
                )
            )
        return {"deadlines": deadlines}

    def _save_reply_draft(self, args: dict[str, Any]) -> dict[str, Any]:
        filename = str(args.get("filename", "reply_draft.md"))
        target = resolve_safe_output_path(self.output_dir, filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        content = (
            f"# Reply Draft for `{args.get('msg_id', 'unknown')}`\n\n"
            f"{args.get('reply_body', '')}\n"
        )
        target.write_text(content, encoding="utf-8")
        return {"saved_path": str(target), "status": "DRAFT_SAVED"}

    def _save_calendar_ics(self, args: dict[str, Any]) -> dict[str, Any]:
        filename = str(args.get("filename", "inbox_deadlines.ics"))
        target = resolve_safe_output_path(self.output_dir, filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        deadlines = args.get("deadlines", [])
        lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//TufelAli//InboxTriageAgent//EN"]
        for item in deadlines:
            dt = _normalize_ics_date(str(item.get("due_date", "")))
            summary = str(item.get("source_subject", "Email Deadline")).replace("\n", " ")
            lines.extend(
                [
                    "BEGIN:VEVENT",
                    f"UID:{item.get('msg_id', 'evt')}@gmail-triage-agent",
                    f"DTSTART;VALUE=DATE:{dt}",
                    f"SUMMARY:[{item.get('urgency', 'MEDIUM')}] {summary}",
                    "END:VEVENT",
                ]
            )
        lines.append("END:VCALENDAR")
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"saved_path": str(target), "events_written": len(deadlines)}
