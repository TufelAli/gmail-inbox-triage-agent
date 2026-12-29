from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EmailMessage:
    msg_id: str
    sender: str
    subject: str
    received_at: str
    is_unread: bool
    snippet: str
    body: str


@dataclass
class DeadlineItem:
    msg_id: str
    source_subject: str
    due_date: str
    category: str
    action_needed: str
    urgency: str  # HIGH | MEDIUM | LOW


@dataclass
class AgentStep:
    step_num: int
    thought: str
    action_type: str  # "tool_call" | "final_answer"
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    blocked_by_guardrail: bool = False
