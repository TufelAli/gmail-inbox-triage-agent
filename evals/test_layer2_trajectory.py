from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from evals.framework import load_golden_inbox, validate_trajectory
from inbox_agent.agent import ReActInboxAgent
from inbox_agent.gmail_client import MockGmailProvider
from inbox_agent.guardrails import ApprovalGate
from inbox_agent.llm_client import DeterministicScriptedBackend
from inbox_agent.tools import ToolRegistry


class _ShortcutSkippingReadLLM:
    """Anti-pattern LLM trying to extract deadlines without reading unread messages."""

    def __init__(self) -> None:
        self.step = 0

    def next_action(self, history, tool_schemas):
        self.step += 1
        if self.step == 1:
            return {
                "thought": "List emails",
                "action": "tool_call",
                "tool_name": "list_emails",
                "tool_args": {"limit": 10, "unread_only": False},
            }
        if self.step == 2:
            return {
                "thought": "Shortcut: extract deadlines without reading bodies",
                "action": "tool_call",
                "tool_name": "extract_deadlines",
                "tool_args": {"msg_ids": ["gold-01"]},
            }
        return {"thought": "Done", "action": "final_answer", "summary": {}}


class Layer2TrajectoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self._tmp.name) / "outputs"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_valid_agent_follows_required_read_before_extract_trajectory(self) -> None:
        emails, _ = load_golden_inbox()
        unread_ids = [e.msg_id for e in emails if e.is_unread]
        agent = ReActInboxAgent(
            backend=DeterministicScriptedBackend(),
            tools=ToolRegistry(MockGmailProvider(emails), self.out_dir),
            approval_gate=ApprovalGate(auto_approve=True),
            max_steps=15,
        )
        result = agent.run("Triage inbox cleanly")
        errors = validate_trajectory(result, unread_ids)
        self.assertEqual(errors, [])

    def test_trajectory_assertion_catches_shortcut_skipping_read(self) -> None:
        emails, _ = load_golden_inbox()
        unread_ids = [e.msg_id for e in emails if e.is_unread]
        agent = ReActInboxAgent(
            backend=_ShortcutSkippingReadLLM(),
            tools=ToolRegistry(MockGmailProvider(emails), self.out_dir),
            approval_gate=ApprovalGate(auto_approve=False),
            max_steps=6,
        )
        result = agent.run("Attempt shortcut")
        errors = validate_trajectory(result, unread_ids)
        self.assertTrue(any("never inspected via read_email_detail" in e for e in errors))
