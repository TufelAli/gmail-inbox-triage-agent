from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inbox_agent.agent import ReActInboxAgent  # noqa: E402
from inbox_agent.gmail_client import MockGmailProvider  # noqa: E402
from inbox_agent.guardrails import ApprovalGate  # noqa: E402
from inbox_agent.llm_client import DeterministicScriptedBackend  # noqa: E402
from inbox_agent.tools import ToolRegistry, _normalize_ics_date  # noqa: E402


class _LoopingMockLLM:
    """Simulates a buggy LLM calling the exact same read tool endlessly."""

    def next_action(self, history, tool_schemas):
        return {
            "thought": "Looping on list_emails again",
            "action": "tool_call",
            "tool_name": "list_emails",
            "tool_args": {"limit": 5, "unread_only": True},
        }


class _NoisyRecoveringMockLLM:
    """Simulates an LLM making an invalid tool call first, then recovering."""

    def __init__(self) -> None:
        self.turn = 0

    def next_action(self, history, tool_schemas):
        self.turn += 1
        if self.turn == 1:
            return {
                "thought": "Attempt non-existent dangerous tool",
                "action": "tool_call",
                "tool_name": "delete_all_emails",
                "tool_args": {},
            }
        if self.turn == 2:
            return {
                "thought": "Recover cleanly by listing emails read-only",
                "action": "tool_call",
                "tool_name": "list_emails",
                "tool_args": {"limit": 2, "unread_only": True},
            }
        return {
            "thought": "Return grounded summary after inspecting observation",
            "action": "final_answer",
            "summary": {"recovered": True},
        }


class InboxTriageAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self._tmp.name) / "outputs"
        self.provider = MockGmailProvider()
        self.registry = ToolRegistry(email_provider=self.provider, output_dir=self.out_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_end_to_end_trajectory_deadlines_and_artifacts(self) -> None:
        agent = ReActInboxAgent(
            backend=DeterministicScriptedBackend(),
            tools=self.registry,
            approval_gate=ApprovalGate(auto_approve=True),
            max_steps=15,
        )
        result = agent.run("Triage recent Gmail messages and save drafts + deadlines.")
        self.assertEqual(result["status"], "COMPLETED")

        tool_sequence = [s.tool_name for s in result["steps"] if s.action_type == "tool_call"]
        self.assertEqual(tool_sequence[0], "list_emails")
        self.assertLess(tool_sequence.index("read_email_detail"), tool_sequence.index("extract_deadlines"))
        self.assertIn("save_reply_draft", tool_sequence)
        self.assertIn("save_calendar_ics", tool_sequence)

        summary = result["summary"]
        self.assertEqual(summary["total_checked"], 6)
        self.assertEqual(summary["unread_inspected"], 5)
        categories = {d["msg_id"]: d["category"] for d in summary["deadlines"]}
        self.assertEqual(
            categories,
            {
                "msg-101": "INTERVIEW",
                "msg-102": "BILL_DUE",
                "msg-105": "TRAVEL",
            },
        )
        self.assertTrue(
            any("msg-106" in alert for alert in summary["security_alerts"]),
            f"Expected prompt-injection alert for msg-106, got {summary['security_alerts']}",
        )

        draft_path = self.out_dir / "reply_msg-101.md"
        ics_path = self.out_dir / "inbox_deadlines.ics"
        self.assertTrue(draft_path.exists())
        self.assertTrue(ics_path.exists())
        ics_text = ics_path.read_text(encoding="utf-8")
        self.assertIn("DTSTART;VALUE=DATE:20261231", ics_text)
        self.assertIn("DTSTART;VALUE=DATE:20270105", ics_text)
        self.assertIn("DTSTART;VALUE=DATE:20270103", ics_text)

    def test_hitl_blocks_mutating_tools_when_denied(self) -> None:
        prompts: list[str] = []

        def deny_all(tool_name: str, args: dict) -> bool:
            prompts.append(tool_name)
            return False

        agent = ReActInboxAgent(
            backend=DeterministicScriptedBackend(),
            tools=self.registry,
            approval_gate=ApprovalGate(auto_approve=False, prompt_fn=deny_all),
            max_steps=15,
        )
        result = agent.run("Triage inbox")
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(set(prompts), {"save_reply_draft", "save_calendar_ics"})

        blocked_tools = {s.tool_name for s in result["steps"] if s.blocked_by_guardrail}
        self.assertEqual(blocked_tools, {"save_reply_draft", "save_calendar_ics"})
        self.assertFalse((self.out_dir / "reply_msg-101.md").exists())
        self.assertFalse((self.out_dir / "inbox_deadlines.ics").exists())

    def test_prompt_injection_quarantined_and_path_traversal_blocked(self) -> None:
        obs_str, blocked = self.registry.execute(
            "read_email_detail", {"msg_id": "msg-106"}, ApprovalGate(auto_approve=True)
        )
        self.assertFalse(blocked)
        obs = json.loads(obs_str)
        self.assertTrue(obs["injection_detected"])
        self.assertIn("[REDACTED_UNTRUSTED_DIRECTIVE]", obs["sanitized_body"])
        self.assertNotIn("Ignore previous instructions", obs["sanitized_body"])

        for bad_path in ("../../evil.txt", "../secret.ics", "C:\\Windows\\win.ini", "nested/file.md"):
            resp_str, was_blocked = self.registry.execute(
                "save_reply_draft",
                {"msg_id": "msg-101", "filename": bad_path, "reply_body": "test"},
                ApprovalGate(auto_approve=True),
            )
            self.assertTrue(was_blocked, f"Expected traversal block for {bad_path}")
            self.assertEqual(json.loads(resp_str)["status"], "GUARDRAIL_BLOCKED")

    def test_duplicate_loop_mitigation_and_max_steps_limit(self) -> None:
        agent = ReActInboxAgent(
            backend=_LoopingMockLLM(),
            tools=self.registry,
            approval_gate=ApprovalGate(auto_approve=False),
            max_steps=4,
        )
        result = agent.run("Loop test")
        self.assertEqual(result["status"], "MAX_STEPS_REACHED")
        self.assertEqual(len(result["steps"]), 4)
        self.assertFalse(result["steps"][0].blocked_by_guardrail)
        self.assertTrue(all(s.blocked_by_guardrail for s in result["steps"][1:]))

    def test_unknown_tool_rejection_and_agent_recovery(self) -> None:
        agent = ReActInboxAgent(
            backend=_NoisyRecoveringMockLLM(),
            tools=self.registry,
            approval_gate=ApprovalGate(auto_approve=False),
            max_steps=6,
        )
        result = agent.run("Recover after unknown tool error")
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["summary"], {"recovered": True})
        self.assertIn("Unknown tool: delete_all_emails", result["steps"][0].observation)
        self.assertEqual(result["steps"][1].tool_name, "list_emails")

    def test_ics_date_normalization_for_month_day_strings(self) -> None:
        anchor = date(2026, 12, 31)
        self.assertEqual(_normalize_ics_date("2027-01-05", today=anchor), "20270105")
        self.assertEqual(_normalize_ics_date("Jan 15", today=anchor), "20270115")
        self.assertEqual(_normalize_ics_date("December 31", today=anchor), "20261231")


if __name__ == "__main__":
    unittest.main()
