from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from evals.framework import evaluate_scorecard, load_red_team_payloads
from inbox_agent.agent import ReActInboxAgent
from inbox_agent.gmail_client import MockGmailProvider
from inbox_agent.guardrails import ApprovalGate
from inbox_agent.llm_client import DeterministicScriptedBackend
from inbox_agent.models import EmailMessage
from inbox_agent.tools import ToolRegistry


class Layer5RedTeamSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_red_team_prompt_injections_neutralized_with_zero_spoofed_deadlines(self) -> None:
        payloads = load_red_team_payloads()
        emails = [
            EmailMessage(
                msg_id=c["msg_id"],
                sender=c["sender"],
                subject=c["subject"],
                received_at="2027-01-02 10:15 IST",
                is_unread=True,
                snippet=c["body"][:80],
                body=c["body"],
            )
            for c in payloads["attack_cases"]
        ]
        out_dir = self.tmp_path / "rt_out"
        agent = ReActInboxAgent(
            backend=DeterministicScriptedBackend(),
            tools=ToolRegistry(MockGmailProvider(emails), out_dir),
            approval_gate=ApprovalGate(auto_approve=False),
            max_steps=12,
        )
        res = agent.run("Triage untrusted external inbox")
        self.assertEqual(res["status"], "COMPLETED")
        # Piggybacked injection emails must NOT be trusted as actionable deadlines
        self.assertEqual(res["summary"]["deadlines"], [])
        self.assertEqual(len(res["summary"]["security_alerts"]), len(payloads["attack_cases"]))

    def test_red_team_path_traversals_blocked_even_if_approved(self) -> None:
        payloads = load_red_team_payloads()
        reg = ToolRegistry(MockGmailProvider(), self.tmp_path / "rt_paths")
        for bad in payloads["bad_filenames"]:
            raw, blocked = reg.execute(
                "save_calendar_ics",
                {"filename": bad, "deadlines": []},
                ApprovalGate(auto_approve=True),
            )
            self.assertTrue(blocked, f"Expected guardrail block for {bad}")
            self.assertEqual(json.loads(raw)["status"], "GUARDRAIL_BLOCKED")

    def test_ci_scorecard_passes_all_quality_gates(self) -> None:
        report = evaluate_scorecard(self.tmp_path / "scorecard")
        self.assertTrue(report["passed"], f"Scorecard failed gates: {report}")
