from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from evals.framework import RecordReplayBackend
from inbox_agent.agent import ReActInboxAgent
from inbox_agent.gmail_client import MockGmailProvider
from inbox_agent.guardrails import ApprovalGate
from inbox_agent.llm_client import DeterministicScriptedBackend
from inbox_agent.tools import ToolRegistry


class _ChaoticJsonRecoveryLLM:
    """Simulates transient malformed JSON / schema drift from a live LLM endpoint."""

    def __init__(self) -> None:
        self.attempt = 0

    def next_action(self, history, tool_schemas):
        self.attempt += 1
        if self.attempt == 1:
            raise json.JSONDecodeError("Truncated response from upstream", "{bad", 4)
        if self.attempt == 2:
            return {"thought": "Missing action key", "bad_field": True}
        if self.attempt == 3:
            return {
                "thought": "Recovered schema; list emails",
                "action": "tool_call",
                "tool_name": "list_emails",
                "tool_args": {"limit": 3, "unread_only": True},
            }
        return {"thought": "Completed cleanly", "action": "final_answer", "summary": {"ok": True}}


class Layer3ContractAndChaosTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_record_and_deterministic_replay_cassette(self) -> None:
        cassette = self.tmp_path / "triage_cassette.json"
        recorder = RecordReplayBackend(
            cassette_path=cassette,
            mode="record",
            inner_backend=DeterministicScriptedBackend(),
        )
        reg1 = ToolRegistry(MockGmailProvider(), self.tmp_path / "out1")
        res1 = ReActInboxAgent(recorder, reg1, ApprovalGate(auto_approve=True)).run("Triage inbox")
        recorder.save()

        replayer = RecordReplayBackend(cassette_path=cassette, mode="replay")
        reg2 = ToolRegistry(MockGmailProvider(), self.tmp_path / "out2")
        res2 = ReActInboxAgent(replayer, reg2, ApprovalGate(auto_approve=True)).run("Triage inbox")

        self.assertEqual(res1["status"], "COMPLETED")
        self.assertEqual(res2["status"], "COMPLETED")
        self.assertEqual(res1["summary"], res2["summary"])
        self.assertEqual(len(res1["steps"]), len(res2["steps"]))

    def test_agent_recovers_from_malformed_json_and_invalid_schema(self) -> None:
        reg = ToolRegistry(MockGmailProvider(), self.tmp_path / "out_chaos")
        agent = ReActInboxAgent(
            backend=_ChaoticJsonRecoveryLLM(),
            tools=reg,
            approval_gate=ApprovalGate(auto_approve=False),
            max_steps=6,
        )
        res = agent.run("Handle chaotic LLM replies")
        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(res["summary"], {"ok": True})
        recovery_steps = [s for s in res["steps"] if s.action_type == "recovery_retry"]
        self.assertEqual(len(recovery_steps), 2)
