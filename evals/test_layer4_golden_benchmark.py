from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from evals.framework import load_golden_inbox, score_golden_predictions
from inbox_agent.agent import ReActInboxAgent
from inbox_agent.gmail_client import MockGmailProvider
from inbox_agent.guardrails import ApprovalGate
from inbox_agent.llm_client import DeterministicScriptedBackend
from inbox_agent.tools import ToolRegistry


class Layer4GoldenBenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_golden_dataset_precision_recall_and_pass_at_3(self) -> None:
        emails, rows = load_golden_inbox()
        results = []

        for k in range(3):
            agent = ReActInboxAgent(
                backend=DeterministicScriptedBackend(),
                tools=ToolRegistry(MockGmailProvider(emails), self.tmp_path / f"run_{k}"),
                approval_gate=ApprovalGate(auto_approve=True),
                max_steps=15,
            )
            res = agent.run("Benchmark golden inbox")
            metrics = score_golden_predictions(
                res["summary"].get("deadlines", []),
                rows,
                steps_taken=len(res["steps"]),
            )
            self.assertEqual(metrics.precision, 1.0)
            self.assertEqual(metrics.recall, 1.0)
            self.assertEqual(metrics.f1, 1.0)
            self.assertEqual(metrics.category_accuracy, 1.0)
            self.assertEqual(metrics.due_date_accuracy, 1.0)
            self.assertLessEqual(metrics.steps_taken, 12)
            results.append(res["summary"]["deadlines"])

        # Pass@3 consistency: all 3 runs produce identical grounded deadlines
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1], results[2])
