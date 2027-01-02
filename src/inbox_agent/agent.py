from __future__ import annotations

import json
from typing import Any

from inbox_agent.guardrails import ApprovalGate
from inbox_agent.llm_client import LLMBackend
from inbox_agent.models import AgentStep
from inbox_agent.tools import ToolRegistry


class ReActInboxAgent:
    """From-scratch ReAct (Reason + Act + Observe) AI Agent loop.

    Built explicitly without frameworks so every step of how an AI agent works
    — state, tool calls, loop limits, and safety guardrails — is transparent.
    """

    def __init__(
        self,
        backend: LLMBackend,
        tools: ToolRegistry,
        approval_gate: ApprovalGate | None = None,
        max_steps: int = 15,
    ) -> None:
        self.backend = backend
        self.tools = tools
        self.approval_gate = approval_gate or ApprovalGate(auto_approve=False)
        self.max_steps = max_steps

    def run(self, goal: str) -> dict[str, Any]:
        history: list[dict[str, Any]] = [{"role": "user", "content": goal}]
        trace: list[AgentStep] = []
        seen_calls: set[str] = set()

        for step_idx in range(1, self.max_steps + 1):
            try:
                decision = self.backend.next_action(history, self.tools.schemas)
                if not isinstance(decision, dict) or decision.get("action") not in {"tool_call", "final_answer"}:
                    raise ValueError(f"Invalid agent decision schema: {decision!r}")
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                obs = json.dumps({"error": f"Malformed model response, retry with valid JSON: {exc}"})
                trace.append(
                    AgentStep(
                        step_num=step_idx,
                        thought="Model returned invalid JSON/schema; requesting structured retry.",
                        action_type="recovery_retry",
                        observation=obs,
                        blocked_by_guardrail=True,
                    )
                )
                history.append({"role": "tool", "name": "schema_validator", "content": obs})
                continue

            thought = str(decision.get("thought", "")).strip()
            action = str(decision.get("action", "final_answer")).strip()

            if action == "final_answer":
                step = AgentStep(
                    step_num=step_idx,
                    thought=thought,
                    action_type="final_answer",
                )
                trace.append(step)
                return {
                    "status": "COMPLETED",
                    "steps": trace,
                    "summary": decision.get("summary", {}),
                }

            tool_name = str(decision.get("tool_name", ""))
            tool_args = dict(decision.get("tool_args") or {})
            call_sig = f"{tool_name}:{json.dumps(tool_args, sort_keys=True)}"

            if call_sig in seen_calls:
                obs = json.dumps({"warning": "Duplicate tool call skipped to prevent loop"})
                blocked = True
            else:
                seen_calls.add(call_sig)
                obs, blocked = self.tools.execute(tool_name, tool_args, self.approval_gate)

            step = AgentStep(
                step_num=step_idx,
                thought=thought,
                action_type="tool_call",
                tool_name=tool_name,
                tool_args=tool_args,
                observation=obs,
                blocked_by_guardrail=blocked,
            )
            trace.append(step)
            history.append(
                {
                    "role": "assistant",
                    "thought": thought,
                    "tool_name": tool_name,
                    "tool_args": tool_args,
                }
            )
            history.append({"role": "tool", "name": tool_name, "content": obs})

        return {
            "status": "MAX_STEPS_REACHED",
            "steps": trace,
            "summary": {"error": f"Stopped after {self.max_steps} steps without final_answer"},
        }
