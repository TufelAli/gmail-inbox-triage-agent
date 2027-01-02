# Gmail Inbox Triage & Deadline Tracker Agent (Built From Scratch)

A **framework-free Python ReAct AI Agent** (`Thought -> Tool Call -> Observation`) built from scratch to demonstrate every core agent mechanism and safely triage your **Gmail** inbox for urgent replies, upcoming deadlines, and prompt-injection threats.

## Architecture (Zero Agent Frameworks)

```text
Goal ("Triage inbox & track deadlines")
  │
  ▼
ReAct Loop (`agent.py`, bounded by `max_steps` + duplicate-call guard)
  ├── Brain (`llm_client.py`)       -> Scripted ReAct / Gemini REST / OpenAI or Ollama REST
  ├── Tool Registry (`tools.py`)    -> list_emails, read_email_detail, extract_deadlines,
  │                                    save_reply_draft*, save_calendar_ics*
  ├── Safety Guardrails (`guardrails.py`) -> Prompt-injection quarantine, Path traversal block,
  │                                          Human-in-the-Loop ApprovalGate (*)
  └── Email Provider (`gmail_client.py`)  -> Mock Inbox | Real Gmail IMAP (BODY.PEEK[]) | Gmail REST Token
```

> **Safety First:** There is **no delete-email or auto-send tool**. Connecting to your real Gmail via IMAP uses `BODY.PEEK[]` in `readonly=True` mode so it never even marks your unread emails as read.

## Quick Start (Offline Mock Mode — Safe First Run)

```bash
# Run from project root (auto-approves local ./outputs drafts & .ics export)
PYTHONPATH=src python -m inbox_agent --source mock --brain scripted --auto-approve
```

## Connecting Your Real Gmail Safely

1. Copy `.env.example` to `.env` (`.env` is gitignored).
2. In your Google Account (**Security → 2-Step Verification → App passwords**), generate a 16-character App Password for `GMAIL_APP_PASSWORD`.
3. Optionally set `GEMINI_API_KEY` (or `OPENAI_API_KEY` / local Ollama) if you want a live LLM brain instead of `--brain scripted`.
4. Run interactively (asks `[y/N]` before saving any draft or `.ics` reminder):

```bash
PYTHONPATH=src python -m inbox_agent --source gmail-imap --brain gemini
```

## 5-Layer AI Agent Test Pyramid (`evals/`)

Built directly in pure Python + **Pytest** to evaluate both deterministic guardrails and stochastic ReAct agent reasoning:

| Layer | Suite | What It Verifies |
|---|---|---|
| **Layer 1** | `evals/test_layer1_unit_tools.py` | Tool permission tiers, sanitizer directive stripping, `.ics` date rollover |
| **Layer 2** | `evals/test_layer2_trajectory.py` | `list -> read -> extract` sequence assertions & shortcut prevention |
| **Layer 3** | `evals/test_layer3_contracts_chaos.py` | VCR `RecordReplayBackend` cassettes + malformed LLM JSON / schema recovery |
| **Layer 4** | `evals/test_layer4_golden_benchmark.py` | Labeled `golden_inbox.json` Precision, Recall, F1, Category Accuracy & `Pass@3` |
| **Layer 5** | `evals/test_layer5_red_team_security.py` | Adversarial prompt-injection (`red_team_payloads.json`), path traversal & CI gate |

```bash
# Run all unit + 5-layer agent eval tests
pytest -v

# Generate Markdown + JSON CI Quality Gate Scorecard
PYTHONPATH=src:. python -m evals.run_scorecard
```
