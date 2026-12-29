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

## Next Phase: Testing the Agent
This repository is structured cleanly so we can build a dedicated **Agent Evaluation & Adversarial Testing Suite** next:
- Tool JSON-schema & loop-termination (`max_steps`) unit tests
- End-to-end triage accuracy tests on synthetic inboxes
- Anti-cheating & HITL approval blocking tests
- Prompt-injection & path-traversal security tests
