# agent-harness

**A local-first coding assistant for working with local and affordable AI models.**

Give it a small coding task, let it read and edit your files, then review the changes
and test results in your browser or terminal. You choose the model and set limits
on time, tokens, and tool use.

[![CI](https://github.com/jorj-pineda/agent-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/jorj-pineda/agent-harness/actions/workflows/ci.yml)

[Quick start](#quick-start) · [Browser panel](#local-agent-panel) ·
[Walkthrough](demo.md) · [Roadmap](roadmap.md)

## What it does

- **Inspect code safely.** Use `--inspection-only` to explore a repository without editing tools.
- **Apply focused changes.** Run bounded bugfixes, features, or refactors with a project check.
- **Review every run.** Inspect tool calls, changed files, diffs, check results, and stop reasons.
- **Recover cleanly.** Review saved runs across restarts with explicit continuation and single-file reversal.

Works with **Ollama**, **OpenAI**, **Anthropic**, and **OpenAI-compatible** endpoints. Unused provider
SDKs are lazy-loaded at runtime; local coding needs no embedding model or vector database.

**Status: experimental.** Start with a disposable copy, give it a bounded task, and review the
diff before accepting. See [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) for current gates.

## Local agent panel

![Browser panel showing a coding request, file read and edit, a pytest run, and the response](docs/panel.png)

## Quick start

Requirements: **Python 3.11+**, **[uv](https://docs.astral.sh/uv/)**, and a tool-calling model
(for example, local Ollama with `gemma4:12b`).

### 1. Install

```sh
git clone https://github.com/jorj-pineda/agent-harness.git
cd agent-harness
uv sync --extra dev
```

### 2. Start the server

```sh
DEFAULT_PROVIDER=ollama OLLAMA_MODEL=gemma4:12b \
  REQUIRE_VERIFICATION_BEFORE_FINISH=true \
  PROJECT_CHECK_ARGV='["python","-m","pytest","-q"]' \
  uv run agent-harness serve
```

All settings can also be configured via `.env` or environment variables (see `.env.example`).

### 3. Open the browser panel or terminal chat

- **Browser:** open **http://127.0.0.1:8000/**
- **Terminal:**

```sh
uv run agent-harness chat --workspace "$PWD" --provider ollama
```

## Architecture

```mermaid
flowchart TB
    Browser[Browser panel] --> API[Local FastAPI server]
    CLI[Typer CLI] --> API
    API --> Runtime[Shared harness runtime]
    Runtime <--> Model[Provider adapter: Ollama / OpenAI / Anthropic]
    Runtime --> Tools[Workspace file & command tools]
    Runtime --> Storage[Local SQLite sessions & memory]
```

The server listens on `127.0.0.1` by default. Path validation and command allowlists are **not a
process sandbox** — run on trusted repositories.

## Learn more

| Topic | Link |
|---|---|
| Complete walkthrough & recovery | [demo.md](demo.md) |
| Wheel & packaged installation | [WHEEL_INSTALLATION.md](WHEEL_INSTALLATION.md) |
| Recorded evaluation baselines | [evals/BASELINES.md](evals/BASELINES.md) |
| Real-task evaluation runner | [evals/real_tasks/README.md](evals/real_tasks/README.md) |
| Roadmap & milestones | [roadmap.md](roadmap.md) |
| Release gates | [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) |
| Development rules | [AGENTS.md](AGENTS.md) |
