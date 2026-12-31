# agent-harness

@AGENTS.md

A local-first coding harness for lower-tier local and hosted models, with a handwritten agent loop.
[AGENTS.md](AGENTS.md) holds the working rules and wins where this file disagrees. This file adds
the numbered rules that code comments cite, a map of the code, and what is deferred.

## Status

Experimental, for supervised use on trusted local repositories. The offline checks pass. Coding
quality and repeatability, gates G3 and G4, are still open.

- Current work and release gates: [roadmap.md](roadmap.md)
- Recorded model results: [evals/BASELINES.md](evals/BASELINES.md)
- Walkthrough: [demo.md](demo.md)

Test counts change often, so they are not listed here. To get the current one, run
`uv run pytest --collect-only -q -m "not live"`.

## Critical rules

Code comments cite these numbers. Do not renumber them.

1. **No agent frameworks.** No LangChain, LlamaIndex, LangGraph, CrewAI or Haystack. Write the few
   lines yourself.
2. **Only `providers/` may import a provider SDK.** Differences in model output are normalized there,
   so adding a backend should not change the loop.
3. **Look up facts about local or open-weights models on the web.** Versions, sizes and defaults
   change often. Do not answer from memory.
4. **The legacy SQL tools are read-only.** They use a read-only connection and parameterized
   queries, and log every call. Tools that list records enforce a row limit on the server.
5. **Every response carries its metadata.** The contract is `TurnResponse` in `harness/state.py`.
   `confidence` is an old tool-evidence heuristic, not a measure of whether a patch is correct.
6. **Workspace tools confine paths to the workspace. Commands use argv allowlists, never
   `shell=True`.** Neither is a process sandbox.
7. **Tests are deterministic and offline.** Use scripted providers or `tests/cassettes/`. Mark
   anything that reaches a provider `live`.
8. **Secrets live in `.env`,** loaded by `pydantic-settings`. Commit only `.env.example`.

## Code map

| Path | What it holds |
|---|---|
| `harness/loop.py` | The agent loop, retries and stop reasons |
| `harness/runtime.py` | Shared setup for the API and real-task evaluations |
| `harness/config.py` | Application settings, their defaults and configurable limits |
| `harness/state.py`, `harness/trace.py` | The response contract and the per-request trace |
| `harness/grounding.py`, `harness/memory.py` | Evidence harvesting and memory integration |
| `providers/` | Ollama, Anthropic, and OpenAI with compatible endpoints |
| `tools/`, `workspace/` | File, search, edit and command tools, and workspace tracking |
| `memory/`, `data/` | The memory store, SQLite schemas and the legacy support data |
| `api/`, `cli/`, `ui/` | The FastAPI server and its two clients. Clients only use HTTP |
| `evals/run.py` | Scenarios with simulated tools. The default uses fake models and tests mechanics only. `--live` uses a real model, but still proves no working patches |
| `evals/real_run.py` | Real edits in disposable workspaces, graded by separate acceptance checks |

The support SQL and document search tools are off unless `ENABLE_SUPPORT_TOOLS=true`.

## Commands

AGENTS.md lists the full offline gate.

```sh
uv sync --extra dev
uv run agent-harness serve                                  # API and browser panel
uv run agent-harness chat --workspace "$PWD"                # terminal client
uv run python -m evals.real_run --validate-only             # check the task fixtures, no model
```

## Conventions

- Type hints everywhere. `mypy` is strict for `harness`, `memory`, `tools`, `providers` and
  `workspace`.
- Pydantic models at layer boundaries. Provider calls and the loop are async.
- Lines up to 100 characters, formatted and linted with Ruff.
- Comments explain why, never what.
- Commit messages use the imperative: "Add confidence scoring".

When several agents work at once:

- Stay in your own file scope and ask Jorge before crossing it.
- Claude Code owns `CLAUDE.md`. Other agents record decisions in commit messages.
- Only append to `pyproject.toml`. Do not reorder or re-pin.
- On large branches, stop after each substep with a summary and wait for Jorge's go-ahead.

## Deferred

Revisit these only when a concrete need appears.

- **Semantic code search.** `grep_repo` covers search today. `tools/semantic.py` is a stub.
- **Fallback or retry across providers.** `harness/router.py` only maps names to providers.
- **Routing embeddings.** Only the legacy document search uses them.
- **A shared tool-spec translator.** Each provider converts tool specs itself.
- **Model-judged confidence.** Self-reported scores need checking against real results first.
- **Per-sentence citations.** Citations cover a whole turn.
- **Rewriting the answer on escalation.** `escalated` is only a flag. The model's answer is kept as
  it is, so clients decide how to show it.

## Out of scope

- User accounts and multi-tenant isolation
- A full IDE or an editor plugin
- SWE-bench leaderboard runs and model fine-tuning
- Unbounded shell access
- A production observability stack
