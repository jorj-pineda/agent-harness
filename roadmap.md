# Roadmap: a coding harness for lower-tier models

## Goal

Build a fast, practical, local-first coding harness for lower-tier local and hosted models.
Improve bounded task completion through reliable tools, focused prompts, enforceable budgets,
and clean recovery from mistakes — without requiring a premium supervisor model.

## Current status

**Experimental, trusted-local, supervised use.** Core mechanics, API/CLI/panel recovery flows,
and offline evaluation suites pass cleanly; unattended coding reliability (G3–G4) remains open.

## First implementation sequence

1. **Core loop, providers & workspace tools (done)**
   - Handwritten ReAct loop (`harness/loop.py`), shared runtime (`harness/runtime.py`),
     lazy-loaded provider adapters (`providers/`), bounded file/grep/diff/command tools
     (`tools/code.py`, `workspace/`), SQLite session/checkpoint/memory stores.
2. **Enforceable budgets & verification gates (done)**
   - Token, iteration, tool-call, file-touch, wall-time, and repeat-call guards in code.
   - Configured project verification (`project_check_argv`, `require_verification_before_finish`).
3. **Review, cancellation & guarded recovery (done)**
   - Durable run records, checkpoints, read-only review endpoints, explicit continuation forks,
     and single-file reversal across API/CLI/panel.
4. **Speed, lean codebase & usability (in progress)**
   - Lazy provider SDK imports, cached token estimation, fast single-`lstat` workspace snapshots,
     WAL-mode indexed SQLite storage, direct CLI `serve` flags, and removal of closed-cohort eval bloat.
   - `replace_text` errors that name the matching lines and return the exact text after a whitespace
     slip, and cancellable fallback search that runs off the server's event loop without ripgrep.
     On local `gemma4:12b`, given the same whitespace slip on 17 tasks, the next call fixed the edit
     in 10 runs with the new error and 0 without it. Accepted tasks stayed at 14 of 17.
   - `replace_text` rejects a literal backslash-n in Python code. On `gemma4:12b`, the same bad edit
     broke the file in 8 of 8 tasks before and 0 of 8 after. Other languages are unchecked.
   - Blocked `python` commands name the exact check to run. After blocked inline code, `gemma4:12b`
     finished 14 of 17 scripted runs, up from 10. Its unscripted runs showed no clear change.
   - Truncated replies that held only hidden thinking say so. The likely cause of the cut-off
     `gemma4:12b` replies is in [the baselines](evals/BASELINES.md#replies-cut-off-at-the-output-limit).
   - Replies that Ollama abandons partway are reported as errors. Recovering tool calls it could not
     read needs [a short model test](evals/BASELINES.md#what-could-recover-a-dropped-call).
5. **Measured coding-quality improvements (open — G3 & G4)**
   - Measure same-model performance on real tasks (`evals/real_run.py`) and held-out tasks
     (`evals/heldout_tasks/v1`) across at least two models under comparable budgets.
   - Target: >= 8/10 agreed bounded real tasks accepted without manual patch repair.

## Release gates

| Gate | Status | Criteria |
|---|---|---|
| **G0: Mechanics** | Passing (revalidate per candidate) | Offline pytest, Ruff, format, mypy, and both scripted eval matrices pass. |
| **G1: Scope** | Complete for initial task sets | Freeze task/model/budget selection before any live evaluation run. |
| **G2: Client & recovery** | Verified offline; live UX ongoing | CLI and panel submission, cancellation, restart review, continuation, and reversal preserve pre-existing work. |
| **G3: Coding quality** | Open (latest full run: 2/10 vs 8/10 target) | >= 8/10 bounded real tasks accepted without manual repair. |
| **G4: Repeatability** | Open | Repeated same-model comparisons, held-out coverage, and >= 2 models with raw counts. |
| **G5: Distribution** | Open | Clean wheel install, docs, and explicit release decision. |

See [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) for operational gate details and
[evals/BASELINES.md](evals/BASELINES.md) for recorded baseline summaries.
