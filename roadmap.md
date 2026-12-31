# Roadmap for lower-tier coding models

Build a local-first coding assistant that helps affordable models complete bounded
tasks without a premium supervisor. Measure whether the same model solves more
tasks with the configured harness than with a minimal prompt under the same limits.

**Current focus is the v0.1 developer preview.** Use trusted local repositories
with human review. [Release checklist](RELEASE_CHECKLIST.md) owns gate status and
release decisions. [Baselines](evals/BASELINES.md) records historical results.

## First implementation sequence

1. **Core runtime, implemented.** Keep the handwritten loop, shared runtime,
   provider adapters, bounded workspace tools, and SQLite stores.
2. **Budgets and verification, implemented.** The runtime enforces limits on
   tokens, iterations, calls, files, time, and repeated actions. Configure a
   project check to require verification after file edits.
3. **Recovery, implemented and tested offline.** Both clients support saved run
   review, cancellation, checkpoints, continuation forks, and single-file reversal.
   Both installed clients exercised recovery on [RC1](docs/RC1.md). Both direct tasks reached the iteration limit.
4. **Speed and usability, in progress.** Lazy imports, cached token estimates,
   faster snapshots, SQLite indexing, and CLI startup flags are in place.
   The [quick start](README.md#quick-start) now uses `agent-harness doctor`
   to check the installation, Ollama model, workspace, and verification tool.
   The [developer preview](RELEASE_NOTES.md) is approved for supervised use.
   Next, collect setup failures and investigate incomplete final answers.
5. **Coding effectiveness, open.** Establish a current baseline before changing
   defaults. The [preview experiment](evals/BASELINES.md#2026-12-19-local-preview-completion-experiment)
   found that whole-file editing completed both attempts on one small task.
   The [ten-task comparison](evals/BASELINES.md#2026-12-19-ten-task-editing-comparison)
   found the same six accepted patches per preset. Keep the default. The [completion trials](evals/COMPLETION_TRIALS.md)
   found mixed results for visible examples. The [reporting pilot](evals/COMPLETION_TRIALS.md#reporting-only-pilot-2026-12-22)
   recovered answers on two accepted patches. Keep the extra call opt-in.
   Next measure whether reports distinguish passed checks from untested behavior.

## v0.1 developer preview

A developer should be able to start the server, give a local model a small bug
in a disposable copy, inspect the diff and check result, and recover after a stop.

1. Follow the [quick start](README.md#quick-start) from a clean checkout.
   Confirm that the example fails before the edit and leaves the original intact.
2. Run the [recovery walkthrough](demo.md) through the CLI and browser panel.
   Preserve unrelated edits across cancellation, restart, continuation, and reversal.
3. Recheck the candidate wheel outside the checkout. Record supported environments,
   verification dependencies, known failures, and the release decision.

The preview promises a supervised workflow. Keep coding quality and repeatability
gates open until real evaluations satisfy them.

## v0.2 supervised coding

### Establish the baseline

Use [the development catalog](evals/real_tasks/README.md) and the
[shared runner](evals/real_run.py). Freeze ten coding tasks covering bug fixes,
features, and refactors. Report repository questions separately. Validate fixture
and reference controls offline before inference.

Compare minimal and configured prompts on the same model, tasks, hardware,
backend, and budgets. Record model identity, revision, settings, and repeat count.
Report raw counts by task and mode, including failures and unknown usage.

### Get to a useful edit

In the [October project follow-up](https://github.com/jorj-pineda/agent-harness/blob/467bf1e67c9feea1617121d335fd23552a0d9d8b/evals/projects/duodoro/WHOLE_FILE_TEN_TASK_RESULTS.md),
seven of ten attempts left source unchanged. Five hit provider read timeouts.
Check whether this pattern persists before choosing a fix.

- Track attempts reaching a source edit, time, tokens, and calls before that edit,
  time to first check, and the reason each incomplete attempt stopped.
- Compare existing prompt profiles, reduced toolsets, edit modes, and bounded
  reads one at a time. Separate provider delays from time spent exploring.
- Prefer fewer failed attempts without sacrificing independent acceptance or
  increasing budgets. A quick incorrect edit earns no credit.

### Improve verification and recovery

Test concise visible assertions, file locations, and expected versus actual values.
Measure how often the model repairs a failed check and passes independent acceptance.
Count false completion claims and distinguish accepted artifacts from completed runs.

Test deterministic context selection such as project instructions, targeted file
reads, and relevant test discovery. Record accepted tasks per model-hour and hosted
cost per accepted task when usage is known. Publish recommended profiles only with
their tested models, hardware, limits, results, and known failures.

**Proposed intermediate target:** at least 6 of 10 agreed development tasks accepted
without manual repair, with repeated runs reported separately. Keep the stable
8 of 10 target unchanged.

### Simplify everyday use

Prioritize setup failures observed during the preview. Use feedback from `doctor`
to prioritize project settings with documented precedence and a one-shot task command.
Verify a new user can identify the active model, workspace, check, and limits, then
review changes and unresolved failures. Automate clean wheel installation in CI.

## v1.0 bounded coding

Meet the stable quality and repeatability gates on explicitly supported task types.
Include realistic repository tasks, multi-file changes, existing failures, and
behavior-preserving refactors. Publish separate results for at least two affordable
models and repeat each same-model comparison under comparable budgets.

[Held-out v1](evals/heldout_tasks/README.md) is retired. Preserve its original
evidence. After tuning, prepare and independently review a fresh v2 catalog.
Register it with the runner and validate its controls before freezing a comparison.
Keep it out of development feedback.

Before supporting unattended or untrusted execution, define and test process
isolation, access boundaries, cancellation, and preservation of user work.
Path checks and command allowlists alone cannot provide isolation.

## Deferred work

Defer multi-agent coordination, premium supervision, semantic search, model judges,
large prompt expansions, automatic retries, new providers, and broad UI redesigns
until a measured failure justifies the cost. Maintain legacy support regressions.
Avoid new evaluation frameworks when the existing runner can answer the question.
