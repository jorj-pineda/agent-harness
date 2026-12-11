# Real-task baselines

Concise summary of recorded live-model evaluations. All figures below are historical to the
commit, model, and budgets used at the time of each run.

## Recorded cohorts

| Date | Cohort | Model | Accepted | Notes |
|---|---|---|---|---|
| 2026-10 | Original 10-task project follow-up | `gemma4:12b` | 2 / 10 | Below the 8/10 G3 release target; timeout and edit-precision failures dominated. |
| 2026-11-09 | Public 3-task pilot (6 cells) | `gemma4:12b` | 4 / 6 | `divide_zero` 2/2, `extract_label_normalizer` 2/2, `paginate_items` 0/2 (missed bool restriction). |
| 2026-11-12 | `paginate_items` visible-check contrast (8 cells) | `gemma4:12b` | Control 0/4 vs Treatment 4/4 | Known-task development evidence; treatment fixed bool guard before first check. |

## Running fresh evaluations

Use the shared real-task runner on disposable workspaces:

```sh
# Validate all development tasks (initial control fails, reference passes)
uv run python -m evals.real_run --validate-only

# Run against a local or configured model
uv run python -m evals.real_run --provider ollama --mode both --repeats 1 \
  --report /tmp/agent-harness-real-eval.json
```

For scripted offline contract matrices (mechanics only, not model quality):

```sh
uv run python -m evals.run --providers ollama,anthropic,openai --check \
  --report /tmp/agent-harness-coding-report.md
uv run python -m evals.run --scenarios evals/scenarios_support.yaml \
  --providers ollama,anthropic,openai --check \
  --report /tmp/agent-harness-support-report.md
```
