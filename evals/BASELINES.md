# Real-task baselines

Concise summary of recorded live-model evaluations. All figures below are historical to the
commit, model, and budgets used at the time of each run.

## Recorded cohorts

| Date | Cohort | Model | Accepted | Notes |
|---|---|---|---|---|
| 2026-10 | Original 10-task project follow-up | `gemma4:12b` | 2 / 10 | Below the 8/10 G3 release target; timeout and edit-precision failures dominated. |
| 2026-11-09 | Public 3-task pilot (6 cells) | `gemma4:12b` | 4 / 6 | `divide_zero` 2/2, `extract_label_normalizer` 2/2, `paginate_items` 0/2 (missed bool restriction). |
| 2026-11-12 | `paginate_items` visible-check contrast (8 cells) | `gemma4:12b` | Control 0/4 vs Treatment 4/4 | Known-task development evidence; treatment fixed bool guard before first check. |

## Replies cut off at the output limit

On 2026-12-31 we checked 242 saved `gemma4:12b` edit runs to see why some ended with a cut-off
reply. Every cut-off reply ran out of output tokens, and in most of them hidden thinking likely
used the whole allowance. No new model runs were made.

- 12 of the 242 runs ended this way, and 11 of those failed their task tests.
- Each of the 12 replies used its whole output allowance: 3,555 to 4,711 tokens, over 3.6 to
  6.4 minutes. The median finished reply was 108 tokens, and 99% were under about 1,860.
- 10 of the 12 had no answer and no tool call. Ollama turns thinking on for this model unless a
  request says otherwise, and returns it in a field the harness did not read. The runs did not save
  that field, so hidden thinking is inferred from Ollama's v0.33.2 source and its log. What the
  model was thinking about is unknown.
- The other two were visible loops: one reasoned in circles in its answer, and one repeated the
  same comment line inside a file write.

A larger limit might rescue a few long replies, but these runs cannot show that. The scripts
that launched all 242 runs left `OLLAMA_THINK` unset, so thinking was presumably on. Their before
and after groups are comparable with each other, but not with runs that set `OLLAMA_THINK=false`.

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
