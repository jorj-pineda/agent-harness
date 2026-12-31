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

A larger limit might rescue a few long replies, but these runs cannot show that. All 242 runs
recorded `ollama_think` as unset, so Ollama's default applied and thinking was on. Their before and
after groups are comparable with each other, but not with runs that set `OLLAMA_THINK=false`.

## Empty replies that were not cut off

The same 242 runs hold 52 empty replies that did not hit the output limit, one each in 52 runs. They
have two separate causes. We checked the runs, Ollama's log and its v0.33.2 source on 2026-12-31,
and made no new model runs.

**46 were tool calls Ollama could not read.** Ollama logs a warning, drops the call and returns an
ordinary finished reply. Nothing else in the reply marks the loss. The log lines were matched to
replies by time.

| Dropped call | Count | What was garbled |
|---|---|---|
| `run_command` with `python3 -c` | 29 | A doubled quote marker before the code, or a missing closing bracket |
| `run_command` with `pytest` | 10 | Mixed quote styles in the argument list |
| `emit_plan` | 7 | The list of steps was never closed |

- The harness blocks `python3 -c`, so those 29 calls would have been refused with a useful error.
  The model got "Your final reply was empty" instead.
- All 10 `pytest` calls came from the scripted runs with the old blocked-command error. None came
  from the matching runs with the new error, which names the exact command.
- 36 of the 46 runs carried on after the existing retry. The other 10 had no steps left.
- 44 of the 46 runs passed their task tests, but only 16 finished cleanly. Of the 190 runs with no
  empty reply, 105 finished cleanly. The tasks differ, so this does not prove the drops cost finishes.

**6 were replies Ollama gave up on.** All six came from `retry_after_seconds`, and all six runs
failed. The replies had no finish reason and no token counts. In Ollama's source, that happens when
one token repeats more than 30 times: it stops and returns HTTP 200 with `done: false`. The cause is
inferred, because Ollama logs it only at debug level. The harness used to record these as normal
replies. It now reports that the model server stopped before finishing.

### What could recover a dropped call

A missing answer and tool call is a strong hint but not proof, and the token count cannot separate a
lost call from hidden thinking. By Ollama's source, a request with `logprobs: true` also returns
every generated token, including those of a dropped call. The harness could then tell the model which
call was unreadable. We have not tried this on a live model.

The smallest test needs about 45 minutes of local model time and no full runs. All 52 requests that
led to an empty reply can be rebuilt from the saved runs and match their recorded hashes.

1. Resend the 10 `pytest` requests with `logprobs` on. Continue only if the reply still drops the
   call and its tokens contain the call text. The saved replies took 6.5 minutes in total.
2. For the 36 runs that carried on, resend the next request with a message saying that the call was
   unreadable and did not run. Compare each reply with the saved one. The saved ones took 29 minutes.
3. Adopt the change only if more replies make a readable call that moves the task on, and turning on
   `logprobs` does not slow replies noticeably.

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
