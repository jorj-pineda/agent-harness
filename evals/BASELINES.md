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
  In 19 of those runs the model was told "Your final reply was empty" instead. The other 10 had no
  steps left.
- All 10 `pytest` calls came from the scripted runs with the old blocked-command error. None came
  from the matching runs with the new error, which names the exact command.
- In total, 36 of the 46 runs carried on after the existing retry. The other 10 had no steps left.
- 44 of the 46 runs passed their task tests, but only 16 ended as completed. Of the 181 runs with no
  empty reply of any kind, 105 ended as completed. The tasks differ, so this does not prove that
  dropped calls stop runs from completing.

**6 were replies Ollama left unfinished.** All six came from `retry_after_seconds`, and all six runs
failed. The replies had no finish reason and no token counts. In Ollama's source, that happens when
it receives more than 30 matching chunks of text in a row, or when its model process ends the stream
early. Either way it returns HTTP 200 with `done: false`. The saved runs cannot show which happened.
The harness already marked these runs incomplete, but blamed missing token counts. It now reports
that the model server stopped before finishing, and never runs tool calls from such a reply.

### What could recover a dropped call

An empty reply is a strong hint of a dropped call, but not proof. The token count cannot separate a
lost call from hidden thinking. Two changes are worth testing, and neither has been tried on a live
model:

- **A clearer retry message.** It would say that the reply had no text or readable tool call, and
  that no tool ran. This needs nothing new from Ollama.
- **Naming the lost call.** By Ollama's source, a request with `logprobs: true` should also return
  the text chunks behind a dropped call, so the harness could say which call was unreadable.

The smallest test takes about an hour of local model time and no full runs. Every request can be
rebuilt from the saved runs and matches its recorded hash.

1. For the 36 runs that carried on, send the retry request twice: once with today's message and once
   with the clearer one. Change only the message. The 36 saved replies took 29 minutes in total.
2. Adopt the clearer message if more replies make a readable call that moves the task on.
3. Resend one `pytest` request with `logprobs` on. If the call is dropped again, check whether the
   returned text identifies it. Build on `logprobs` only if it does and step 2 was not enough.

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
