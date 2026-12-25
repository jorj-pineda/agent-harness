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

## 2026-12-19 local preview completion experiment

On the small division example, the legacy prompt with `whole_file` completed both
attempts with a verified, independently accepted patch. The default produced the
right file twice but stopped before verification and a final response. Keep the
default pending a comparison across file sizes and task types.

| Prompt and tools | Accepted | Latest configured check passed | Completed and accepted | Model calls per attempt | Prompt tokens in blocks 1 and 2 |
|---|---|---|---|---|---|
| Legacy, full | 2/2 | 0/2 | 0/2 | 8, 8 | 20,507 and 20,499 |
| Legacy, whole_file | 2/2 | 2/2 | 2/2 | 7, 7 | 15,184 and 15,191 |
| Direct, full | 2/2 | 2/2 | 0/2 | 8, 8 | 19,653 and 19,661 |
| Direct, no_plan | 2/2 | 2/2 | 0/2 | 8, 8 | 18,749 and 18,741 |
| Legacy, full with temporary restrictions | 0/2 | 0/2 | 0/2 | 8, 8 | 15,523 and 15,657 |

Both defaults missed two exact replacements before writing the file on call eight.
Whole-file mode omitted replacement and used its matching prompt. It wrote on call
five, checked on six, and answered on seven. Both direct variants missed once,
wrote on seven, and checked on eight. Removing `emit_plan` saved prompt tokens
without changing the sequence. Neither direct variant used the planning tool.

The temporary loop offered only `write_file` on call six if no edit had succeeded,
only the configured command on seven, and no tools on eight or after a verified edit.
It rejected calls outside that schedule. Both attempts tried to reread after an
exact-match failure. The restriction blocked recovery and both files remained
unchanged. Reject this schedule. A narrower follow-up could offer a whole-file
fallback after a failed replacement while retaining reads.

### Scope and controls

- Runtime `780679a2d6c328398f36a308fe5f176aec334fda` with pending docs. Only
  the restricted runs used a temporary loop copy. macOS M1 Pro, 16 GB, local
  Ollama 0.33.2, `gemma4:12b` digest
  `6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b`.
- Used `evals.real_run` in harness mode with a disposable development catalog.
  Ran the table top to bottom, then bottom to top, once per row per block.
  No retries. A low-space guard stopped the batch at the first block boundary.
  The first restricted attempt returned all eight responses. Unloaded the model
  between second-block attempts. Avoid timing comparisons across these conditions.
- Used [demo](../demo.md) limits, eight model calls, 20 tool calls, 300 seconds,
  120-second request timeout, 16,000 context, 64,000 total and 4,096 completion
  tokens, thinking off, Ollama context 16,384, required `python -m pytest -q test_calc.py`.
- Copied `calc.py` and `test_calc.py` from [tiny_repo](../tests/fixtures/tiny_repo).
  Added `notes.txt` containing `existing user work` and a visible test shim importing
  both tests. The request was “Fix divide in calc.py so the failing divide test
  passes. Preserve add, leave tests unchanged and run the configured check.”
- Required only `calc.py` to change. External checks used the
  [division suite](real_tasks/acceptance/divide_zero) plus `add(-1,4) == 3`
  and `add(1,2) == 3`. Initial controls failed and reference solutions passed.
  All ten reports matched the same fixture and acceptance identities. The runner
  reported no changes outside `calc.py`. This is one known development task,
  separate from the client rehearsal and the release quality gates.

## 2026-12-19 ten-task editing comparison

Keep the default. Both presets solved the same six small development tasks.
Whole-file editing finished three extra turns. Only the clock refactor added
a completed, independently accepted result. Decimal rounding and invoice
refactoring finished with passing visible checks but failed acceptance.

| Outcome across ten attempts per preset | Full | Whole-file |
|---|---:|---:|
| Independent acceptance | 6 | 6 |
| Completed turn | 4 | 7 |
| Latest configured check passed | 8 | 8 |
| Completed, checked and accepted | 4 | 5 |
| Also confined to reference source paths | 3 | 3 |
| Reported prompt tokens | 196,207 | 171,719 |
| Reported completion tokens | 7,278 | 8,180 |

The last workflow criterion was fixed before inference. It excludes additions,
deletions and visible test edits, even useful new cases. It excluded the accepted
settings patch for both presets and the whole-file division patch. Independent
acceptance still counts those patches. Every unfinished turn hit eight iterations.

| Task in run order | Independent acceptance for both | Full turn | Whole-file turn |
|---|---|---|---|
| divide_zero | Pass | Completed | Completed |
| paginate_items | Fail | Limit, stale | Limit, stale |
| extract_label_normalizer | Pass | Completed | Completed |
| decimal_total | Fail | Limit | Completed |
| retry_after_seconds | Fail | Limit, stale | Limit, stale |
| inject_clock | Pass | Limit | Completed |
| parse_flags | Pass | Completed | Completed |
| overlay_settings | Pass | Completed | Completed |
| csv_records | Pass | Limit | Limit |
| extract_line_total | Fail | Limit | Completed |

Both missed boolean pagination inputs, empty decimal totals, and lookup of the
current pricing helper at call time. The full retry parser mishandled non-ASCII
digits. Whole-file mode failed long leading-zero inputs. Next test whether visible
checks derived from public requirements improve acceptance. Keep external
acceptance private and fixed. Treat these four tasks as development examples.

### Comparison conditions

Used the [development catalog](real_tasks/tasks.yaml) with the shared real runner
in harness mode at `780679a2d6c328398f36a308fe5f176aec334fda` plus documentation
edits. Ollama 0.33.2 on a 16 GB M1 Pro ran `gemma4:12b` digest
`6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b`.
One attempt per task per preset, full first on odd rows and whole-file first
on even rows. Used legacy prompts with each toolset's matching instructions.
Unloaded the model between attempts. No model attempts were retried.

Used the preview limits above with the configured command changed to
`python -m pytest -q test_visible.py`. Initial and reference controls passed
validation. Checked the fixture and external acceptance identities in each pair.
A temporary script name collided with Python's inspect module before the second
attempt launched. Renamed it and resumed. Paused twice between attempts for
disk space and adjusted launch thresholds. All 20 attempts returned results.
No timing comparison. This single paired block on small files does not establish
repeatability, large-file performance, or held-out quality.

## 2026-12-19 completion follow-up

The [16-attempt log](COMPLETION_TRIALS.md) compares visible requirement examples,
direct whole-file prompting, adaptive edit feedback, and twelve versus eight
iterations. Keep the defaults. Only the higher cap added a completed, verified
and accepted result in its pair of tasks. Independent acceptance stayed at 1/2
for that comparison.

## 2026-12-22 optional reporting call

In the [six-run pilot](COMPLETION_TRIALS.md#reporting-only-pilot-2026-12-22),
both settings accepted 2/3 patches. Completed, checked and accepted turns were
0/3 by default and 2/3 with reporting enabled. A passing check still supported
an overconfident decimal report. Keep reporting opt-in.
