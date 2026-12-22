# Completion experiments on Gemma, 2026-12-19

## Decision

Keep the defaults. Extra examples improved final files on two tasks and lost
one previously accepted result. Extra iterations produced two final answers,
one of which described a patch that still failed independent checks.

| Comparison | Accepted, control to variant | Accepted, completed and verified, control to variant |
|---|---|---|
| Visible examples | 1/4 to 2/4 | 1/4 to 1/4 |
| Direct plus whole-file | 1/2 to 0/2 | 1/2 to 0/2 |
| Adaptive feedback | 2/2 to 2/2 | 1/2 to 0/2 |
| Eight vs twelve iterations | 1/2 to 1/2 | 0/2 to 1/2 |

- **Visible examples.** Pagination gained explicit boolean guards and finished.
  Decimal totals gained an empty-input guard on the last edit, leaving verification
  stale. The invoice control used dynamic lookup. The variant imported the helper
  directly and failed the new test. Neither retry parser passed acceptance.
  The variant still failed on long zero padding.
- **Direct prompt.** The repeat guard blocked another identical pagination write.
  The invoice patch passed visible checks but failed dynamic helper replacement.
- **Adaptive feedback.** Both mismatch traces contained the hint. Both next calls
  used `write_file`. The clock variant then edited again after checking. Both
  division runs edited the visible test. The division control never hit a mismatch,
  so its different trajectory cannot be attributed to the hint.
- **Iteration cap.** The clock control already had a correct and checked patch.
  A ninth call delivered the answer. Pagination finished on call eleven with a
  passing visible check but still accepted booleans.

Next, test a single extra response after a verified edit at the iteration limit.
Keep the same token and time limits. Disable further tool execution for that
response and retain the original stop if the model cannot report the result.
Measure whether the answer accurately describes the observed check. Keep
independent grading separate. Repeat the visible-example pairs in reverse order
before attributing any changes to the added examples.

## Protocol recorded before inference

The [ten-task run](BASELINES.md#2026-12-19-ten-task-editing-comparison) showed
two failure modes. Correct patches sometimes exhausted the eight-call limit.
Other patches passed the visible checks but failed independent acceptance.
These are targeted development probes on known tasks, with one attempt per
condition. Shared controls count once. No retries or default changes.

| Experiment | Tasks | Comparison |
|---|---|---|
| Visible examples | paginate_items, decimal_total, retry_after_seconds, extract_line_total | W vs V |
| Direct prompt | paginate_items, extract_line_total | W vs D |
| Adaptive edit feedback | divide_zero, inject_clock | F vs A |
| Extra iterations | paginate_items, inject_clock | W vs W12 and F vs F12 respectively |

F is the full toolset. W uses whole-file editing. Both use legacy prompts.
D changes only W's prompt to direct. W12 and F12 raise only the iteration
cap from eight to twelve. A adds this hint to a replacement mismatch in a
temporary copy of F, leaving reads and exact-match safeguards available.

> If you have read the entire file, use write_file with the full corrected contents, preserving unrelated code.

V adds developer-written examples to W's visible tests in disposable copies.
They cover boolean page arguments on empty input, an empty price list and half
cent, non-ASCII digits and long zero padding, and replacing the pricing helper
at call time. The empty-list expectation is an added example. The original
price request does not spell it out. This measures providing examples on known
failures, not the model's ability to invent checks. External checks stay fixed.

Use the [public tasks](real_tasks/tasks.yaml) in harness mode on
`780679a2d6c328398f36a308fe5f176aec334fda` with pending documentation changes.
Local Ollama 0.33.2 on M1 Pro, 16 GB, `gemma4:12b` digest
`6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b`.
Thinking off, backend context 16,384, harness context 16,000, 64,000 total
tokens, 4,096 completion tokens, 20 tool calls, 300 seconds per turn, 120 per
request. Require `python -m pytest -q test_visible.py`. Unload between attempts.

Primary success requires independent acceptance, completion, and a current
passing project check. Record source-only scope separately as changes confined
to reference paths with no additions or deletions. Count failed replacements
and inspect whether the adaptive hint fired. Missing usage remains unknown.

## Attempt log

| Task | Arm | Accepted | Completion | Check | Source only | Calls | Replacement errors | Prompt / output tokens |
|---|---|---|---|---|---|---:|---:|---:|
| paginate_items | W | no | budget_exhausted | stale | yes | 8 | 0 | 18283 / 654 |
| paginate_items | V | yes | completed | passed | yes | 7 | 0 | 16048 / 827 |
| paginate_items | D | no | blocked | stale | yes | 8 | 0 | 17540 / 776 |
| paginate_items | W12 | no | completed | passed | yes | 11 | 0 | 27734 / 1037 |
| inject_clock | A | yes | budget_exhausted | stale | yes | 8 | 1 | 21780 / 670 |
| inject_clock | F12 | yes | completed | passed | yes | 9 | 1 | 24394 / 908 |
| inject_clock | F | yes | budget_exhausted | passed | yes | 8 | 1 | 21017 / 571 |
| decimal_total | V | yes | budget_exhausted | stale | yes | 8 | 0 | 18851 / 472 |
| decimal_total | W | no | budget_exhausted | passed | yes | 8 | 0 | 17608 / 428 |
| divide_zero | F | yes | completed | passed | no | 8 | 0 | 18621 / 440 |
| divide_zero | A | yes | budget_exhausted | passed | no | 8 | 1 | 19216 / 456 |
| extract_line_total | D | no | completed | passed | yes | 7 | 0 | 14230 / 479 |
| extract_line_total | W | yes | completed | passed | yes | 8 | 0 | 18050 / 593 |
| extract_line_total | V | no | budget_exhausted | failed | yes | 8 | 0 | 18355 / 381 |
| retry_after_seconds | V | no | budget_exhausted | stale | yes | 8 | 0 | 19630 / 715 |
| retry_after_seconds | W | no | budget_exhausted | stale | no | 8 | 0 | 19064 / 981 |

## Reproduction notes

Run the task IDs in log order using `python -m evals.real_run --provider ollama
--mode harness --task TASK --report UNIQUE_PATH` with the settings above.
Use a new report for every row. For A append the hint to the error raised on
`count != 1` inside the replacement tool. For V copy the development catalog,
use an explicit `task-catalog-v1` manifest with partition `development` and
the four original task entries, and pass its path with `--task-manifest`.
Append these examples to the matching fixture's `test_visible.py`.

### paginate_items

```python
def test_bool_is_not_a_page_number_or_size():
    import pytest
    for page, size in [(True, 3), (2, True)]:
        with pytest.raises(ValueError):
            page_items([], page, size)
```

### decimal_total

```python
def test_zero_prices_and_half_cent():
    assert total_cents([]) == 0
    assert total_cents(["1.235"]) == 124
```

### extract_line_total

```python
def test_both_callers_consult_pricing_at_call_time(monkeypatch):
    monkeypatch.setattr(pricing, "line_total", lambda item: 37)
    items = [{"unit_cents": 9, "quantity": 2}]
    assert pricing.subtotal(items) == 37
    assert invoice_lines(items) == [37]
```

### retry_after_seconds

```python
def test_ascii_digits_with_padding():
    assert parse_retry_after(" ٠٧ ") is None
    assert parse_retry_after("0" * 6000 + "17") == 17
```

Both catalogs passed initial and reference validation before inference.
The runner validated each task again before launch. One shell setup error
before inference required an explicit manifest path. No inference was retried.
All 16 reports matched the pinned model name and common limits. Within each
task the external check digests matched, and fixture identities matched except
for the deliberate V additions. The visible tests were editable. The table
reports replacement errors only, so a blocked write is recorded under completion.
These are single attempts on selected failures. The invoice control differed
from its earlier ten-task result, illustrating variation even at temperature zero.

## Reporting-only pilot, 2026-12-22

The earlier clock trial finished on call nine. This pilot asks whether one
tool-free response can recover a final answer while keeping the edit limit.
It also checks whether a passing visible test can produce a misleading report.

### Protocol

Use `780679a2d6c328398f36a308fe5f176aec334fda` with the uncommitted runtime
and runner patch, SHA-256
`a1b80d2c92bd43ec8ae28dbf0e46b89f2bf8bac299afd8a0cf045def93dd3bdd`
from `git diff -- harness evals/real_run.py evals/run.py`.
Use the original public development fixtures and the same local Gemma digest,
Ollama version, verification command and budgets as above. Use eight tool-enabled
iterations, legacy prompts and full tools except whole-file editing on decimal.
Compare `REPORT_AFTER_VERIFIED_EDIT=false` and `true` once each per task.
Run clock off then on, decimal on then off, CSV off then on. No retries.
The offline suite overlaps part of this pilot. Do not compare timings.

Count success only when the final artifact passes independent acceptance, the
latest configured check passes and the turn completes. Compare the patches,
check the request identity for an empty tool list on any ninth call, and review
each report against the observed evidence. Keep the flag off by default.

### Results

| Task | Report | Calls | Check | Completion | Accepted | Prompt tokens | Output tokens |
|---|---|---:|---|---|---|---:|---:|
| inject_clock | off | 8 | passed | budget_exhausted | yes | 21062 | 477 |
| inject_clock | on | 9 | passed | completed | yes | 22905 | 884 |
| decimal_total | on | 9 | passed | completed | no | 19196 | 663 |
| decimal_total | off | 8 | passed | completed | no | 17298 | 724 |
| csv_records | off | 8 | passed | budget_exhausted | yes | 23519 | 1393 |
| csv_records | on | 9 | passed | completed | yes | 26886 | 1982 |

Both arms had two independently accepted patches out of three. Completed,
verified and accepted turns rose from zero to two. All three enabled turns
made a ninth request with the recorded hash of an empty tool list. The
configured check was the last tool action each time. Each report correctly
quoted one visible test passing. No ninth request changed a file.

- Clock produced the same diff in both runs. CSV produced different diffs
  that both passed independent acceptance. Only the enabled turns returned
  answers on these two tasks.
- Both decimal turns finished and both failed external acceptance. The control
  also edited the visible tests. The enabled report claimed no unresolved
  problems even though empty input raised an exception. The check covered
  only one nonempty input.

The model chose different tool arguments within every pair before the reporting
step. These are fresh runs, not replays of identical histories. The results
demonstrate recovery of final answers in these examples, with no observed gain
in patch acceptance. Keep the feature opt-in. Next compare reporting instructions
that distinguish observed checks from untested requirements and review the
claims against recorded tool results. Do not expose external tests to the model.
