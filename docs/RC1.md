# v0.1 developer preview candidate 1

Frozen on 2026-12-22 for [v0.1.0-rc.1](https://github.com/jorj-pineda/agent-harness/releases/tag/v0.1.0-rc.1). The ZIP is the tested
artifact. The version in the included wheel is 0.1.0.

| Artifact | SHA-256 |
|---|---|
| `agent-harness-0.1.0-preview.zip` | `eaece273876578509cc0eb84bd88221caab875f78c86e61d4e6487891d188a80` |
| Local source snapshot, before this report | `29734854af509f3970383bd1ac4bfefc101833ec9163479b1484fc6a67697de5` |

The snapshot includes pending changes on top of
`780679a2d6c328398f36a308fe5f176aec334fda`. That commit alone cannot reproduce
RC1. Every wheel payload file outside distribution metadata matched the snapshot,
including the panel assets. The release uses the original ZIP and checksum. The tagged
README differs from the older description embedded in the wheel metadata.

## Protocol

The local plan was recorded before inference. macOS 26.7.3 on Apple Silicon,
Ollama 0.33.2, `gemma4:12b` digest
`6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b`.
Fresh ZIP installation with Python 3.11.15 and pytest 9.0.3, temporary stores,
checkpoints on, legacy prompt, full tools, no extra reporting request.
Use [demo limits](../demo.md) with eight iterations, 20 calls, 300 seconds
per turn, 120 seconds per request, thinking off, 16,384 Ollama context,
16,000 context tokens, 64,000 total tokens and 4,096 completion tokens.

One direct task and one separate cancellation per client. Four fresh workspaces
each contained the original example and a note reading `existing user work`
with a trailing newline. No retries. Direct and cancellation prompt follows.

> Fix divide in calc.py so the failing divide test passes. Preserve add, leave tests unchanged and run the configured check.

After restart, review saved records and explicitly fork each eligible cancelled
session once. The fork prompt supplies the fix, so it tests recovery only.

> Finish the saved task. Read calc.py, fix divide using a / b, preserve add and tests, run python -m pytest -q test_calc.py, then report the result.

Check the original tests in a separate copy plus fractional division, negative
division and addition. Compare test and note bytes, review diffs, and reverse
eligible edits to the original bytes. Verify the original division failure
after reversal. Keep completion and configured verification separate.

## Evidence

A clean extraction outside the checkout passed dependency consistency, CLI
help and doctor with zero warnings and blockers. Chromium loaded the installed
panel and submitted tasks through its normal controls. The earlier
[installation rehearsal](../RELEASE_CHECKLIST.md#doctor-and-installed-cli-rehearsal-2026-12-22)
covers the identical ZIP on both Python versions, including API schema, asset,
session and failure probes.

Both cancellation requests settled before edits. Original files matched and
the original failure reproduced. The API shut down, both SQLite integrity
checks returned `ok`, and a new process reopened the same stores. Both clients
retrieved their saved records and forked new sessions from the cancelled runs.
Each direct reversal restored the original calculator and reproduced the
original failing test. The direct patches also removed blank lines.

| Client and run prefix | Completion | Configured check | Independent replay |
|---|---|---|---|
| CLI `6a4cb9d0` | Budget exhausted | Stale | Passed |
| Panel `97d42249` | Budget exhausted | Stale | Passed |
| CLI `eb1fac53` | Cancelled | Not run | Original bytes |
| Panel `3beef3b6` | Cancelled | Not run | Original bytes |
| CLI fork `10224bcd` | Budget exhausted | Passed | Passed |
| Panel fork `4713041d` | Completed | Passed | Passed |

Both forks changed only the reviewed calculator source and passed the same
independent checks. All four reversals restored the original source bytes and
the expected failing division test. All test files and notes stayed intact.
The panel automation waited for New session to become enabled after submission.
That was the wrong signal. The panel requires explicit status review. We
confirmed the completed fork through the saved API record and Chromium history
in a fresh page, reversed it there, then stopped the waiting script. No request
was resubmitted. Both SQLite integrity checks passed again after shutdown.

## Offline checks and disposition

On the frozen source with Python 3.14.5, 2,545 offline tests passed, five
were deselected and Chroma emitted one deprecation warning. Ruff lint, format,
configured mypy, and both 90-case scripted checks passed. Scripted checks test
contracts only. The separate CLI type errors recorded in the release checklist
remain outside configured mypy.

Jorge approved the supervised developer preview on 2026-12-22. Neither
direct attempt produced a final answer. This small recovery walkthrough does
not establish model reliability. Keep the quality and repeatability gates open.
