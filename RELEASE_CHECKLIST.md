# Current release checklist

**Disposition: experimental, trusted-local, supervised use. Unattended coding release remains no-go.**

## v0.1 developer preview

Require G0, G1, G2, and G5 for this supervised preview. G3 and G4 remain
open for stable coding claims. Recheck the exact candidate before publication.
Jorge approved [the supervised prerelease](https://github.com/jorj-pineda/agent-harness/releases/tag/v0.1.0-rc.1) on 2026-12-22.

[RC1 evidence and artifact hashes](docs/RC1.md) identify the frozen local
download. [Release notes](RELEASE_NOTES.md) describe scope and limitations.
The release uses the tested RC1 ZIP unchanged. The tag adds documentation and presentation updates.

## Release gates

| Gate | Current evidence | Required action |
|---|---|---|
| G0 Mechanics | Passed on the [RC1 snapshot](docs/RC1.md) | Repeat if the candidate changes. |
| G1 Scope | RC1 protocol recorded before inference | Record the revision, task, model identity, backend, settings, budgets, attempts, and pass criteria before launch. |
| G2 Clients and recovery | RC1 recovery exercised in both clients. Both direct tasks exhausted their budgets. | Keep the incomplete turns visible in release notes. |
| G3 Coding quality | Historical follow-up accepted 2/10 | Independently accept at least 8/10 agreed real coding tasks within budget without manual repair. |
| G4 Repeatability | Open | Repeat same-model comparisons, report raw counts for at least two models, and evaluate a fresh held-out catalog. Retired v1 is ineligible. |
| G5 Distribution and decision | RC1 installed outside the checkout and approved for supervised use. | Recheck any replacement build. |

## Candidate verification

- [x] Record the candidate revision, platform, Python version, and G0 results.
- [x] Follow [wheel installation](WHEEL_INSTALLATION.md) outside the checkout.
      Check CLI help, panel assets, API schema, and session creation without
      development dependencies. Install project test dependencies separately.
- [x] Freeze the [walkthrough](demo.md) settings under G1. Use a fresh disposable
      fixture per client and enable checkpoints. Record an unrelated file's
      contents before submission.
- [x] In each client, fix the division bug. Review the diff, run the original
      test against the changed source, and verify the tests and unrelated file
      stayed intact. Record actual completion and check status.
- [x] In separate attempts, cancel an active turn, restart the API with the same
      stores, inspect the saved run, and explicitly fork an eligible continuation.
      Reverse an eligible single-file change. Verify prior bytes and unrelated
      work after each action. Record failures and blocked actions.
- [x] Publish known limits in the release notes, including host command execution,
      plaintext checkpoints, model failures, and the open quality gates.
      Record the release decision before tagging or distributing anything.

On `780679a`, the offline suite passed with 2,482 tests. Both 90-case scripted
matrices passed. Clean, lock-constrained wheel installs on macOS with Python
3.11.15 and 3.14.5 passed dependency checks and CLI help. In-process HTTP
checks served the panel, JavaScript, and API schema and created a session.
These checks used no model inference.

## Download rehearsal, 2026-12-22

The local preview ZIP used the working tree at `780679a` with pending changes.
It included the wheel, runtime constraints exported from the lock, a macOS
quick start, and the two example files. Its SHA-256 was
`78d316d0e468ced33a8f98d9e67c87748334160362a335912bb9edcb2966eb2d`.

On macOS 26.7.3 arm64, fresh installs from the extracted ZIP passed on Python
3.11.15 and 3.14.5 outside the checkout. Both passed dependency checks and CLI
help. The installed server served the panel, its assets, and the API schema,
and created a session without pytest installed. After installing pytest 9.0.3,
each disposable example passed addition and failed division as expected.
Both files matched the originals.

No model ran. G2 and G5 remain open. Rebuild from the approved revision,
repeat these checks and the live walkthrough, and record the release decision.
For the proposed GitHub prerelease, attach the tested ZIP and its checksum.
Point the website download button at that version's ZIP after publication.

## Live preview rehearsal, 2026-12-19

Source runtime `780679a`, pending documentation edits, macOS 26.7.3, M1 Pro
with 16 GB, Python 3.14.5, local Ollama 0.33.2, `gemma4:12b` digest
`6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b`.
Used the [demo settings](demo.md), legacy prompt, full tools, eight iterations,
checkpoints, temporary stores, and four disposable fixture copies with unrelated
notes. One direct attempt and one separate cancellation per client. Each
cancelled session received one explicit fork after restart.

| Client and run prefix | Completion | Last check | Independent replay |
|---|---|---|---|
| CLI `3af3a50c` | Budget exhausted | Stale | Passed |
| Panel `54409a0a` | Budget exhausted | Stale | Passed |
| CLI `b0a75a8f` | Cancelled | None | Original bytes |
| Panel `04332264` | Cancelled | None | Original bytes |
| CLI fork `daca5508` | Budget exhausted | Passed | Passed |
| Panel fork `882626e2` | Completed | Passed | Passed |

The direct request asked for the division fix, preservation of add and tests,
and the configured check. The forks explicitly supplied `a / b` and the pytest
command. Treat these as recovery checks only. Each edited copy passed the original
tests plus fractional division, negative division, and an additional addition case.
All four single-file reversals restored the original source and reproduced the
expected failing division test. Tests and unrelated notes remained unchanged.

The first restart failed with a SQLite I/O error when the disk filled. After
unloading the model and removing temporary wheel environments, both databases
passed integrity checks. Both clients retrieved saved runs after restart.
Check free space during local inference. Investigate failed exact replacements
and the lack of time for verification and final reporting before changing defaults.
This rehearsal does not establish general coding quality or approve a release.

## Recorded real-model highlights

- **Ten-task project follow-up:** 2/10 accepted and completed-and-accepted.
- **Public 3-task pilot (Gemma4:12b, 6 cells):** 4/6 accepted (`divide_zero` 2/2, `extract_label_normalizer` 2/2, `paginate_items` 0/2).
- **Visible-check contrast on `paginate_items` (Gemma4:12b, 8 cells):** control 0/4 vs explicit bool check 4/4 (known-task development evidence only).

See [evals/BASELINES.md](evals/BASELINES.md) and [roadmap.md](roadmap.md).

## Doctor and installed CLI rehearsal, 2026-12-22

Pre-run scope for one local CLI attempt, frozen before inference. The preview
ZIP came from `780679a2d6c328398f36a308fe5f176aec334fda` plus working changes.
SHA-256 `eaece273876578509cc0eb84bd88221caab875f78c86e61d4e6487891d188a80`.
Use macOS 26.7.3 arm64, Python 3.11.15, Ollama 0.33.2 and `gemma4:12b`
digest `6114515d63c17436a7c0417d82820ac65ad643e2806c5a3c89cb62846436ed0b`.
Use the [demo](demo.md) limits, 8 iterations, 20 tool calls, 300 seconds,
120 seconds per request, 16,384 Ollama context, thinking off, 16,000 context,
64,000 total and 4,096 completion tokens. Use legacy prompts, full tools,
checkpoints, temporary stores and no extra reporting call.

Use the [ZIP guide](docs/START-HERE.md) prompt and check on a fresh example copy.
Require a clean doctor result, the expected initial division failure, only
`calc.py` edited, unchanged tests and unrelated notes, and both original tests
passing on an independent copy. Report the final answer and last check separately.
This exercise does not cover cancellation or the interactive panel.

Fresh extractions on Python 3.11.15 and 3.14.5 passed dependency checks,
CLI help, panel asset requests, API schema retrieval, and session creation.
Doctor blocked on missing pytest, an unreachable Ollama endpoint, and an
uninstalled model in separate probes. With pytest 9.0.3 and the selected
model available, both installations reported zero blockers and warnings.
The untouched example passed addition and failed division as intended.
Doctor itself made no inference calls.

The offline suite passed on Python 3.14.5 with 2,545 tests, five deselections,
and one Chroma deprecation warning. Ruff lint and format, the project's
configured mypy check, and both 90-case
scripted contract checks passed. A separate mypy run including the CLI found
the same six existing errors in `cli/main.py` as at `780679a`. The new doctor
module and its tests added none.

Installed CLI run `b2f492c89cf7453ea488d518fc4aa9dd` passed the fixture
acceptance checks. Only `calc.py` changed among the reviewed source files.
The patch returned `a / b` and removed one blank line. The test file and
unrelated note retained their original bytes. The configured check was current
and passed. Both original tests passed again in a separate directory.

**Completion failed.** Two exact replacements found no match. The model
reached the eight-iteration cap without a final answer. Keep this failure
visible even though the example passed. This single rehearsal does not measure
model quality. Repeat the full client and recovery checklist on the frozen
candidate before a release decision.
