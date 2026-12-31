# Local coding workflow

Use the shared CLI/API/panel runtime on a disposable trusted fixture first. This
example uses Jorge's already selected `gemma4:12b` on a local Ollama service. It
creates no hosted-model calls or premium supervisor. The recorded model results
and limits are in [evals/BASELINES.md](evals/BASELINES.md); completing this walkthrough
is not a model-quality comparison.

## Start the API with explicit limits

From the agent-harness checkout, install dependencies and ensure your existing
Ollama service has the selected model. In one terminal:

```sh
uv sync --extra dev
DEFAULT_PROVIDER=ollama OLLAMA_MODEL=gemma4:12b \
OLLAMA_NUM_CTX=16384 OLLAMA_THINK=false ENABLE_SUPPORT_TOOLS=false \
MAX_CONTEXT_TOKENS=16000 MAX_TOTAL_TOKENS_PER_TURN=64000 \
MAX_COMPLETION_TOKENS_PER_TURN=4096 MAX_TOOL_CALLS_PER_TURN=20 \
MAX_TURN_WALL_SECONDS=300 REQUEST_TIMEOUT_SECONDS=120 \
REQUIRE_VERIFICATION_BEFORE_FINISH=true \
PROJECT_CHECK_ARGV='["python","-m","pytest","-q","test_calc.py"]' \
uv run agent-harness serve
```

For this tiny example with Gemma, try `uv run agent-harness serve --toolset whole_file`
as the last line of the command above. Keep the preceding environment settings.
In [two local attempts](evals/BASELINES.md#2026-12-19-local-preview-completion-experiment),
the model wrote the file, verified it, and answered within eight calls. Review
the entire diff because this mode rewrites the file. Larger files remain untested
in this comparison.

These are explicit example limits, not measured optimal settings. The default
prompt remains `legacy`; `CODING_PROMPT_PROFILE=compact` is opt-in with limited
paired observations. Prompt/context and total-token gates use estimates; reported
usage can exceed an estimate. Setup consumes the dispatch deadline, while owned
cleanup, final review and storage may exceed it. Thinking/context settings are
requested backend options, not backend attestation. The check command is global
server configuration: change it for a different project before submitting work.

Settings can also come from a local `.env`, which may contain credentials. Do not
commit or include that file in model-visible artifacts. No support corpus or
embedding model is needed with support tools disabled. Choose hosted endpoints
explicitly with a separate call budget; there is no automatic paid fallback.

## Open a disposable fixture

In another terminal, from the same checkout:

```sh
task_workspace="$(mktemp -d /tmp/agent-harness-demo.XXXXXX)"
cp tests/fixtures/tiny_repo/calc.py tests/fixtures/tiny_repo/test_calc.py "$task_workspace/"
uv run agent-harness chat --user-id demo-user --provider ollama \
  --workspace "$task_workspace" --checkpoints
```

Ask: `Fix divide in calc.py so the failing divide test passes. Preserve add and run
the configured check.` The copy protects the vendored fixture from demo edits.
Checkpoints opt into bounded plaintext source copies in local SQLite; keep this
disposable path until you finish inspecting or reversing its changes.

For the panel, open **http://127.0.0.1:8000/**, enter that absolute disposable path,
choose `ollama`, opt into turn checkpoints if wanted and create a new session.
The panel and CLI are thin HTTP clients of the same runtime.

## Review and recover explicitly

Review completion/check status, changed paths, bounded diffs and tool errors.
A `passed` check is observed execution evidence, not independent task acceptance.
`verification_ran` is retained as a legacy pass indicator; `confidence` is a
read/tool heuristic and cannot establish answer or patch correctness. Unavailable,
stale, failed, not-run and missing evidence stay distinct. Compare the artifact
against the requested behavior, including cases beyond the visible fixture test.

Saved `run` lookups check the requested run and owner; `runs` also checks any
session/submission-key filters before showing results. An inconsistent response
is a lookup failure, not missing evidence or permission to resubmit. These identity
checks preserve optional historical evidence and do not grant resume permission.

The CLI prints the session ID and submission key. `/check` inspects a pending
submission; `/retry` repeats only its exact retained input/key. New messages are
blocked after an uncertain outcome. Type `/quit` to exit. The separate
`uv run agent-harness cancel SESSION_ID --user-id demo-user` command requests
cancellation and returns before final settlement. The CLI accepts only the
server's HTTP202 `requested` acknowledgment. A lost or invalid response is
unconfirmed: inspect saved run/session evidence before new work; cancellation
may still be running or settling. Neither CLI cancellation path automatically
retries or prints a transport exception payload. The server waits for owned
cleanup before final reporting; it cannot promise remote inference/billing or
synchronous workers stop immediately.

The panel's **Cancel turn**, **Check run** and explicit retry controls use
the API boundaries. A stream disconnect leaves app-owned work running under its
budgets; it never triggers an automatic edit-producing POST fallback. Reload
restores pending references without submitting them. Forgetting a reference does
not cancel server work.

After an API restart, inspect **Saved runs** in the panel, or:

```sh
uv run agent-harness runs --user-id demo-user
uv run agent-harness run RUN_ID --user-id demo-user --json
uv run agent-harness memory --user-id demo-user
```

Replace `RUN_ID` with an actual printed ID. Saved history stays read-only. Explicit
continuation forks require fresh scoped workspace/configuration/transcript/context
checks and acknowledgment of uncaptured state; older/changed/unknown profiles may
require a fresh session. Explicit reversal is single-file, hash/mode guarded and
preserves other paths. `revert-status` checks the requested owner and submission
key before showing a saved journal record. Its status is historical, not a fresh
check of current file bytes, and lookup never replays the action.
Checkpoint metadata commands check the requested session and selected checkpoint
before display. If a capture response cannot be confirmed, its outcome stays
unknown; inspect saved metadata before deciding whether to submit another capture.
Saved run/history, checkpoint and revert displays show terminal control characters
as literal escapes, keeping line feeds, tabs and normal Unicode readable. `--json`
preserves the original saved values.
`tool-progress` binds metadata to the requested run and supported read-only coverage.
Observed tool events remain metadata, not proof of dispatch, acceptance or permission
to resume; missing events do not establish that no edits occurred.
`transcript-review` rejects unsupported or contradictory structure diagnostics
before display. A valid result covers normalized tool-call/result structure only;
it does not establish answer correctness, current workspace state or permission to resume.
`workspace-review` rejects unsupported review/mode states and inconsistent path
counts or truncation. Busy, unavailable and unrecorded evidence remain distinct.
The comparison remains scoped and non-atomic, including separate ignored-entry limits.
`configuration-review` accepts only supported review and nested state labels and
rejects responses claiming resume support. Context numbers remain estimates;
matching configuration and estimated fit do not grant continuation permission.
These four review views also render terminal controls as literal escapes while
preserving Unicode, line feeds and tabs. Raw `tool-progress --json` stays unchanged.
Checkpoint/reversal controls and CLI commands are documented
in [the archived technical reference](https://github.com/jorj-pineda/agent-harness/blob/467bf1e67c9feea1617121d335fd23552a0d9d8b/old_README.md). Never reset a dirty repository to recover a run.

## Keep evaluation evidence separate

```sh
report_dir="$(mktemp -d /tmp/agent-harness-contracts.XXXXXX)"
uv run python -m evals.run --providers ollama,anthropic,openai \
  --check --report "$report_dir/coding.md"
uv run python -m evals.run --scenarios evals/scenarios_support.yaml \
  --providers ollama,anthropic,openai --check --report "$report_dir/support.md"
```

Those matrices use scripted responses/tools and validate mechanics. Adding
`--live` uses inference with simulated tools; it still does not produce or grade
real repository patches. Real coding evaluations use [evals/real_tasks](evals/real_tasks),
disposable workspaces and immutable external acceptance. Existing raw results are
preserved by using unique report paths. No offline test proves model improvement.

## Execution limits and troubleshooting

| Observation | Next action |
|---|---|
| Model unavailable or load failure | Inspect your selected local backend/model; stop and resolve setup before another run. |
| No file tools | Create a session with the intended absolute workspace path. |
| Budget-exhausted/incomplete | Inspect preserved diffs/errors; narrow the task or explicitly revise limits. |
| Unavailable/failed/stale check | Inspect the attempt and configured argv; rerun the relevant check after the latest edit. |
| Lost response or stream | Inspect the exact saved submission; use an explicit same-key retry only if appropriate. |
| Saved continuation blocked | Inspect review diagnostics; changed/unknown evidence does not grant permission to edit. |

Path validation and command allowlists are not process isolation. Tests/npm scripts
execute trusted repository code with host permissions. Admission coordinates one
harness process, not editors, other API workers or external writers. Checkpoints
exclude some paths/metadata and are not an atomic whole-workspace restore.
Cross-process coordination, untrusted-code isolation, full reconciliation, context
compaction, runtime model switching and broader held-out/project acceptance remain
roadmap work. Named
profiles can already be configured and selected at server startup; see the
[archived profile configuration](https://github.com/jorj-pineda/agent-harness/blob/467bf1e67c9feea1617121d335fd23552a0d9d8b/old_README.md#named-startup-model-profiles).

This walkthrough assumes a source checkout with development dependencies. Wheels
now include the panel; [fresh installation observations](WHEEL_INSTALLATION.md)
cover lock-constrained runtime installs outside the checkout on macOS/Python 3.11
and 3.14. Project check dependencies still need separate installation. See the
[release checklist](RELEASE_CHECKLIST.md) for the unmet release gates.

Legacy Docker/support smoke observations remain in [evals/LIVE.md](evals/LIVE.md).
They are historical environment observations, not a recommendation to spend money
or change your running containers. This walkthrough uses neither Docker nor support
resource initialization.

## Optional final report

Set `REPORT_AFTER_VERIFIED_EDIT=true` in the server environment to try one
additional text response when the tool iteration limit is reached. Set
`PROJECT_CHECK_ARGV` or use `serve --check` to identify the required check.
The default is off. This option can cost one more model request per eligible
turn, including on hosted providers.

The turn must have a successful file edit, a passing configured check after
the latest edit, and no unresolved edit block. The request shares the existing
time and token budgets. The server offers no tools and rejects tool calls in
the reply. Empty, truncated or tool-requesting replies keep the iteration stop.
A report can summarize the check but cannot establish independent correctness.
See the [pilot log](evals/COMPLETION_TRIALS.md#reporting-only-pilot-2026-12-22).
