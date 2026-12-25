Give a tool-calling model a small coding task, inspect its edits and test
results, and decide what to keep. Use the terminal or the browser panel on
your own computer. The local Ollama workflow needs no hosted model account.

**[Download the developer preview](https://github.com/jorj-pineda/agent-harness/releases/download/v0.1.0-rc.1/agent-harness-0.1.0-preview.zip)** · [SHA256SUMS](https://github.com/jorj-pineda/agent-harness/releases/download/v0.1.0-rc.1/SHA256SUMS) · [Setup guide](https://github.com/jorj-pineda/agent-harness/blob/v0.1.0-rc.1/docs/START-HERE.md)

## Try the preview

Download `agent-harness-0.1.0-preview.zip` and `SHA256SUMS` from the same
release. In their directory, run `shasum -a 256 -c SHA256SUMS` on macOS.
Expect `OK`. Extract the preview ZIP and follow `START-HERE.md` inside.
GitHub's automatic source archive uses the [source instructions](https://github.com/jorj-pineda/agent-harness/blob/v0.1.0-rc.1/docs/from-source.md).

The ZIP includes the Python wheel, dependency constraints, browser panel,
and a small calculator project with a failing test. You need [uv](https://docs.astral.sh/uv/), Python 3.11
or newer, and a model provider. Installation downloads dependencies.
The example uses local [Ollama](https://ollama.com/) with `gemma4:12b`, downloaded separately.
We tested installation on Apple Silicon macOS with Python 3.11 and 3.14.

Run `agent-harness doctor` with the same provider, model, workspace, and check
flags you plan to use with `serve`. Doctor checks setup. It does not run
your tests or verify inference. Hosted provider checks inspect configuration
only. If you choose a hosted provider, requests can send code to that provider
and incur charges.

## What happened in the preview walkthrough

With local Gemma 4 12B, both the CLI and panel produced a working division
fix but reached the iteration limit before answering. The displayed checks
were stale because the file changed after the last test run. We reran the
original tests and extra arithmetic checks on each patch. Both passed.
Treat a stale check as a reason to rerun the tests yourself.

## Review each task

- Start in a disposable copy of trusted code. Commands run with your account
  permissions. Workspace path checks and command limits provide no process
  isolation. Keep the server on localhost.
- Review the diff and rerun the original tests. A passing check covers only
  what it tested. A model can leave a working edit and still exhaust its
  budget before answering. It can also claim success on incomplete work.
- If a turn stops, inspect its saved status before resubmitting. Cancellation
  can leave edits behind. Restart with the same stores to review history.
  Continuation creates a new session. In the panel, use **Check run** or
  refresh **Saved runs** to see its outcome. Single-file reversal requires eligible
  checkpoints and matching file state. Neither action replaces a backup.
- Saved sessions and optional checkpoints can retain plaintext code locally.
  Keep credentials out of your example and protect the local data directory.

Coding quality and repeatability across models remain under evaluation.
Use this preview with human review. Unattended execution and untrusted
repositories are outside its scope.

[Live walkthrough results](https://github.com/jorj-pineda/agent-harness/blob/v0.1.0-rc.1/docs/RC1.md) · [Project overview](https://github.com/jorj-pineda/agent-harness/tree/v0.1.0-rc.1#readme)
