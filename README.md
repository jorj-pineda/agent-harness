<p align="center">
  <img src="docs/mark.svg" width="104" height="104" alt="Agent Harness logo">
</p>

<h1 align="center">Agent Harness</h1>

<p align="center"><strong>Bring your own model. Review every edit.</strong></p>

<p align="center">
  Give a coding task to a local model and inspect the diff, test results and tool calls<br>
  in your terminal or browser.
</p>

<p align="center">
  <a href="https://github.com/jorj-pineda/agent-harness/releases/download/v0.1.0-rc.1/agent-harness-0.1.0-preview.zip"><strong>Download v0.1 developer preview (ZIP)</strong></a>
  &nbsp; · &nbsp; <a href="https://github.com/jorj-pineda/agent-harness/releases/tag/v0.1.0-rc.1">Release notes and checksum</a>
</p>

<p align="center">Python 3.11+ · uv · Tested on Apple Silicon macOS</p>

## Local agent panel

![Agent Harness showing a calculator fix, tool calls and pytest output](docs/panel.png)

*The [scripted demo](docs/README.md) uses real file edits and tests. See the
[live Ollama walkthrough](docs/RC1.md) for results with Gemma 4 12B.*

## What you can do

- **Choose a model.** Run locally with Ollama or connect to OpenAI, Anthropic or an OpenAI-compatible endpoint.
- **Set limits.** Choose a workspace, cap time and tool calls, and specify the test command for the task.
- **Inspect the result.** See which files changed, whether the last check covers the latest edit and why the run stopped.
- **Pick up after a stop.** Review saved runs after a restart, fork a continuation or reverse an eligible file change with checkpoints.

## Quick start

The preview is a Python package. The ZIP includes the browser panel, a setup
guide and a calculator with one deliberately failing test.

1. Install [uv](https://docs.astral.sh/uv/) and start [Ollama](https://ollama.com/).
   The example uses `gemma4:12b`. Download the model separately with `ollama pull gemma4:12b`.
2. [Download the ZIP](https://github.com/jorj-pineda/agent-harness/releases/download/v0.1.0-rc.1/agent-harness-0.1.0-preview.zip), extract it and follow
   [START-HERE.md](docs/START-HERE.md). Run `agent-harness doctor` to check the installation before starting the server.
3. Open [the local panel](http://127.0.0.1:8000/), create a session in the temporary workspace and try this request.

> Fix divide in calc.py. Preserve add. Leave the tests unchanged. Run the configured check.

Expect only `calc.py` to change. Review the diff and rerun the original tests.
In our walkthrough the model fixed the bug but ran out of iterations before
answering. A **stale** result means the file changed after the last check.

> [!WARNING]
> Use trusted code in a disposable workspace. Commands run with your account permissions.
> Keep the server on localhost. Checkpoints can store plaintext code, and hosted providers
> can receive code and charge for requests.

## Run from source

Follow the [source setup guide](docs/from-source.md) for the CLI and browser walkthrough.
Both clients use the same local FastAPI server, model adapters and SQLite stores.

## Project resources

[Recovery guide](demo.md) · [Roadmap](roadmap.md) · [Evaluation results](evals/BASELINES.md) ·
[Release checklist](RELEASE_CHECKLIST.md) · [Development guide](AGENTS.md)
