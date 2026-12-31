---
name: verify-agent-harness
description: Launch and drive a disposable agent-harness instance through its browser panel and Typer CLI, with a scripted local model and no paid calls. Use to prove a change to api, cli, ui, harness, tools, memory, providers, or workspace works for a user, to capture screenshots or transcripts, or to reproduce a panel or CLI bug.
---

# Verify agent-harness

Users reach agent-harness through two clients of one local FastAPI server: the browser panel at `/` and the `agent-harness` CLI. `scripts/verify.py` starts the real server with the real `serve` command, opens the real panel in headless Chromium, and records what you do.

Only the model is scripted. A stub answers at the OpenAI-compatible HTTP endpoint, so provider parsing, the agent loop, tools, storage, and both clients all run for real. A pass says nothing about model quality, or about the Ollama and Anthropic adapters.

Run every command from the repository root. Set `V` in each shell call:

```sh
V=.claude/skills/verify-agent-harness/scripts/verify.py
```

You need macOS or Linux, `git`, and [uv](https://docs.astral.sh/uv/). The script declares its own Playwright dependency, so the project gains none. If `up` reports a missing browser, install it once, using the version pinned at the top of the script:

```sh
uvx playwright@1.66.1 install chromium
```

## Launch

```sh
$V up
```

`up` syncs `.venv`, creates an empty data directory and a copy of `tests/fixtures/tiny_repo`, and starts the stub, server, and browser on free ports. It exits 0 and prints `READY` only after every doctor check passes. If a start fails, it stops what it started and keeps the logs.

The server runs outside the checkout with a scrubbed environment. It never reads the developer's `.env`, API keys, or `data/*.db`.

Instances are isolated, so several can run at once. Give each one an ID, and put `--run` before the subcommand every time: `$V --run memory up`, then `$V --run memory doctor`. Without `--run`, commands use the only live run of this checkout and refuse to guess between several.

## Doctor

```sh
$V doctor
```

This read-only check confirms four things:

- This run started the live processes, and its server bound the port.
- The API, session store, and stub answer.
- The browser shows the panel at `/`.
- The runtime source is unchanged since launch.

Run `doctor` first when anything looks wrong, and after each source edit. The server does not reload, so a source edit needs `down`, then `up`.

## Drive

Read [features/README.md](features/README.md), then follow the file for the feature you changed.

| Command | What it does |
|---|---|
| `$V browser click SELECTOR` | Clicks one element. |
| `$V browser fill SELECTOR VALUE` | Replaces the text in a field. |
| `$V browser press SELECTOR KEY` | Presses a key in an element. |
| `$V browser wait SELECTOR` | Waits up to 15 seconds for a visible element and scrolls to it. Exits 1 if it never appears. |
| `$V browser text SELECTOR` | Prints an element's text, hidden text included. |
| `$V browser goto /` | Reloads the panel and keeps its local storage. |
| `$V browser shot NAME` | Saves `NAME.png` and `NAME.aria.txt`. |
| `$V cli -- ARGS` | Runs `agent-harness ARGS` and adds `--base-url`. |
| `$V cli --stdin 'TEXT\n/quit' -- chat` | Types lines into the chat prompt. |
| `$V exec -- ARGV` | Runs a command in the disposable workspace. |

Selectors use [Playwright syntax](https://playwright.dev/docs/other-locators), such as `role=button[name="New session"]` or `#input`. `cli` and `exec` return the exit code of the command they run.

The stub picks its script from a phrase in your message:

| Phrase | What the stub asks for |
|---|---|
| `fix divide` | `read_file`, `replace_text`, `run_command` with pytest, then an answer |
| `misquote divide` | `read_file`, a `replace_text` with lost indentation that fails, a corrected `replace_text` copied from the error, `run_command` with pytest, then an answer |
| `escape divide` | `read_file`, a `replace_text` whose `new_text` has a literal backslash-n and fails, a `replace_text` corrected from the error, `run_command` with pytest, then an answer |
| `blocked check` | `read_file`, `replace_text`, a blocked `python3 test_calc.py`, the pytest command copied from the error, then an answer |
| `explain divide` | `read_file`, then an answer |
| `force edit` | `write_file` over `calc.py`, then an answer |
| `remember check` | `remember_fact`, then an answer |
| `hold turn` | Nothing for 45 seconds, so that you can cancel |

Any other message makes the turn fail, and so does a tool error in a step whose result the stub needs. To test a new model behavior, add a function to `SCRIPTS` in `scripts/verify.py`.

## Evidence

Everything lands in `/tmp/agent-harness-verify/<run>/evidence/`:

- `browser.log` lists each browser action and its result.
- `commands.log` holds each `cli` and `exec` command with stdin, stdout, stderr, and exit code.
- `model-requests.jsonl` lists the tools the app offered on each model request, and the scripted reply. A request that no script handles is logged with its last message.
- `*.png` and `*.aria.txt` come from `browser shot`.
- `server-process.log`, `model-process.log`, and `browser-process.log` hold process output.

A proof meets these standards:

- Use the panel or the CLI, as a user would. Do not write to the database or call internal functions.
- Capture the action and the state it caused. Run `wait` on the state before `shot`, because the side rail scrolls and a shot shows only the visible part.
- Check side effects separately. After an edit, read the file with `exec`. After a panel change, read the record with `cli`.
- Do not treat the stub's answer as proof. Check the file, note, or run it describes.
- Report an entry point you did not drive as not verified.

The operating system may clear `/tmp`. Copy evidence you need to keep.

## Clean up

```sh
$V down
```

`down` stops only the processes that this run started, matched by process ID and start time. It deletes the workspace, data, and browser profile, then lists the evidence it kept. Run it after a failed attempt too.
