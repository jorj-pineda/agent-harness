# Run Agent Harness from source

Use a macOS or Linux shell with Git, [uv](https://docs.astral.sh/uv/), Python 3.11+ and [Ollama](https://ollama.com/).

## 1. Install

```sh
git clone --branch v0.1.0-rc.1 https://github.com/jorj-pineda/agent-harness.git
cd agent-harness
uv sync --extra dev
```

## 2. Copy the example into a temporary directory

Start Ollama. Run these commands from the checkout in a macOS or Linux shell.

```sh
task_workspace="$(mktemp -d /tmp/agent-harness-demo.XXXXXX)" &&
  cp tests/fixtures/tiny_repo/calc.py tests/fixtures/tiny_repo/test_calc.py "$task_workspace/" &&
  echo "$task_workspace"
```

Keep the printed path. If copying fails, stop here.

## 3. Check setup before starting a session

```sh
uv run agent-harness doctor --provider ollama --model gemma4:12b \
  --workspace "$task_workspace" --check "python -m pytest -q test_calc.py"
```

Expect `blockers=0 warnings=0` for this example. Doctor checks the installation,
panel files, Ollama model list, workspace permissions, and pytest availability.
It exits with code 1 for a blocker or 2 for a usage error. Warnings alone
return 0. A hosted provider gets a configuration check only, with no API call.
Pass `--provider` with `--model` so both commands target the same provider.

Fix any reported errors and rerun the command. If Ollama is unreachable,
start the app or run `ollama serve` in another terminal. If the model is missing,
use `ollama pull gemma4:12b` or choose an installed tool-calling model for both
`doctor` and `serve`. A model download can take several gigabytes.

Doctor checks setup without running the tests or asking the model to respond.
Run the example tests yourself to confirm the starting point.

```sh
uv run python -m pytest -q "$task_workspace/test_calc.py"
```

Expect one passing test and one failure in `test_divide`.
If setup fails or the results differ, stop and check the copy before continuing.

## 4. Start the server in the same terminal

```sh
uv run agent-harness serve --provider ollama --model gemma4:12b \
  --workspace "$task_workspace" --check "python -m pytest -q test_calc.py"
```

The check applies to all sessions on this server. Restart with the right check
before working on a different project. Only run trusted code. Commands run with
your account's permissions.

## 5. Submit a task and review the result

Open [the panel](http://127.0.0.1:8000/), enter the printed workspace path,
choose **ollama**, and create a session. For terminal chat instead, open a second
terminal in the checkout and replace the example path with the printed path.

```sh
uv run agent-harness chat --workspace /tmp/agent-harness-demo.XXXXXX --provider ollama
```

Ask the agent to **fix divide in calc.py, preserve add, leave the tests unchanged,
and run the configured check**. Inspect the diff and check result. Expect only
`calc.py` to change. If the model stops early, review the [recovery guide](../demo.md).

Stop the server with Ctrl+C. In the original terminal, compare the tests and
run the original test file against the edited code in another temporary copy.

```sh
diff -u tests/fixtures/tiny_repo/test_calc.py "$task_workspace/test_calc.py"
review_dir="$(mktemp -d /tmp/agent-harness-review.XXXXXX)" &&
  cp "$task_workspace/calc.py" tests/fixtures/tiny_repo/test_calc.py "$review_dir/" &&
  uv run python -m pytest -q "$review_dir/test_calc.py"
```

Expect no test diff and two passing tests. This example checks only the cases
in the fixture. See the [walkthrough](../demo.md) for explicit budgets and checkpoints.
