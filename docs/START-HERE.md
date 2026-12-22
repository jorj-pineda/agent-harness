# Try Agent Harness v0.1 on macOS

This experimental developer preview requires human review.
Commands run with your account permissions. Use trusted files and review each diff.
Saved checkpoints can contain plaintext code. Keep the server on localhost.

## Install the preview

Install uv from https://docs.astral.sh/uv/ and Ollama from https://ollama.com/.
Start Ollama. You need an internet connection to download Python dependencies
and any missing models.

Open Terminal in the extracted folder that contains this guide. Run these commands.

```sh
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -c constraints.txt ./agent_harness-0.1.0-py3-none-any.whl
uv pip check
```

## Check your setup

Install pytest for this example. Copy the files so you can check the model's edits
against the originals.

```sh
uv pip install pytest==9.0.3
task_workspace="$(mktemp -d /tmp/agent-harness-demo.XXXXXX)" &&
  cp example/*.py "$task_workspace/" && echo "$task_workspace"
```

Save the printed path. If copying fails, stop here. In the same terminal, run
the setup check.

```sh
agent-harness doctor --provider ollama --model gemma4:12b \
  --workspace "$task_workspace" --check "python -m pytest -q test_calc.py"
```

Expect `blockers=0 warnings=0`. Fix any errors and run doctor again before you continue.

- If Ollama is unreachable, open the Ollama app or start `ollama serve` in another terminal.
- If the model is missing, run `ollama pull gemma4:12b`. This can download several gigabytes.
  You can also select an installed tool-calling model in both commands.
- If pytest is missing, activate the environment again with `source .venv/bin/activate`
  and repeat the pytest installation.

## Try the division bug

Doctor does not run tests or ask the model to generate an answer.
Check the starting point yourself.

```sh
python -m pytest -q "$task_workspace/test_calc.py"
```

Continue only if addition passes and division fails. Start the server in the same terminal.

```sh
agent-harness serve --provider ollama --model gemma4:12b \
  --workspace "$task_workspace" --check "python -m pytest -q test_calc.py"
```

Open http://127.0.0.1:8000/ and enter the temporary path. Choose Ollama and
create a session. Send this request.

> Fix divide in calc.py. Preserve add. Leave the tests unchanged. Run the configured check.

Review the diff and the last check. The model can stop early or overstate what
passed. Only calc.py should change. Stop the server with Ctrl+C. In the same
terminal, check the edited file against the original tests.

```sh
cmp example/test_calc.py "$task_workspace/test_calc.py"
review="$(mktemp -d /tmp/agent-harness-review.XXXXXX)" &&
  cp example/test_calc.py "$task_workspace/calc.py" "$review/" &&
  python -m pytest -q "$review/test_calc.py"
```

Expect no output from cmp and two passing tests. Inspect divide yourself.
The example tests cover only one division case.
