# Inspection-only session

A user opens a session that can read files but cannot edit them, run commands, or write memory. A model that tries to edit is stopped, and the files stay unchanged.

## Sub-features

- `inspect-panel` creates the session from the panel and shows its policy.
- `inspect-block` stops an edit that the model requests anyway.
- `inspect-cli` creates the session from the terminal and reads a file.

## How to get to it (user POV)

- Select **Inspection only (new session)** in the panel, then choose **New session**.
- Run `agent-harness chat --inspection-only`.

## Driving it with verify.py

Preconditions: the baseline in [README.md](README.md).

- **Open the session.** Run `$V browser click '#inspection-only'`, `$V browser click 'role=button[name="New session"]'`, and `$V browser wait 'text=Active tool policy: inspection only (server acknowledged)'`.
- **Request an edit.** Run `$V browser fill '#input' 'force edit'` and `$V browser press '#input' Enter`.
- **See the block.** Run `$V browser wait 'text=completion: blocked'`. The review requests attention and lists no touched files.
- **Capture the panel.** Run `$V browser shot inspection-blocked`.
- **Confirm the file.** Run `$V exec -- grep -n 'return 0.0' calc.py`. It exits 0, so the overwrite never happened.
- **Read from the CLI.** Run `$V cli --stdin 'explain divide\n/quit' -- chat --inspection-only`. It exits 0, prints `Tool policy: inspection only (server acknowledged)`, and answers `calc.py has 9 lines`. The stub takes that count from the `read_file` result, so a failed read cannot produce it.
- **Confirm the offered tools.** Read `model-requests.jsonl` in the evidence directory. `tools_offered` contains no `write_file`, `replace_text`, `run_command`, or `remember_fact`.

## Gotchas

- The checkbox applies to the next new session, not to the open one.
- Prove the block with `force edit`. A model that never asks for an edit does not test the gate.
- `checks: not_run` is correct here, because the session cannot run commands.
