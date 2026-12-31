# Coding turn

A user sends a coding task, watches each tool call appear, and reviews the diff and check result. The user can cancel a turn that is still running.

## Sub-features

- `turn-panel` runs a task from the panel and shows tool cards and the turn review.
- `turn-cli` runs a task from the terminal chat and prints the same review.
- `turn-edit-recovery` shows a rejected edit, the reason, and the corrected edit.
- `turn-cancel-panel` stops a running turn from the panel.
- `turn-cancel-cli` stops a running turn from a second terminal.

## How to get to it (user POV)

- Choose **New session** in the panel, type a task, and press Enter or choose **Send**.
- Run `agent-harness chat` and type a task.
- Choose **Cancel turn** in the panel while a turn runs.
- Run `agent-harness cancel SESSION_ID` while a turn runs.

## Driving it with verify.py

Preconditions: the baseline in [README.md](README.md).

- **Confirm the bug.** Run `$V exec -- python -m pytest -q`. It exits 1 and names `test_divide`.
- **Open a session.** Run `$V browser click 'role=button[name="New session"]'` and `$V browser wait 'text=Active tool policy: standard'`.
- **Send the task.** Run `$V browser fill '#input' 'Please fix divide'` and `$V browser press '#input' Enter`.
- **Wait for the review.** Run `$V browser wait 'text=completion: completed'` and `$V browser wait 'text=checks: passed'`.
- **Check the tool cards.** Run `$V browser text '#messages'`. It shows `read_file`, `replace_text`, and `run_command`, with pytest reporting `2 passed`.
- **Capture the panel.** Run `$V browser shot coding-turn`. The image shows the tool cards and `modified: calc.py`.
- **Confirm the edit.** Run `$V exec -- grep -n 'return a / b' calc.py` and `$V exec -- python -m pytest -q`. Both exit 0.
- **Cancel from the panel.** Run `$V browser fill '#input' 'hold turn'`, `$V browser click 'role=button[name="Send"]'`, and `$V browser click 'role=button[name="Cancel turn"]'`. Then `$V browser wait 'text=completion: cancelled'` succeeds.
- **Capture the cancelled turn.** Run `$V browser shot cancelled-turn`.
- **Start another held turn.** Run `$V browser click 'role=button[name="New session"]'`, `$V browser wait 'text=Active tool policy: standard'`, `$V browser fill '#input' 'hold turn'`, `$V browser press '#input' Enter`, and `$V browser wait 'role=button[name="Cancel turn"][disabled=false]'`.
- **Cancel from the CLI.** Run `OWNER=$($V browser text '#memory-owner' | sed 's/Owner: //')`, then `SESSION=$($V cli -- runs --user-id "$OWNER" | awk '$2 == "running"' | sed 's/.*session=//')`, then `$V cli -- cancel "$SESSION" --user-id "$OWNER"`. The command exits 0, and `$V browser wait 'text=completion: cancelled'` succeeds.
- **Use the terminal chat.** Run `$V cli --stdin 'explain divide\n/quit' -- chat`. It prints `calc.py has 9 lines` and `status=completed checks=not_run`.

To drive `turn-edit-recovery`, start from a fresh `up`:

- **Send the task.** Open a session as above, then run `$V browser fill '#input' 'misquote divide'` and `$V browser press '#input' Enter`.
- **Wait for the review.** Run `$V browser wait 'text=completion: completed'` and `$V browser wait 'text=checks: passed'`.
- **Check the rejected edit.** Run `$V browser text '#messages'`. It shows one `replace_text` error containing `only in whitespace`, then a second `replace_text` that succeeds.
- **Capture the panel.** Run `$V browser shot edit-recovery`.
- **Confirm the edit.** Run `$V exec -- grep -n '    return a / b' calc.py` and `$V exec -- python -m pytest -q`. Both exit 0.
- **Check an escaped line break.** Repeat from a fresh `up` with `escape divide`. The rejected edit's error contains `new_text contains the two characters backslash and n`, and `calc.py` ends with `return quotient`.
- **Check a blocked command.** Repeat from a fresh `up` with `blocked check`. The first `run_command` error names the configured check, `["python", "-m", "pytest", "-q"]`. The second `run_command` exits 0, and the panel shows `completion: completed`.

## Gotchas

- `checks: passed` covers only the configured command. Read the file as well.
- A cancelled session is read-only. Create a new session before you send another task.
- A failed turn, such as a message with no script, locks the panel. `role=button[name="Forget pending"]` unlocks it.
- `agent-harness chat` exits 0 even when a turn fails. Read `status=` and the answer, not the exit code.
- **Cancel turn** is enabled only while a turn runs. The hold lasts 45 seconds.
- `fix divide` edits the file only once per workspace. A second attempt gets a `replace_text` error, and then pytest still passes.
