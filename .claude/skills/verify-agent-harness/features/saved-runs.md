# Saved runs

A user reopens a finished run after a reload, or from the terminal, and sees the same completion, check, and diff. Looking at a run submits no work.

## Sub-features

- `runs-panel` lists and opens saved runs after a page reload.
- `runs-cli-list` lists the same runs in the terminal.
- `runs-cli-show` prints one run in full.

## How to get to it (user POV)

- Choose **Refresh history** in the panel, then choose a run.
- Run `agent-harness runs`.
- Run `agent-harness run RUN_ID`.

## Driving it with verify.py

Preconditions: the baseline in [README.md](README.md).

- **Create a run.** Run `$V browser click 'role=button[name="New session"]'`, `$V browser wait 'text=Active tool policy: standard'`, `$V browser fill '#input' 'fix divide'`, `$V browser press '#input' Enter`, and `$V browser wait 'text=completion: completed'`.
- **Reload the panel.** Run `$V browser goto /` and `$V browser wait 'text=No turn yet.'`.
- **Open the run.** Run `$V browser click 'role=button[name="Refresh history"]'`, `$V browser click 'role=button[name=/fix divide/]'`, and `$V browser wait 'text=lifecycle: finished'`.
- **Check the review.** Run `$V browser text '#envelope'`. It shows `completion: completed`, `checks: passed`, and the `calc.py` diff.
- **Capture the panel.** Run `$V browser shot saved-run`.
- **List from the CLI.** Run `OWNER=$($V browser text '#memory-owner' | sed 's/Owner: //')`, then `$V cli -- runs --user-id "$OWNER"`. It prints one `finished` run.
- **Show from the CLI.** Run `RUN_ID=$($V cli -- runs --user-id "$OWNER" | cut -d' ' -f1)`, then `$V cli -- run "$RUN_ID" --user-id "$OWNER"`. The run ID and diff match the panel.

## Gotchas

- `agent-harness runs` without `--user-id` lists only `cli-user` runs, so panel runs look missing.
- History buttons are disabled during a turn.
- An opened run is for review. Create a new session to send another task.
- These steps reload the page, not the server. They do not prove that runs survive a server restart.
