# Single-file reversal

A user undoes one file change from a saved run. The file returns to its earlier content, and the source session closes to new work.

## Sub-features

- `revert-panel` reverses a file from the panel after an acknowledgment.
- `revert-cli` reverses a file from the terminal.
- `revert-status` reads the saved outcome without repeating the action.

## How to get to it (user POV)

- Select **Save turn captures** before **New session**. After the turn, open the saved run and expand **Reverse one checkpoint difference**.
- Run `agent-harness revert-file RUN_ID PATH --request-id KEY` for a run from `chat --checkpoints`.
- Run `agent-harness revert-status --request-id KEY`.

## Driving it with verify.py

Preconditions: the baseline in [README.md](README.md).

- **Create a captured run.** Run `$V browser click '#checkpoint-turns'`, `$V browser click 'role=button[name="New session"]'`, `$V browser wait 'text=Active tool policy: standard'`, `$V browser fill '#input' 'fix divide'`, `$V browser press '#input' Enter`, and `$V browser wait 'text=completion: completed'`.
- **Confirm the edit.** Run `$V exec -- grep -n 'return a / b' calc.py`. It exits 0.
- **Open the saved run.** Run `$V browser click 'role=button[name="Refresh history"]'`, `$V browser click 'role=button[name=/fix divide/]'`, and `$V browser wait 'text=lifecycle: finished'`.
- **Reverse the file.** Run `$V browser click 'text=Reverse one checkpoint difference'`, `$V browser fill '#reversal-path' calc.py`, `$V browser click '#reversal-ack'`, and `$V browser click 'role=button[name="Reverse selected file"]'`.
- **See the outcome.** Run `$V browser wait 'text=Saved reversal: applied'` and `$V browser shot reversal`.
- **Confirm the file.** Run `$V exec -- grep -n 'return 0.0' calc.py`. It exits 0.
- **Create a CLI run.** Run `$V cli --stdin 'fix divide\n/quit' -- chat --checkpoints`. It prints `status=completed checks=passed`.
- **Reverse from the CLI.** Run `RUN_ID=$($V cli -- runs | cut -d' ' -f1)`, then `$V cli -- revert-file "$RUN_ID" calc.py --request-id verify-revert`. It exits 0 and prints `status=applied`.
- **Read the outcome.** Run `$V cli -- revert-status --request-id verify-revert`. It prints the same `revert=` ID.
- **Confirm the file again.** Run `$V exec -- grep -n 'return 0.0' calc.py`. It exits 0.

## Gotchas

- A run without captures cannot be reversed. Select the checkbox before you create the session.
- The reversal is refused if the file changed after the run. Do not edit `calc.py` between the turn and the reversal.
- After a reversal the project check fails again. That is the original fixture bug, not a regression.
