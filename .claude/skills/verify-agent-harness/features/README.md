# agent-harness verification map

This directory is the maintained source for verifying what agent-harness users see. Read this index, then follow the file for the feature you changed.

## Baseline preconditions

- `$V up` printed `READY`, and `$V doctor` prints `OK`.
- The workspace holds `calc.py`, whose `divide` returns `0.0`, and `test_calc.py`, whose `test_divide` fails.
- The session, run, and memory stores are empty.
- The server's project check is `python -m pytest -q`.

## Driving conventions

- Start each feature file from a fresh `up`. The files change the workspace and stores.
- Run the commands in the order given. Later steps use earlier state.
- Commands assume one live run. With several, use `$V --run ID` throughout.
- Shell variables such as `OWNER` last for one shell call. Set them again in the next call.
- The panel creates a random owner ID. The CLI defaults to `cli-user`. Pass `--user-id "$OWNER"` to read panel records from the CLI.

## Proof and skip reporting

- Name the feature, sub-feature, and entry point with each artifact.
- Report a path you cannot reach with the command you tried and the precondition it lacked.
- Do not report one entry point as verified because another one passed.

## Feature entry contract

Each file has an H1, one paragraph on the visible behavior, and four H2 sections in this order: `Sub-features`, `How to get to it (user POV)`, `Driving it with verify.py`, and `Gotchas`.

## Features

- [Coding turn](coding-turn.md) covers sending a task, live tool cards, the edit, the project check, and cancellation.
- [Inspection-only session](inspection-only.md) covers read access and blocked edits.
- [Saved runs](saved-runs.md) covers history after a reload and in the CLI.
- [Single-file reversal](file-reversal.md) covers undoing one recorded file change.
- [Owner memory](owner-memory.md) covers storing, reviewing, and deleting a note.

## Not mapped yet

These user paths have no recipe:

- Guarded continuation and recovery drafts
- Saved session reviews and tool progress
- Manual checkpoints and checkpoint spans
- Memory correction and scope changes
- Exact retry of a lost submission
- Support tools, enabled by `ENABLE_SUPPORT_TOOLS`
- Real model providers
