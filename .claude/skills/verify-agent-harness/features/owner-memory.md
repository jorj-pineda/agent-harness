# Owner memory

A user reviews the notes that the agent stored, reads one in full, and deletes it. The panel and the CLI show the same notes.

## Sub-features

- `memory-store` saves a note during a turn.
- `memory-panel` lists and opens notes in the panel.
- `memory-cli` lists and opens notes in the terminal.
- `memory-delete-panel` deletes a note from the panel after an acknowledgment.
- `memory-delete-cli` deletes a note from the terminal by its hash.

## How to get to it (user POV)

- Send a task that makes the model store a note.
- Expand **Owner memory** in the panel and choose **Refresh notes**.
- Run `agent-harness memory`, `agent-harness memory-note ID`, or `agent-harness memory-delete ID --expected-sha256 HASH`.

## Driving it with verify.py

Preconditions: the baseline in [README.md](README.md).

- **Store a note.** Run `$V browser click 'role=button[name="New session"]'`, `$V browser wait 'text=Active tool policy: standard'`, `$V browser fill '#input' 'remember check'`, `$V browser press '#input' Enter`, and `$V browser wait 'text=completion: completed'`.
- **List notes.** Run `$V browser click 'text=Owner memory'`, `$V browser click 'role=button[name="Refresh notes"]'`, and `$V browser wait 'text=Current page loaded.'`.
- **Open the note.** Run `$V browser click 'role=button[name="Inspect complete note"]'` and `$V browser wait '.memory-detail-result >> text=Run pytest before finishing.'`.
- **Capture the panel.** Run `$V browser shot memory`.
- **Read it from the CLI.** Run `OWNER=$($V browser text '#memory-owner' | sed 's/Owner: //')`, then `$V cli -- memory --user-id "$OWNER"` and `$V cli -- memory-note 1 --user-id "$OWNER"`. The text and SHA-256 match the panel.
- **Delete it in the panel.** Run `$V browser click 'text=Delete this whole note'`, `$V browser click '.memory-delete input[type=checkbox]'`, `$V browser click 'role=button[name="Delete reviewed note"]'`, and `$V browser wait 'text=Deletion of whole note 1 confirmed.'`.
- **Confirm the deletion.** Run `$V cli -- memory --user-id "$OWNER"`. It prints `No remembered notes found.`
- **Store a CLI note.** Run `$V cli --stdin 'remember check\n/quit' -- chat`.
- **Delete it from the CLI.** Run `NOTE=$($V cli -- memory | grep '^id=')`, then `ID=$(echo "$NOTE" | sed 's/^id=\([0-9]*\).*/\1/')`, then `HASH=$(echo "$NOTE" | sed 's/.*sha256=//')`, then `$V cli -- memory-delete "$ID" --expected-sha256 "$HASH"`. It exits 0, and `$V cli -- memory` prints `No remembered notes found.`

## Gotchas

- Notes belong to one owner. Panel notes need `--user-id "$OWNER"` in the CLI.
- The panel loads notes only when you choose **Refresh notes**.
- The turn completes even if the store fails. Prove the note with the list, not with the answer.
