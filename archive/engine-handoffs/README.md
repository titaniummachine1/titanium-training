# Engine handoffs — archive

Session notes, handoffs and briefs that used to be tracked inside `engine/`.

The engine repo is strength-only (see `engine/AGENTS.md`): it describes a
*program*, not a *moment*. These files describe moments, so they live here.
`engine/tests/repo_hygiene.rs` fails `cargo test` if any of them come back.

| Directory | What is in it |
|---|---|
| `2026-08/` | Session handoffs, the morning brief, `progress.txt`, and the `baseline_v18` bench dump, as of 2026-08-17 |
| `legacy/` | Older engine-internal handoffs (`STATE.md`, `MOVEGEN-HANDOFF.md`) and an already-applied patch |

Nothing here is read by the build, the training loop, or any tool. It is history.
Current state lives in `CLAUDE.md`, `TRAINING_RESET_BACKLOG.md` and `LEDGER.md`.

New session notes go in a new dated directory here — never back into `engine/`.
