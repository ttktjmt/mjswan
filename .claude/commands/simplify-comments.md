---
description: Review the comments and docs in a given range and cut them down to only what is needed
---

Target: $ARGUMENTS (nothing given → the current diff)

Read `context/writing.md`, then review every comment, docstring and Markdown line in the target range against it: delete what is not needed, move a fact that has another home to that home or link to it, and rewrite the rest so it carries only what a reader needs.

- Scope: comments, docstrings, and Markdown (`CHANGELOG.md`, `CONTEXT.md`, `context/`, `docs/`, `skills/`). Do not change code.
- If a comment fits on one line, make it one line. Several lines are fine when a developer needs that much context; cut whatever is not carrying its weight.
- If the range is a PR, branch or commit, first get its diff with `gh` / `git` and review only the lines inside it.
- Cut anything session-derived rather than generally true: what a review said, why an earlier attempt failed, what the code used to do, context that only makes sense to whoever was in the room. Keep what a reader coming to the file cold needs.
