# Writing

Where each fact goes and how long it may be: comments, docstrings, `context/`, `docs/`, `skills/` and `CHANGELOG.md`. The core rules are in [AGENTS.md](../AGENTS.md#writing); this file adds the table they point to and the reasons behind them.

## Where each fact goes

| Information | Home |
|---|---|
| Why the code is this way, when the code cannot say it | a comment at that line |
| A public symbol's contract: arguments, return, errors | its docstring |
| An area's rules, their reasons, the options rejected | `context/<area>.md` |
| How to use it | `docs/`, and `skills/` for agents |
| A user-visible change and what a user must do | `CHANGELOG.md`, two lines at most |
| How it was found, what was tried, logs, review remarks | the commit message or PR body |

A fact written in a second place is paraphrased there and drifts from the first. Link to its home instead.

## The rules and their reasons

- **A story is not a reason.** Where or when something broke explains a change, not the code. State the mechanism in the present tense: "npm starts its scripts through `env node`", not "without it, Cloudflare Pages' Node 22 ran the build". The story goes in the PR.
- **A comment carries what the code cannot.** One line when one line does; more only when a reader coming to the file cold needs it.
- **A docstring is the contract**: what the symbol does, and what its arguments, return value and errors mean where the signature does not say. How it works is left to the code, and why it is built that way to `context/`.
- **`docs/` is for users**: how to use mjswan, with examples. Internals belong in `context/`.
- **A CHANGELOG entry says what changed for a user and what they must do**, in two lines: no mechanism, and no names a user never types.

## Keeping to the rules

Before committing, read the change's comments and docs against this file. In Claude Code, `/simplify-comments` does it for the current diff.

| Option | Why not |
|---|---|
| Rules by adjective ("concise", "minimal") | Not checkable: every writer judges their own text concise, so the rule passes everything. |
| Every rule in AGENTS.md | It is loaded in every session, and a long list there is skimmed. It keeps the core and points here. |
| The rules in a Claude plugin or skill | Other agents never see them, and a session without the plugin has none. |
| A banned-word check ("no longer", "now", "was") | The same words make correct sentences, so the check would flag those too. |
