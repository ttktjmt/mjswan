# AGENTS.md

## Project

mjswan packages browser-based MuJoCo simulations with real-time policy control into an interactive static web app. It has two sides:

- **Python** ([src/mjswan/](src/mjswan/)): `Builder` / `Project` / `Scene` API that bundles models, policies, and UI config into a static site.
- **Frontend template** ([src/mjswan/template/](src/mjswan/template/)): TypeScript + three.js + mujoco-wasm client that the Python build step bundles.

## Context

Development context is kept in two levels: [CONTEXT.md](CONTEXT.md), the codebase map, and [context/](context/), one file per area with its rules, their reasons and the options already rejected. Read the area's file before changing it.

- Keep it to what development needs, in brief, and to what holds now: no history, plans or open questions.
- A change's design decision (an ADR, a design note) is not a file of its own. Fold what holds into the area's `context/` file in the same change. A draft may live in the working environment or on the feature branch, never on `main`: squash-merge, so no commit of it lands there.

## Philosophy

- Write clean, readable, maintainable code.
- Don't reinvent what already exists upstream. Prefer mjlab ([GitHub](https://github.com/mujocolab/mjlab), [local](.venv/lib/python3.12/site-packages/mjlab)) or other dependencies over new boilerplate in mjswan.

## Writing

Read [context/writing.md](context/writing.md) before writing a comment, docstring, doc page or CHANGELOG entry.

- One fact, one home: the table in context/writing.md says where. Anywhere else, link to it.
- Write what holds now. How it was found, what was tried and what a review said belong in the commit message or PR body.
- A comment says why, where the code cannot. No comment restates the code. When touching existing comments, strip anything redundant.
- A CHANGELOG entry is two lines at most: the user-visible change and what a user must do.
- English everywhere: code, comments, docs, commit messages, PRs. No em dashes: use a comma, a colon or parentheses.

## Layout

- [src/mjswan/](src/mjswan/): package source, with the object model at the root (`Builder`, the `*Handle` / `*Config` pairs, `cli.py`) over one package per layer (`build/`, `compile/`, `mjlab/`, `source/`, `document/`, `cloud/`, `license/`, `rig/`, and the mjlab-mirror `managers/` / `envs/mdp/`). [context/package-layout.md](context/package-layout.md) gives the rules: imports point downward, mjswan's own names are singular, a file never repeats its package's name.
- [src/mjswan/template/](src/mjswan/template/): frontend source (Vite + React + three.js + mujoco-wasm).
- [examples/](examples/): runnable examples, `demo` and `colab`.
  Python only: assets are fetched at run time rather than committed.
- [tests/](tests/): pytest suite. `slow`-marked tests are opt-out (see below).
- [docs/](docs/): zensical (MkDocs-based) site published to Read the Docs. Build with `make docs-build`; serve locally with `make docs-serve`.

## Python workflow

Use `uv` instead of bare `python`/`pip`. Prefer the [Makefile](Makefile) targets.

Tests are configured with `slow` opt-out: `make test` runs everything, but pre-commit runs `pytest -m "not slow"` for speed.
