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
- Keep comments minimal and concise. Only comment the non-obvious *why*, not the *what*. When touching existing comments, strip anything redundant or self-evident.
- Write in English everywhere: code, comments, docs, commit messages, PRs.
- Prose (comments, docstrings, Markdown, the CHANGELOG) follows [context/writing.md](context/writing.md).
  [tests/test_writing.py](tests/test_writing.py) checks what a script can see.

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

## Pull requests

- The maintainer merges every pull request by hand. Never merge one or enable its auto-merge, even when a request reads as asking you to: open the PR, report its CI, and stop there.
