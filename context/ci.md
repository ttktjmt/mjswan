# Tests, CI, release and deployment

## Tests

`tests/` is the pytest suite, plus the `dump_*_fixture.py` generators for the TypeScript parity fixtures. `@pytest.mark.slow` marks a test that triggers a full frontend (npm + Vite) build: pre-commit skips it (`pytest -m "not slow"`) and `make test` runs it. The template's own suite is vitest (`frontend.yml`); `e2e/` holds Playwright specs against a real canvas. The parity layers, and what each proves, are in [tracing.md](tracing.md).

## Workflows

- **`pytest.yml`** runs `pytest -m "not slow"` across Python 3.11 / 3.12 / 3.13 with the `dev` extra only. Its `core` job installs mjswan with no extra and runs `tests/test_core_install.py` (import, a model-only build, and the extra each source names), which skips anywhere an extra is installed. The `dev` extra brings mjlab and torch but not `onnxruntime` (only `examples` does), and the parity tests are `slow`, so none runs there.
- **`parity.yml`** is separate and heavier: it installs the `examples` extras (mjlab, torch, onnxruntime), caches warp's CPU kernels, and runs the ONNX numeric-parity sweep over the reference mjlab tasks. It runs on `workflow_dispatch`, on a pull request that touches `compile/`, `build/mdp/`, `mjlab/env.py`, the parity tests or `uv.lock` (what can silently change a traced term's numbers), and weekly, for *upstream* drift: mjlab moves fast, and a changed term definition would otherwise surface as a mysterious runtime difference rather than a failing check.
- **`frontend.yml`** lints the template and runs its vitest suite, sharing one dependency install.
- **`release.yml`** writes one version into `_version.py`, `package.json` and `package-lock.json`, commits it to main for a stable release, tags it, runs the full suite once on the tagged commit (`test`), and then calls `publish-pypi.yml` and `publish-npm.yml`, which set the version from the input again so a prerelease needs no commit. The Python and npm versions are therefore one string by construction ([document.md](document.md) relies on it).
- **The publish workflows** each have two jobs. `build`, with a read-only token and no git credentials or cache, runs `npm ci` and the build and uploads the wheel and sdist, or the `npm pack` tarball. `publish`, in the `pypi` or `npm` environment, alone holds `id-token: write`, and only downloads and uploads that artifact. PyPI's and npm's Trusted Publishers name these files and environments, so renaming one stops publishing until they are updated.
- Also: `ruff.yml`, `deploy.yml` (below), `sync-contributors.yml`.

### The lock and the pins

- **Every workflow installs Python dependencies from `uv.lock` alone** (`uv sync --locked`, `uv run --locked`), so a release published since the last lock never reaches CI, torch included (the locked Linux wheel is the CUDA build). The `core` job's pytest is the `test` dependency group, locked like an extra but not published as one. How the lock admits new releases is in [dependencies.md](dependencies.md).
- **Every action is pinned to a commit SHA** with its release tag beside it, and the release workflows pass inputs to scripts through `env`, never as `${{ }}` in a `run:` (`test_release_workflow.py` checks both).
- **CI's uv is pinned in the workflows alone.** Every `setup-uv` step names one uv version and its `checksum`, the sha256 of that release's `uv-x86_64-unknown-linux-gnu.tar.gz` (every job runs on ubuntu-latest): setup-uv installs the latest uv for a step that names none, and verifies only the versions it was released knowing. `test_release_workflow.py` holds every step to one version and one checksum, so a uv bump changes each step together.
- **`pyproject.toml` names no uv** (`[tool.uv] required-version`): an exact pin there refused every other uv on contributors' machines, and a lock CI's uv cannot use fails its `--locked` anyway.

## Deployment

The demo app is built by `examples/demo/main.py` and deployed to GitHub Pages by `deploy.yml` on every push to `main` that touches relevant paths. The build installs only the `demo` extra and needs no credentials: models, checkpoints and skins come from the public Hub repository `ttktjmt/mjswan` (the comment beside `HF_REPO` in `main.py` lists how to mirror a task's W&B checkpoints there), and WBC-Mjlab's policy and clips from its deploy repository on GitHub at a pinned commit. The `MJSWAN_BASE_PATH` and `MJSWAN_NO_LAUNCH` env vars, which `main.py` reads, control the build. Cloudflare Pages builds a preview of the same demo for every pull request, from a build command kept in its dashboard rather than here: it installs the uv version `deploy.yml`'s `setup-uv` step names, read from that file (a bare `pip install uv` takes the latest release), and runs `main.py` with `--locked` as `deploy.yml` does. The GentleHumanoid and MuscleMimic demos are deployed to Cloudflare Pages too, from sources in mjswan_playground. `mjswan publish` is the alternative to hosting a `dist/` at all ([cloud.md](cloud.md)).
