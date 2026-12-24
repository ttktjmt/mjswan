# Dependencies

What mjswan depends on, why each pin is what it is, and how new releases enter the lock.

## Python

Core: `mujoco`, pinned exactly (below), and `onnx`, `nodeenv`, `rich` and `typer`, floored.
The `check` extra pins `ruff` and `ty` exactly and floors `pyright`. `pyproject.toml` has the numbers.

Extras, one per asset source plus tooling: `wandb`, `hf` (`huggingface-hub`), `mjlab` (`mjlab` pinned exactly, `mjviser` capped for the reason below, `torch` floored), `check` (ruff / ty / pyright), `dev` (`check` + every source + pytest / pre-commit), `demo` (`hf` + `mjlab` + `wbc-mjlab`: what `examples/demo/main.py` imports), `examples` (`wandb` + `demo` + `onnxruntime`). Each source extra is imported inside a function, so `import mjswan` touches none of them ([package-layout.md](package-layout.md)).

**`mjlab` + `torch` are build-time requirements for any policy carrying traced MDP terms**: tracing runs `torch.onnx.export` against a live mjlab env. Neither ships to the browser, and a model-only scene needs neither. `onnxruntime` (not `onnxruntime-web`) is the parity harness's runtime.

Python 3.11 and later (`requires-python = ">=3.11"`); CI and the classifiers cover 3.11 to 3.13. The floor is 3.11 because Pillow 13 and filelock 4.2, the fixes for their advisories, require it.

## MuJoCo, on both sides

The core `mujoco` pin is exact and follows mjlab's, which is what lets `mjswan[mjlab]` resolve at all: mjlab 1.6.0 requires `mujoco~=3.11.0` and brings `mujoco-warp` with it. Do not hold the core on another MuJoCo with a `[tool.uv] override-dependencies` block: an override resolves only inside this repository, never for a user installing the extra.

mjlab requires its viewer, mjviser, with no upper bound. The `mjlab` extra caps it below 0.0.17, which requires `mujoco-core`: that installs the same `mujoco` package as the core pin, so the two would overwrite each other's files in one environment. Lift the cap once mjlab's MuJoCo pin is the one `mujoco-core` holds.

The browser's own engine is the template's `mujoco` dependency, an alias pinned to the `@ttktjmt/mujoco` release that holds the same MuJoCo: a `.mjz` carries MJCF the browser compiles itself, but a scene saved as `.mjb` loads only in the MuJoCo that wrote it. `tests/test_dependency_versions.py` holds the two pins together (a fork release that rebuilds a MuJoCo release, as 3.11.1 does 3.11.0, is listed there with the MuJoCo it holds) and `src/engine/__tests__/mujocoPackage.test.ts` checks the alias is what installs and runs that MuJoCo.

The alias is a fork because MuJoCo's own `@mujoco/mujoco` throws on every `mjtBool` array from 3.9.0 on; `@ttktjmt/mujoco` 3.11.1 is MuJoCo 3.11.0 with the generator fix of google-deepmind/mujoco#3616, built without debug info. The alias goes back to `@mujoco/mujoco` once a release carries the fix and mjlab's pin reaches that release.

## How releases enter the lock

- **Python**: `[tool.uv] exclude-newer = "3 days"` keeps a release out of the lock until it is three days old, the window in which hijacked releases have been caught and pulled. To take a younger one deliberately, name it in `[tool.uv] exclude-newer-package`; passed on the command line instead, it leaves a lock that `--locked` rejects. `ruff` is pinned exactly, not floored (see the comment in `pyproject.toml`).
- **npm**: the template's `.npmrc` refuses any package younger than three days (`min-release-age`), which a fresh fork release is, so its lockfile entry is written once with that check off; `npm install` and `npm ci` then install it from the lockfile without the check. Pre-commit scans `.npmrc` for secrets.
- **npm overrides**: `css-what` is held at 8.1.0 or later, the fix for its advisories, because `@vanilla-extract/css` still asks for `^6.1.0`. Drop the override once that range reaches 8.1.0.
