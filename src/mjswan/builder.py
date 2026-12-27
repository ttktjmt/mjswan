"""Builder class for constructing mjswan applications.

This module provides the main Builder class which serves as the entry point
for programmatically creating interactive MuJoCo simulations.

See ``context/object-model.md``.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any

from .app import MjswanApp
from .document.ids import assign_name
from .document.manifest import ENGINE_DIR
from .license import resolve_license
from .project import ProjectConfig, ProjectHandle


class Builder:
    """Builder for creating mjswan applications.

    The top-level object: it holds the projects with their scenes, policies and splats,
    and [Builder.build][] turns them into a deployable web application. Its methods
    return handles, so an app is configured hierarchically.

    Args:
        base_path: URL prefix for a subdirectory deployment, e.g. ``"/mjswan/"`` when
            the site lives at ``https://user.github.io/mjswan/``. See
            [Deployment](../guides/deployment.md#the-base_path-setting).
        gtm_id: Google Tag Manager container ID (e.g. ``"GTM-XXXXXXX"``). When given,
            the GTM snippet is injected into the built HTML.
        mt: Enable multi-threaded MuJoCo WASM. It requires Cross-Origin Isolation, so
            the build writes a ``_headers`` file (Netlify, Cloudflare Pages, Vercel) and
            a ``coi-serviceworker.js`` (for GitHub Pages, which cannot set response
            headers).
        debug: Keep browser console messages in the built app; otherwise the
            production bundle strips them.
        license: The work's license, written as ``<project-id>/LICENSE`` for every
            project that does not set its own. A generatable SPDX id
            (``"Apache-2.0"``, ``"MIT"``, ``"BSD-3-Clause"``, ``"BSD-2-Clause"``,
            ``"CC-BY-4.0"``, ``"CC0-1.0"``) writes the standard text with an
            ``SPDX-License-Identifier`` tag on its first line; a path copies the file
            verbatim. A bad id or a missing file fails here, not at build.
        copyright: The holder line of a generated license text, e.g.
            ``"2026 Example Lab"``.

    Raises:
        ValueError: If ``license`` is an id with no bundled text, or neither an id nor
            a file that exists.
    """

    def __init__(
        self,
        base_path: str = "/",
        gtm_id: str | None = None,
        mt: bool = False,
        debug: bool = False,
        *,
        license: str | os.PathLike[str] | None = None,
        copyright: str | None = None,
    ) -> None:
        self._projects: list[ProjectConfig] = []
        self._base_path = base_path
        self._gtm_id = gtm_id
        self._mt = mt
        self._debug = debug
        # Resolved now so a bad id or a missing file fails here rather than at build.
        self._license = (
            None if license is None else resolve_license(license, copyright=copyright)
        )

    @classmethod
    def from_mjlab(
        cls,
        task_id: str,
        *,
        run_path: str | list[str] | None = None,
        hf_repo_id: str | None = None,
        project_name: str = "mjlab",
        play: bool | None = None,
        env_cfg: Any | None = None,
        base_path: str = "/",
        gtm_id: str | None = None,
        mt: bool = False,
        debug: bool = False,
    ) -> Builder:
        """Create a Builder pre-configured with a single mjlab task.

        A convenience factory for the common pattern of visualizing one mjlab task; it
        delegates to [add_project_mjlab][]. The returned Builder already holds one
        project and one scene: call [build][] directly, or modify it further before
        building.

        Args:
            task_id: mjlab task identifier (e.g. ``"Mjlab-Velocity-Flat-Unitree-G1"``).
            run_path: W&B run path (``"entity/project/run_id"``), or a list of them.
                Every ``model_*.pt`` checkpoint from each run is fetched and converted
                to ONNX via mjlab and torch, with ``task_id`` reused for the
                conversion; that needs the ``wandb`` and ``mjlab`` extras, and a
                missing one raises when this is called. Each attached policy configures
                itself from the task: observations, commands, actions and terminations
                from its ``env_cfg``, ``clip_actions`` from its runner config. For finer
                control (e.g. ``only_latest=True``, custom observations or actions),
                build manually with [add_project][] →
                [ProjectHandle.add_scene_mjlab][] → [SceneHandle.add_policy_wandb][].
            hf_repo_id: Hugging Face Hub repository (``"<owner>/<name>"``) whose
                exported ONNX is added as a policy the same way, with no conversion, as
                [SceneHandle.add_policy_hf][] adds it (the ``hf`` and ``mjlab`` extras).
                May be combined with ``run_path``. For finer control (a specific file, a
                pinned revision), call that directly.
            project_name: Name for the auto-created project.
            play: Which of the task's two registered configs to load; unset means play.
                It behaves exactly as on [ProjectHandle.add_scene_mjlab][], including
                being mutually exclusive with ``env_cfg``, and is forwarded unresolved.
            env_cfg: Pre-loaded (and possibly edited) env config, forwarded as is. See
                [ProjectHandle.add_scene_mjlab][].
            base_path: As for [Builder][].
            gtm_id: As for [Builder][].
            mt: As for [Builder][].
            debug: As for [Builder][].

        Returns:
            Builder with one project and one scene already configured.

        Raises:
            ImportError: If an extra the arguments need is not installed.
            ValueError: If both ``play`` and ``env_cfg`` are given.

        Examples:
            ```python
            # Minimal usage
            app = mjswan.Builder.from_mjlab("Mjlab-Velocity-Flat-Unitree-G1").build()
            app.launch()

            # Load mjlab scene and attach all checkpoints from a W&B run
            app = mjswan.Builder.from_mjlab(
                "Mjlab-Velocity-Flat-Anymal-C",
                run_path="ttktjmt-org/mjlab/dqxvf0eb",
            ).build()

            # Customise before building
            builder = mjswan.Builder.from_mjlab("Mjlab-Velocity-Flat-Unitree-G1")
            scene = builder.get_projects()[0].scenes[0]  # access SceneConfig
            app = builder.build()
            ```
        """
        builder = cls(base_path=base_path, gtm_id=gtm_id, mt=mt, debug=debug)
        builder.add_project_mjlab(
            task_id,
            run_path=run_path,
            hf_repo_id=hf_repo_id,
            project_name=project_name,
            play=play,
            env_cfg=env_cfg,
        )
        return builder

    def add_project_mjlab(
        self,
        task_id: str,
        *,
        run_path: str | list[str] | None = None,
        hf_repo_id: str | None = None,
        project_name: str = "mjlab",
        play: bool | None = None,
        env_cfg: Any | None = None,
    ) -> ProjectHandle:
        """Add a project pre-configured with a single mjlab task.

        Creates a project, adds the task's scene, and optionally attaches W&B or Hub
        policies. The instance-method counterpart to [from_mjlab][]; use it to add an
        mjlab task to a builder that already has other projects.

        Args:
            task_id: mjlab task identifier (e.g. ``"Mjlab-Velocity-Flat-Unitree-G1"``).
            run_path: W&B run path (``"entity/project/run_id"``), or a list of them.
                Every ``model_*.pt`` checkpoint is fetched and converted to ONNX via
                mjlab and torch (the ``wandb`` and ``mjlab`` extras) using ``task_id``.
                See [from_mjlab][].
            hf_repo_id: Hugging Face Hub repository to take a policy's exported ONNX
                from. See [from_mjlab][].
            project_name: Name for the created project.
            play: Which of the task's two registered configs to load; unset means play.
                Mutually exclusive with ``env_cfg``. See
                [ProjectHandle.add_scene_mjlab][].
            env_cfg: Pre-loaded (and possibly edited) env config. See
                [ProjectHandle.add_scene_mjlab][].

        Returns:
            ProjectHandle for the created project.

        Raises:
            ImportError: If an extra the arguments need is not installed.
            ValueError: If both ``play`` and ``env_cfg`` are given.
        """
        project = self.add_project(name=project_name)
        # `play` stays unresolved: `add_scene_mjlab` rejects it alongside `env_cfg`, so
        # materialising the default here would trip that guard for every caller.
        scene = project.add_scene_mjlab(task_id, play=play, env_cfg=env_cfg)
        if run_path is not None:
            scene.add_policy_wandb(run_path, task_id=task_id)
        if hf_repo_id is not None:
            scene.add_policy_hf(hf_repo_id, task_id=task_id)
        return project

    def add_project(
        self,
        name: str,
        *,
        default: bool = False,
        license: str | os.PathLike[str] | None = None,
        copyright: str | None = None,
    ) -> ProjectHandle:
        """Add a new project to the builder.

        The project's id (its directory in the build and its ``?project=`` value) is
        ``name2id(name)``: lowercased, every run of characters other than ``a-z0-9``
        collapsed to one ``_``, edges trimmed (``"Newton's Cradle"`` becomes
        ``newton_s_cradle``). Two projects whose names sanitize alike are both kept:
        the second is renamed ``<name>_1``, with the id ``<id>_1`` (the next ``_2``, and
        so on), and a warning, so the viewer never lists two alike. So is a project
        whose name sanitizes to ``assets``, the engine's directory. The same rule holds
        among a project's scenes, a scene's policies and splats, and a policy's motions.

        Args:
            name: Display name shown in the UI; the id derives from it.
            default: Open on this project when the URL names none. At most one project
                may set it: a second ``default=True`` raises. When none does, the first
                added is the default.
            license: This project's license, overriding the builder's, in the same
                forms as on [Builder][]. See [ProjectHandle.set_license][].
            copyright: The holder line of a generated license text.

        Returns:
            ProjectHandle for adding scenes and further configuration.

        Raises:
            ValueError: If ``default`` is set while another project already is the
                default, or ``license`` is an id with no bundled text, or neither an id
                nor a file that exists.
        """
        if default:
            taken = next((p for p in self._projects if p.default), None)
            if taken is not None:
                raise ValueError(
                    f"Project {name!r} cannot be the default: {taken.name!r} already "
                    "is. Exactly one project may set default=True."
                )
        name, ident = assign_name(
            name, {p.id for p in self._projects} | {ENGINE_DIR}, kind="project"
        )
        project = ProjectConfig(
            name=name,
            id=ident,
            default=default,
            license=(
                self._license
                if license is None
                else resolve_license(license, copyright=copyright)
            ),
        )
        self._projects.append(project)
        return ProjectHandle(project, self)

    def build(
        self,
        output_dir: str | Path | None = None,
        build_frontend: bool | None = None,
    ) -> MjswanApp:
        """Build the application from the configured projects.

        Compiles every project and writes the app: the engine and the simulation
        document beside it.

        Args:
            output_dir: Where to write the app. Unset, ``dist`` beside the calling
                script (the current directory in a REPL or a Jupyter notebook), and a
                relative path is resolved against that directory too. It must be
                missing, empty or a previous build (a directory with mjswan's
                ``manifest.json``), which is replaced once the new build is complete,
                so a failed build leaves the previous one; any other directory raises
                ``ValueError`` and is left as it is.
            build_frontend: Whether to run the engine's Node build. ``True`` always
                runs it, ``False`` requires a cached build matching this mjswan version
                and the builder's options, and unset reuses such a cache or builds
                without one.

        Returns:
            MjswanApp ready to be launched.

        Raises:
            ValueError: If no project has been added, or ``output_dir`` is a file, a
                symbolic link, or a directory holding anything but a previous build.
            RuntimeError: If ``build_frontend`` is ``False`` and no matching cached
                build exists.
        """
        if not self._projects:
            raise ValueError(
                "Cannot build an empty application. "
                "You must add at least one project using builder.add_project() before building.\n"
                "Example:\n"
                "  builder = mwx.Builder()\n"
                "  project = builder.add_project(name='My Project')\n"
                "  scene = project.add_scene(spec=mujoco_spec, name='Scene 1')\n"
                "  app = builder.build()"
            )

        # Get caller's file path. A notebook cell's own file name is in a temporary
        # directory: Jupyter defines no __file__, and marimo sets it to the notebook.
        caller = inspect.stack()[1]
        caller_file = caller.frame.f_globals.get("__file__")
        # Handle REPL or interactive mode where filename might be <stdin> or similar
        if caller_file is None or (
            caller.filename.startswith("<") and caller.filename.endswith(">")
        ):
            base_dir = Path.cwd()
        else:
            base_dir = Path(caller_file).parent

        if output_dir is None:
            output_path = base_dir / "dist"
        else:
            # Resolve relative paths against the caller's directory
            output_path = base_dir / Path(output_dir)

        # TODO: Build with separate function (and then save the web app with _save_web). And set scene.path and policy.path after building.
        self._save_web(output_path, build_frontend=build_frontend)

        return MjswanApp(output_path)

    def _save_web(self, output_path: Path, build_frontend: bool | None = None) -> None:
        """Write the app at exactly ``output_path``; [build][] resolves paths first."""
        from .build.pipeline import write_app

        write_app(
            self._projects,
            output_path,
            base_path=self._base_path,
            gtm_id=self._gtm_id,
            mt=self._mt,
            debug=self._debug,
            build_frontend=build_frontend,
        )

    def get_projects(self) -> list[ProjectConfig]:
        """Return a copy of all project configurations.

        Returns:
            Each project's [ProjectConfig][], in the order added. The list is a copy,
                but the configurations are the builder's own, so editing one changes
                the build.
        """
        return self._projects.copy()


__all__ = ["Builder"]
