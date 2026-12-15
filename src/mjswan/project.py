"""Project configuration and management.

This module defines the ProjectConfig dataclass and ProjectHandle class for
managing projects containing multiple scenes.

See ``context/object-model.md``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import mujoco

from .build.mjz import (
    AssetRoot,
    _within,
    asset_roots,
    check_asset_roots,
    collect_spec_assets,
    files_outside,
)
from .document.ids import assign_name, name2id
from .license import (
    LICENSES_DIR,
    detect_attributions,
    known_attribution,
    resolve_license,
    resolve_notice,
    spec_asset_directories,
)
from .mjlab import apply_mjlab_sim_options, ensure_mjlab_extensions
from .mjlab.event import apply_terrain_spawn
from .mjlab.task import (
    adapt_viewer_config,
    entity_specs,
    env_cfg_control_dt,
    extract_terrain_data,
)
from .scene import SceneConfig, SceneHandle

if TYPE_CHECKING:
    from .builder import Builder


@dataclass
class ProjectConfig:
    """Configuration for a project containing multiple scenes."""

    name: str
    """Display name of the project."""

    id: str = ""
    """Sanitized name, unique within the document: the project's directory in the build
    and its ``?project=`` value. Assigned by [Builder.add_project][]; unset,
    ``name2id(name)``."""

    scenes: list[SceneConfig] = field(default_factory=list)
    """The project's scenes, in the order added."""

    default: bool = False
    """Open on this project when the URL names none. At most one project may set it;
    when none does, the first added is the default."""

    license: bytes | None = field(default=None, repr=False)
    """The work's ``LICENSE``, written to the project directory."""

    notice: bytes | None = field(default=None, repr=False)
    """The work's ``NOTICE``, beside it."""

    def __post_init__(self) -> None:
        if not self.id:
            self.id = name2id(self.name)


class ProjectHandle:
    """Handle for adding scenes and configuring a project.

    Returned by [Builder.add_project][]. Similar to viser's server handle, it allows
    for hierarchical configuration: its methods return a handle for what they add.

    Args:
        project_config: The configuration this handle edits.
        builder: The builder that holds the project.
    """

    def __init__(self, project_config: ProjectConfig, builder: Builder) -> None:
        self._config = project_config
        self._builder = builder

    @property
    def name(self) -> str:
        """Display name of the project."""
        return self._config.name

    @property
    def id(self) -> str:
        """The project's id, ``name2id(name)`` made unique in the document.

        It is the project's directory in the build and its ``?project=`` value.
        """
        return self._config.id

    def set_license(
        self, license: str | os.PathLike[str], *, copyright: str | None = None
    ) -> ProjectHandle:
        """Set the work's license, written as ``<project-id>/LICENSE``.

        Args:
            license: A generatable SPDX id (one of
                ``mjswan.license.GENERATABLE_LICENSES``) for the standard text, tagged
                with ``SPDX-License-Identifier`` on its first line, or the path to a
                license text, copied verbatim.
            copyright: The holder line of a generated text, e.g. ``"2026 Example"``.

        Returns:
            Self for method chaining.

        Raises:
            ValueError: If ``license`` is an id with no bundled text, or neither an id
                nor a file that exists.
        """
        self._config.license = resolve_license(license, copyright=copyright)
        return self

    def set_notice(self, notice: str | os.PathLike[str]) -> ProjectHandle:
        """Set the work's notice, written as ``<project-id>/NOTICE``.

        Args:
            notice: The path to a file, copied verbatim, or the text itself.

        Returns:
            Self for method chaining.
        """
        self._config.notice = resolve_notice(notice)
        return self

    def add_scene(
        self,
        name: str,
        *,
        model: mujoco.MjModel | None = None,
        spec: mujoco.MjSpec | None = None,
        metadata: dict[str, Any] | None = None,
        control_dt: float | None = None,
        events: Mapping[str, Any] | None = None,
        asset_root: AssetRoot | None = None,
    ) -> SceneHandle:
        """Add a MuJoCo scene to this project.

        Provide exactly one of ``model`` or ``spec``.

        Using ``model`` saves the scene as a binary ``.mjb`` file, which loads
        faster in the browser but produces larger files. It opens only in the
        MuJoCo version that saved it, goes without the XR hands (they are added
        to the MJCF), and cannot be published to mjswan Cloud.

        Using ``spec`` saves the scene as a ``.mjz`` file (a DEFLATE-compressed ZIP),
        which uses significantly less storage but may take slightly longer to load.
        This is recommended when the generated web app exceeds 1 GB of storage
        (e.g., the GitHub Pages deployment limit).

        A ``spec``'s files are read wherever the model names them, as MuJoCo reads them
        (``meshdir="../meshes"`` builds as it is). A ``spec`` MuJoCo cannot compile,
        such as one naming a file that is not the mesh or image it claims, stops the
        build. Special files (FIFOs, devices, ``/proc``) are never read.

        For a ``spec`` loaded from disk, ``LICENSE*`` / ``NOTICE*`` files beside the
        model or its meshes and textures are copied verbatim into the project's
        ``licenses/`` as ``LICENSE.<component>``; a model in the known-assets table gets
        a generated file when none is found. Adjust with
        [SceneHandle.add_attribution][] and
        [SceneHandle.clear_attributions][].

        Args:
            name: Display name shown in the UI; its id is the ``?scene=`` value. A
                name whose id another scene of the project has, or whose id is
                ``licenses``, is renamed ``<name>_1`` with a warning.
            model: Compiled MuJoCo model, saved as ``.mjb``.
            spec: MuJoCo spec, saved as ``.mjz``.
            metadata: Arbitrary key-value metadata kept on the scene.
            control_dt: Seconds per control step, the rate the policy acts at (mjlab's
                ``timestep * decimation``). Required once the scene carries a policy:
                the model supplies only the physics ``timestep``, and a wrong control
                rate raises no error at playback, it only runs the policy at a speed it
                was not trained for. [add_scene_mjlab][] fills it in from the task.
            events: The scene's default events, ``EventTermCfg`` instances (mjswan or
                mjlab). Same as calling [SceneHandle.set_events][] afterwards. Events
                belong to a policy's MDP; these are what a policy on this scene gets
                when it declares none of its own (see [MdpConfig][]).
            asset_root: Folders to keep the ``spec``'s files to, for a model you do not
                trust: the build reads only under them (or from ``spec.assets``) and
                refuses any other file. A Hugging Face snapshot also admits its
                ``blobs/``. Unset, it reads every file the model names, as MuJoCo does,
                and warns about those from outside the model's folder.

        Returns:
            SceneHandle for adding policies and further configuration.

        Raises:
            ValueError: If both or neither of ``model`` and ``spec`` are given, if
                ``asset_root`` is given with ``model`` or is not a folder, or if the
                ``spec`` names a file outside it.

        Examples:
            ```python
            # Fast loading (larger files):
            project.add_scene(
                model=mujoco.MjModel.from_xml_path("scene.xml"),
                name="My Scene",
            )

            # Compact storage (slower loading):
            project.add_scene(
                spec=mujoco.MjSpec.from_file("scene.xml"),
                name="My Scene",
            )
            ```
        """
        if model is not None and spec is not None:
            raise ValueError("Provide either 'model' or 'spec', not both.")
        if model is None and spec is None:
            raise ValueError("Either 'model' or 'spec' must be provided.")

        if metadata is None:
            metadata = {}

        roots = asset_roots(asset_root)
        if roots is not None:
            if spec is None:
                raise ValueError(
                    "asset_root= applies to a spec: a compiled model carries no files "
                    "to read."
                )
            check_asset_roots(spec, roots)

        name, ident = assign_name(
            name,
            {s.id for s in self._config.scenes} | {LICENSES_DIR},
            kind="scene",
            stacklevel=4,
        )
        scene_config = SceneConfig(
            name=name,
            id=ident,
            model=model,
            spec=spec,
            asset_roots=roots,
            metadata=metadata,
            control_dt=None if control_dt is None else float(control_dt),
        )
        if spec is not None:
            scene_config.attributions = detect_attributions(
                spec_asset_directories(spec)
            )
            if not scene_config.attributions:
                known = known_attribution(spec.modelname)
                if known is not None:
                    scene_config.attributions.append(known)
        self._config.scenes.append(scene_config)
        handle = SceneHandle(scene_config, self)
        if events:
            handle.set_events(events)
        return handle

    def add_scene_hf(
        self,
        repo_id: str,
        path: str,
        *,
        name: str | None = None,
        revision: str | None = None,
        repo_type: str = "model",
        token: str | None = None,
        allow_patterns: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        control_dt: float | None = None,
        events: Mapping[str, Any] | None = None,
    ) -> SceneHandle:
        """Add a scene whose MJCF and assets come from a Hugging Face Hub repository.

        The XML's whole directory is downloaded, since MuJoCo resolves meshes and
        textures relative to it (for an XML at the root, the whole repository), and the
        spec is compiled in place. It is then added as by [add_scene][] with
        ``spec=``, license detection included: a ``LICENSE`` beside the model or its
        meshes is copied into the project's ``licenses/`` as ``LICENSE.<component>``,
        named after its directory, or after the repository at the root. Needs the
        ``hf`` extra.

        Args:
            repo_id: Hub repository, ``"<owner>/<name>"``.
            path: The MJCF within the repository, e.g. ``"scenes/unitree_g1/scene.xml"``.
            name: Scene name. Unset, the XML's stem, or its directory (the repository at
                the root) when the stem only names a role (``scene``, ``model``,
                ``robot``, ``main``).
            revision: Branch, tag or commit. Unset takes the default branch, so the
                build follows the repository; pass a commit to pin it.
            repo_type: ``"model"``, ``"dataset"`` or ``"space"``.
            token: Hub token for a gated or private repository.
            allow_patterns: What to download, overriding "everything beside the XML".
                Needed when the model reaches outside its own directory (a ``meshdir``
                pointing at a shared folder), since the download does not read the XML.
            metadata: Optional metadata dictionary for the scene.
            control_dt: Seconds per control step, as on [add_scene][].
            events: Default events for every policy's MDP on this scene.

        Returns:
            SceneHandle for adding policies and further configuration.

        Raises:
            ImportError: If ``huggingface_hub`` is not installed.
            ValueError: If ``path`` does not name an XML file, or the MJCF or a file it
                includes names a file outside the repository.

        Examples:
            ```python
            scene = project.add_scene_hf("my-org/assets", "scenes/unitree_g1/scene.xml")
            scene.add_policy_hf("my-org/assets", filename="policies/walk.onnx")
            ```
        """
        from .source.hf import fetch_dir, scene_name_for

        if not path.lower().endswith(".xml"):
            raise ValueError(
                f"add_scene_hf({repo_id!r}) takes the path of the MJCF, not its "
                f"directory, got {path!r}. The XML names the meshes beside it, so "
                "which one to compile cannot be guessed."
            )
        local_dir = fetch_dir(
            repo_id,
            str(PurePosixPath(path).parent),
            revision=revision,
            repo_type=repo_type,
            token=token,
            allow_patterns=allow_patterns,
        )
        xml_path = local_dir / PurePosixPath(path).name
        # The snapshot root, not the XML's directory: allow_patterns may fetch shared
        # folders elsewhere in the repository.
        depth = len(PurePosixPath(path).parent.parts)
        repo_root = local_dir.parents[depth - 1] if depth else local_dir
        _refuse_files_outside(repo_root, xml_path, f"{repo_id}/{path}")
        spec = mujoco.MjSpec.from_file(str(xml_path))
        # MuJoCo resolved an attached <model>'s assets from its own directory, the build
        # reads them from the scene's: check them again as the build will.
        top = os.path.normpath(os.path.abspath(repo_root))
        for directory in spec_asset_directories(spec):
            if not _within(top, str(directory)):
                raise ValueError(
                    f"{repo_id}/{path} reads files in {directory}, outside the "
                    "repository."
                )
        return self.add_scene(
            name=name or scene_name_for(repo_id, path),
            spec=spec,
            metadata=metadata,
            control_dt=control_dt,
            events=events,
        )

    def add_scene_mjlab(
        self,
        task_id: str,
        *,
        name: str | None = None,
        play: bool | None = None,
        env_cfg: Any | None = None,
        events: Mapping[str, Any] | None = None,
        asset_root: AssetRoot | None = None,
    ) -> SceneHandle:
        """Add a MuJoCo scene from an mjlab task.

        Loads the task's MuJoCo spec from the mjlab task registry and adds it as a
        scene to this project; it needs the ``mjlab`` extra. The task's ``viewer``,
        ``events``, control rate and any terrain data come with it. On a terrain with
        flat patches, mjlab's ``reset_root_state_uniform`` is swapped for a spawn on a
        random patch, since the browser runs a single env where mjlab trains many
        spread across the terrain.

        Args:
            task_id: mjlab task identifier (e.g. ``"Mjlab-Velocity-Flat-Unitree-G1"``).
            name: Display name, whose id is the ``?scene=`` value. Unset, the task id.
            play: Which of the task's two registered configs to load. mjlab keeps them
                as ``env_cfg`` (training) and ``play_env_cfg``; this selects between
                them exactly as its ``load_env_cfg(task_id, play=...)`` does.

                Unset means **play**, deliberately the opposite of mjlab's own default:
                that one serves training scripts, and this is a playback tool. mjlab's
                training config sets ``episode_length_s`` to 10-20 s, which mjswan
                serializes into the browser's ``time_out`` termination, so a viewer
                built from it resets the robot every few seconds; it also keeps
                ``push_robot`` and the terrain-bounds termination, and lacks
                ``randomize_terrain``. Pass ``False`` to reproduce training-time
                conditions.

                Mutually exclusive with ``env_cfg``, which is already one of the two:
                passing both raises.
            env_cfg: Pre-loaded (and possibly edited) env config to use instead of
                loading ``task_id`` fresh. Load it with the ``play`` you want
                (``load_env_cfg(task_id, play=True)``).

                The scene keeps whichever config it used, and its policies default their
                term sets off it, so this is also how those defaults pick up your edits.
                A tracking task does not need this: mjlab registers it with
                ``commands["motion"].motion_file = ""``, and the builder points that at
                the clip it bundles.
            events: Scene events, overriding the task's own ``env_cfg.events``. Omit to
                take the task's (the usual case); pass ``{}`` for a scene with none.
            asset_root: As for [add_scene][], over every entity's files. Unset,
                the build warns about files from outside each entity's folder.

        Returns:
            SceneHandle for adding policies and further configuration.

        Raises:
            ImportError: If mjlab is not installed; the message names
                ``mjswan[mjlab]``.
            ValueError: If both ``play`` and ``env_cfg`` are given, an entity names a
                file outside ``asset_root``, or the task's control rate cannot be read.

        Examples:
            ```python
            builder = mjswan.Builder()
            project = builder.add_project(name="My App")
            scene = project.add_scene_mjlab("Mjlab-Velocity-Flat-Unitree-G1")
            app = builder.build()
            ```
        """
        try:
            from mjlab.scene import Scene
            from mjlab.tasks.registry import load_env_cfg
        except ImportError as e:
            raise ImportError(
                "mjlab is required for add_scene_mjlab(). "
                "Install it with: pip install 'mjswan[mjlab]'"
            ) from e

        if env_cfg is not None and play is not None:
            raise ValueError(
                "Provide either 'play' or 'env_cfg', not both. `env_cfg` is already one "
                "of the task's two registered configs, so `play` has nothing left to "
                "select. Load it as `load_env_cfg(task_id, play=...)` instead."
            )

        ensure_mjlab_extensions()
        if env_cfg is None:
            env_cfg = load_env_cfg(task_id, play=True if play is None else play)
        # Always 1: `num_envs` only sets the batch dimension, `Scene.spec` is the same
        # either way, and traced graphs carry a dynamic batch axis.
        env_cfg.scene.num_envs = 1
        scene = Scene(env_cfg.scene, device="cpu")
        roots = asset_roots(asset_root)
        assets, outside = _collect_mjlab_scene_assets(env_cfg.scene, roots, scene.spec)
        scene.spec.assets.update(assets)
        apply_mjlab_sim_options(scene.spec, getattr(env_cfg, "sim", None))
        handle = self.add_scene(
            spec=scene.spec,
            name=task_id if name is None else name,
            asset_root=asset_root,
        )
        handle._config.outside_files = outside
        # Kept so policies on this scene can default their term sets off the same config
        # the scene (and its tracing env) was built from.
        handle._config.mjlab_env_cfg = env_cfg
        handle._config.mjlab_task_id = task_id
        # The composed scene spec has no directory; the entities' specs do, and the
        # task id names the robot when nothing sits beside them.
        if not handle._config.attributions:
            handle._config.attributions = detect_attributions(
                d
                for entity_spec in entity_specs(env_cfg.scene)
                for d in spec_asset_directories(entity_spec)
            )
        if not handle._config.attributions:
            known = known_attribution(task_id)
            if known is not None:
                handle._config.attributions.append(known)

        # The trace env comes later, from `mjswan.build.pipeline`: a tracking task
        # cannot build one until its clip has been written into the bundle.
        # Rates differ per task (Cartpole 0.05, locomotion 0.02), so read it here.
        control_dt = env_cfg_control_dt(env_cfg)
        if control_dt is None:
            raise ValueError(
                f"Could not read a control rate off task {task_id!r}'s env config "
                "(sim.mujoco.timestep * decimation). Pass `control_dt` to add_scene "
                "and build the scene manually."
            )
        handle._config.control_dt = control_dt
        viewer_cfg = adapt_viewer_config(getattr(env_cfg, "viewer", None))
        if viewer_cfg is not None:
            handle.set_viewer(viewer_cfg)
        terrain_data = extract_terrain_data(scene)
        if terrain_data:
            handle._config.terrain_data = terrain_data
        if events is not None:
            handle.set_events(events)
        elif getattr(env_cfg, "events", None):
            handle.set_events(env_cfg.events, _explicit=False)
        # After both: it rewrites an adapted event term using the patch table.
        apply_terrain_spawn(handle._config)
        return handle


def _collect_mjlab_scene_assets(
    scene_cfg: Any,
    roots: tuple[str, ...] | None = None,
    composed: mujoco.MjSpec | None = None,
) -> tuple[dict[str, bytes], list[str]]:
    """Collect assets from mjlab scene component specs before they are flattened, and
    the files read from outside each entity's folder (none with ``roots``).

    The ``composed`` scene's files count as outside only when outside every entity's
    folder: mjlab builds it from its own ``scene.xml``. A path two entities ship with
    different bytes is left out, so MuJoCo finds each entity's own file instead of
    handing both one."""
    assets: dict[str, bytes] = {}
    outside: set[str] = set()
    folders: list[str] = []
    clashing: set[str] = set()
    for spec in entity_specs(scene_cfg):
        if spec.modelfiledir:
            folders.append(os.path.abspath(spec.modelfiledir))
        if roots is None:
            outside.update(files_outside(spec))
        for name, data in collect_spec_assets(spec, roots).items():
            if assets.get(name, data) != data:
                clashing.add(name)
            assets[name] = data
    for name in clashing:
        del assets[name]
    if roots is None and composed is not None:
        outside.update(
            file
            for file in files_outside(composed)
            if not any(_within(folder, file) for folder in folders)
        )
    return assets, sorted(outside)


def _refuse_files_outside(root: Path, xml_path: Path, label: str) -> None:
    """Refuse an MJCF that names a file outside ``root``, before MuJoCo opens any.

    MuJoCo reads <include>, <model> and <flexcomp> files while it parses, and the build
    packs every asset into scene.mjz. Lexical, not realpath: the Hub cache links every
    snapshot file into blobs/. Tags go by local name, since TinyXML2 ignores namespaces.
    """
    import xml.etree.ElementTree as ET

    top = os.path.normpath(os.path.abspath(root))

    def inside(*parts: str) -> str:
        full = os.path.normpath(os.path.join(*(p.replace("\\", "/") for p in parts)))
        if not _within(top, full):
            raise ValueError(f"{label} names {parts[-1]!r}, outside the repository.")
        return full

    def local(name: str) -> str:
        return name.rpartition("}")[2]

    class NoDoctype(ET.TreeBuilder):
        # TinyXML2 ends <!DOCTYPE at its first '>', so markup in the internal subset
        # is a model to MuJoCo and an entity value to expat.
        def doctype(self, name, pubid, system):
            raise ValueError(f"{label}: MuJoCo does not read a DOCTYPE as XML does.")

    seen: set[str] = set()

    def model(path: str) -> None:
        # Includes share the model's directory and its <compiler> dirs; a <model> file
        # is a model of its own.
        base, elements, pending = os.path.dirname(path), [], [path]
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            try:
                tree = ET.parse(current, parser=ET.XMLParser(target=NoDoctype()))
            except ET.ParseError as exc:
                raise ValueError(f"{label}: cannot read {current}: {exc}") from exc
            for elem in tree.iter():
                elements.append(elem)
                if local(elem.tag) == "include" and (ref := elem.get("file")):
                    for at in (base, os.path.dirname(current)):
                        if os.path.isfile(full := inside(at, ref)):
                            pending.append(full)
        dirs = {""}
        for elem in elements:
            if local(elem.tag) == "compiler":
                for key in ("meshdir", "texturedir", "assetdir"):
                    if value := elem.get(key):
                        inside(base, value)
                        dirs.add(value)
        for elem in elements:
            tag = local(elem.tag)
            if tag in ("include", "compiler"):
                continue
            for key, value in elem.attrib.items():
                if local(key).startswith("file"):
                    for d in dirs:
                        full = inside(base, d, value)
                        if tag == "model" and os.path.isfile(full):
                            model(full)

    model(os.path.abspath(xml_path))


__all__ = ["ProjectConfig", "ProjectHandle"]
