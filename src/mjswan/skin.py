"""Skins: a rigged character posed from a robot's bodies, drawn only, never simulated.

A ``.vrm`` names its own bones; a ``.glb``'s are named by ``humanoid`` or by node name.
Spring bones swing outside the scene's model, so physics, collision and the policy never
see them. A ``.glb`` modelled on the robot itself is not fitted at all: each joint is
fixed to the body it rests on.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import mujoco
import numpy as np

from .document.skin import FACING_TURNS, SkinFile, read_skin_file
from .rig.humanoid import (
    HUMANOID_LIMBS,
    HUMANOID_PRESETS,
    VRM_HUMAN_BONES,
    bone_ancestors,
    resolve_humanoid,
)
from .rig.pose import (
    MATCH_TOLERANCE,
    euler_to_quat,
    hips_offset,
    limb_ratios,
    match_by_position,
    pose_at_rest,
    quat_mul,
    resolve_body,
    rest_offsets,
    standing_height,
)

if TYPE_CHECKING:
    from .scene import SceneHandle

_URL = re.compile(r"^https?://", re.IGNORECASE)

#: Relative limb-length mismatch past which ``retarget="position"`` warns.
STRETCH_TOLERANCE = 0.1


@dataclass(frozen=True)
class SpringCollider:
    """A sphere, or with ``tail`` a capsule, that its chain stays out of.

    It sits on a ``.glb`` node. Lengths are in metres, along the node's own axes.
    """

    node: str
    """The ``.glb`` node the collider sits on."""

    radius: float
    """Radius of the sphere or capsule."""

    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Centre of the sphere, or of one end of the capsule, from the node's origin."""

    tail: tuple[float, float, float] | None = None
    """Centre of the capsule's other end, from the node's origin.

    ``None`` makes the collider a sphere."""


@dataclass(frozen=True)
class SpringChain:
    """A ``.glb`` node and each first child below it, swinging as a VRM spring does.

    Each node swings toward the next, with VRM's settings. A chain may not swing a bone
    that the skin's ``bones`` poses.
    """

    root: str
    """The chain's first node."""

    stiffness: float = 1.0
    """How strongly each node is pulled back to its rest."""

    drag: float = 0.4
    """How strongly the swing is damped."""

    gravity: float = 0.0
    """How strongly each node is pulled along ``gravity_dir``."""

    gravity_dir: tuple[float, float, float] = (0.0, -1.0, 0.0)
    """The direction ``gravity`` pulls in, y being up as in VRM."""

    hit_radius: float = 0.02
    """Radius of each node's sphere against the colliders, in metres."""

    tip: float | None = None
    """Length, in metres, of a tail past the last node, so the last node swings too.

    The tail points along the last node's offset from its parent. Without it, the last
    node only ends the chain, so a root with no child needs one."""

    colliders: tuple[SpringCollider, ...] = ()
    """Spheres and capsules the chain stays out of."""


@dataclass(frozen=True)
class ToonShading:
    """A ``.glb``'s PBR materials drawn as MToon.

    They are balanced against the scene's lights as a VRM's are.
    """

    shade: float = 0.6
    """The shaded side's share of the lit colour."""

    toony: float = 0.5
    """How sharply the lit and shaded sides meet, from 0 (soft) to 1 (hard)."""

    shift: float = 0.0
    """Where the lit and shaded sides meet."""


@dataclass(frozen=True)
class SolidShading:
    """Every mesh in one colour, not metallic.

    A modelled skin in one colour is drawn as one mesh: one draw call instead of one per
    mesh.
    """

    color: tuple[float, float, float]
    """Red, green and blue, each from 0 to 1.

    The colour is drawn as stored, as MuJoCo's ``rgba`` is, not decoded from linear as
    a glTF's colours are."""

    opacity: float = 1.0
    """Opacity, over 0 and at most 1 (opaque)."""

    smooth: bool = True
    """Give a mesh with no normals smooth ones; three.js would draw it faceted."""

    roughness: float = 1.0
    """Roughness from 0 to 1: 1 is matte, lower is glossier."""

    clearcoat: float = 0.0
    """A glossy coat laid over the colour, from 0 (none) to 1.

    It is the clearcoat of three.js's ``MeshPhysicalMaterial``."""

    clearcoat_roughness: float = 0.0
    """The coat's own roughness, from 0 to 1."""

    def __post_init__(self) -> None:
        if len(self.color) != 3 or not all(0 <= c <= 1 for c in self.color):
            raise ValueError(f"color is three values from 0 to 1, got {self.color!r}.")
        if not 0 < self.opacity <= 1:
            raise ValueError(f"opacity must be over 0, at most 1; got {self.opacity}.")
        for name in ("roughness", "clearcoat", "clearcoat_roughness"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} is from 0 to 1, got {getattr(self, name)}.")


@dataclass(frozen=True)
class MatchByPosition:
    """Each joint of a modelled skin on the body it rests on, found by position.

    The body is the one whose origin, or one of whose geoms' centres, lies nearest the
    joint with the robot at ``rest_pose``, within ``tolerance`` metres. Names play no
    part, so a model rebuilt with its geoms renumbered matches alike. Half or fewer of
    the joints on the robot is an error from [SceneHandle.add_skin][]: the file is
    modelled on another robot, or at another pose.
    """

    tolerance: float = MATCH_TOLERANCE
    """How far, in metres, a joint may rest from the origin or centre it matches.

    ``MATCH_TOLERANCE`` is 5 mm."""

    align: bool = True
    """First move the file onto the robot, by the translation most joints agree on.

    For a scene that stands the robot elsewhere than the file has it. A file whose
    joints mostly land on the robot as they are is left in place."""

    def __post_init__(self) -> None:
        if self.tolerance <= 0:
            raise ValueError(f"tolerance must be positive, got {self.tolerance}.")


@dataclass(frozen=True)
class SkinConfig:
    """Everything one skin needs: a rigged character posed from a robot's bodies.

    ``offset`` and ``hips_offset`` are in MuJoCo's frame (x forward, y left, z up).
    ``rest_offsets`` are in the character's own frame as VRM 1.0 defines it (y up,
    facing +z, its left toward +x), whatever the file is. A VRM brings its humanoid,
    springs, units, materials and license itself, so the fields marked ``.glb`` only
    are refused for one. A ``.glb`` modelled on the robot itself goes in
    [ModelledSkinConfig][] instead.

    The demo's Showcase (``examples/demo/main.py``) has two skins scenes, VRM avatars on
    the G1 and ``.glb`` animals on the Go1, their files in ``skins/`` of
    [ttktjmt/mjswan](https://huggingface.co/ttktjmt/mjswan) on the Hugging Face Hub,
    each with its license. ``mjswan skin map`` drafts a config for a new file; see the
    [CLI](../getting-started/cli.md#mjswan-skin-map).
    """

    bones: Mapping[str, str]
    """Bone to robot body.

    A bone is a VRM humanoid bone name (``"leftUpperArm"``) for a ``.vrm`` or a ``.glb``
    given ``humanoid``, else one of the ``.glb``'s node names. Several bones may share a
    body, and a body name may leave out its entity prefix (``"pelvis"`` finds
    ``"robot/pelvis"``). A humanoid's ``hips``, or a node map's topmost node, carries
    the position."""

    source: str | None = None
    """Local path or http(s) URL of the ``.vrm`` or ``.glb``.

    A URL is downloaded by [SceneHandle.add_skin][]; either way the build bundles the
    file byte for byte."""

    humanoid: Mapping[str, str] | str | None = None
    """``.glb`` only: VRM humanoid bone to node name, or a preset.

    A preset is a name in ``HUMANOID_PRESETS`` (``"mixamo"``, matched with or without
    Mixamo's ``mixamorig:`` prefix). A four-legged animal maps its front legs as arms.
    ``None`` keys ``bones`` by node name instead."""

    limbs: Sequence[tuple[str, str, str]] = ()
    """``.glb`` only: a node map's arms and legs, as ``(upper, lower, end)`` bones.

    Each is a key of ``bones``, and each after the first is the nearest mapped node
    below the one before. The limbs are what ``retarget="hybrid"`` bends; a humanoid's
    come from its bones."""

    reparent: Mapping[str, str] = field(default_factory=dict)
    """``.glb`` only: node to the node to hang it from instead, its rest pose kept.

    Applied before anything else reads the nesting. For a rig whose feet an IK control
    carries rather than its legs, as Quaternius's animals do: posed from joint angles
    alone, the feet would stay behind. The file itself is bundled unchanged."""

    scale: float = 1.0
    """``.glb`` only: metres per unit of the file."""

    facing: Literal["+z", "-z", "+x", "-x"] = "+z"
    """``.glb`` only: the axis the model faces (glTF's convention is ``+z``)."""

    springs: Sequence[SpringChain] = ()
    """``.glb`` only: chains that swing as a VRM's spring bones do.

    See [SpringChain][]."""

    material: ToonShading | SolidShading | None = None
    """``.glb`` only: draw its PBR materials as MToon, or every mesh in one colour.

    [ToonShading][] draws MToon, balanced against the scene's lights as a VRM's
    materials are; [SolidShading][] draws one colour."""

    rest_pose: str | Mapping[str, float] | None = None
    """The robot's pose while the character holds its own rest pose, as the file has it.

    A keyframe's name, or joint to value (radians, metres) over the zero pose, joints
    not named left at zero. Every VRM rests in a T-pose, so for a humanoid robot this is
    its joints set to hold the arms out straight (``examples/demo/main.py`` has the
    G1's). ``None``: the zero pose."""

    rest_offsets: Mapping[str, tuple[float, float, float]] = field(default_factory=dict)
    """Bone to a turn on top of ``rest_pose``, for what the robot's joints cannot pose.

    The turn is in degrees about the character's x, then y, then z axis, taken from the
    bone's rest while the robot is at ``rest_pose``."""

    height_ratio: float | None = None
    """Scale from the robot root's height to the character's root bone height.

    Both heights are above the ground under the robot (the first group-0 geom below it
    that is not the robot's), so a hill lifts both alike. Across the floor the root bone
    follows the root exactly. ``None``: the root bone's height above the character's
    lowest point at rest, over the robot root's above its soles at ``rest_pose``."""

    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Added to the character's position, in metres.

    The character moves where the robot moves, this far aside. The default draws it
    over the robot; ``(0, 1, 0)`` stands it 1 m to the robot's left."""

    hips_offset: tuple[float, float, float] | None = None
    """Where the root bone sits on the body it maps to, in metres.

    In that body's own frame, so it turns with the robot. ``None`` centres the
    character's limbs over the robot's across the floor: a fox's hips bone is its
    pelvis, behind a Go1's mid-trunk origin."""

    hide_robot: bool = True
    """Stop drawing the robot the skin follows, so the character is drawn in its place.

    The MJCF skins and flexes that hang on that robot alone go with it. ``False`` draws
    both, as when ``offset`` stands it beside the robot. A hidden robot is still
    simulated, collides and can be grabbed, and Debug Viz's **Xray** switch draws it
    through the skin."""

    brightness: float = 1.0
    """Scales the character's toon (MToon) colours.

    The viewer first divides them by the scene's summed light when that exceeds 1: a
    toon shader takes every light it faces in full, so MuJoCo's several lights would
    clip it to white."""

    mujoco_springs: bool = False
    """Simulate the spring bones as MuJoCo bodies.

    They run every 1/240 s in a model beside the scene's that the robot never touches.
    ``False`` leaves them to three-vrm's springs, which cost less per frame."""

    retarget: Literal["rotation", "position", "hybrid"] = "hybrid"
    """How the character follows the robot.

    ``"hybrid"`` turns each bone the way its body has turned since ``rest_pose``,
    keeping the character's proportions, then bends each arm and leg (two-bone IK, each
    bone keeping its length) so its hand or foot lands on the robot's, the whole
    character lowered as far as the feet it stands on need to reach. ``"rotation"``
    only turns the bones: the hands and feet land where the character's own lengths put
    them. ``"position"`` fixes every bone to its body, as the robot's own meshes are,
    for a model made to the robot's proportions; on any other, the mesh stretches or
    folds across the joints, and [SceneHandle.add_skin][] warns."""

    license: str | None = None
    """``.glb`` only: a path to its license text, or a generatable SPDX id.

    Generatable ids include ``"CC-BY-4.0"`` and ``"CC0-1.0"``. The text is written to
    the project's ``licenses/`` as ``LICENSE.skin-<id>``, as
    [SceneHandle.add_attribution][] writes it. A VRM's license is its own ``meta``."""

    notice: str | None = None
    """``.glb`` only: its attribution, a path or the text itself.

    Written to the project's ``licenses/`` as ``NOTICE.skin-<id>``."""

    hide_tendons: bool | None = None
    """Stop drawing the model's tendons while the skin is shown.

    ``None``: as ``hide_robot``, so a character in the robot's place hides its tendons
    too."""

    name: str = ""
    """Shown in the viewer's Skin menu. Set by [SceneHandle.add_skin][]."""

    id: str = ""
    """``name2id(name)``, unique within the scene; the bundled file's stem."""

    def __post_init__(self) -> None:
        if not self.bones:
            raise ValueError("SkinConfig.bones is empty: map at least the root bone.")
        unmapped = sorted(set(self.rest_offsets) - set(self.bones))
        if unmapped:
            raise ValueError(
                f"rest_offsets names bones that bones does not map: {unmapped}."
            )
        for limb in self.limbs:
            if len(limb) != 3 or len(set(limb)) != 3:
                raise ValueError(
                    f"A limb is (upper, lower, end), three bones; got {limb!r}."
                )
            missing = [bone for bone in limb if bone not in self.bones]
            if missing:
                raise ValueError(
                    f"limbs names bones that bones does not map: {missing}."
                )
        looped = sorted(node for node, to in self.reparent.items() if node == to)
        if looped:
            raise ValueError(f"reparent hangs {looped} from themselves.")
        if self.facing not in FACING_TURNS:
            raise ValueError(
                f"facing must be one of {sorted(FACING_TURNS)}, got {self.facing!r}."
            )
        if self.retarget not in ("rotation", "position", "hybrid"):
            raise ValueError(
                f"retarget must be 'rotation', 'position' or 'hybrid', got {self.retarget!r}."
            )
        for name in ("scale", "brightness", "height_ratio"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")


@dataclass(frozen=True)
class ModelledSkinConfig:
    """A ``.glb`` modelled on the robot itself, so nothing is fitted or measured.

    The file is made over the robot at its rest pose, in its world frame (glTF's y up
    standing for MuJoCo's z up), as MyoSuite's muscle atlas is over its full body. Each
    skin joint is fixed to the body it rests on, at the pose its inverse bind matrix
    gives, so with the robot at ``rest_pose`` every vertex is drawn where the file has
    it, and after that moves as the bodies it is weighted to do. A VRM is refused: a
    character goes in [SkinConfig][].

    Examples:
        ```python
        scene.add_skin(
            "Muscles",
            mjswan.ModelledSkinConfig(
                "muscles.glb",
                hide_tendons=True,
                material=mjswan.SolidShading(color=(0.68, 0.37, 0.35)),
                license="CC-BY-4.0",
                notice="Muscles by ...",
            ),
        )
        ```
    """

    source: str
    """Local path or http(s) URL of the ``.glb``, bundled byte for byte."""

    bones: Mapping[str, str] | MatchByPosition = MatchByPosition()
    """Joint (a node name) to robot body, or [MatchByPosition][] to find the bodies.

    A body name may leave out its entity prefix. [MatchByPosition][] finds the body
    each joint rests on. A mesh moved by a joint with no body is not drawn."""

    rest_pose: str | Mapping[str, float | Sequence[float]] | None = None
    """The robot's pose the file was modelled at.

    A keyframe's name, or joint to value (radians, metres) over the zero pose, a free
    joint's value being its position and quaternion, for a scene that stands the robot
    turned. ``None``: the zero pose."""

    scale: float = 1.0
    """Metres per unit of the file."""

    hide_robot: bool = False
    """Stop drawing the robot the joints follow.

    The default draws both, the file over the robot."""

    hide_tendons: bool | None = None
    """Stop drawing the model's tendons while the skin is shown.

    For meshes that draw the muscles themselves. ``None``: as ``hide_robot``."""

    material: ToonShading | SolidShading | None = None
    """Draw its PBR materials as MToon, or every mesh in one colour.

    [ToonShading][] draws MToon and [SolidShading][] one colour: for a file with no
    materials or normals, which three.js draws metallic and faceted.
    [SceneHandle.add_skin][] warns about such a file when this is unset."""

    license: str | None = None
    """A path to its license text, or a generatable SPDX id (``"CC-BY-4.0"``).

    Written to the project's ``licenses/`` as ``LICENSE.skin-<id>``, as in
    [SkinConfig][]."""

    notice: str | None = None
    """Its attribution, a path or the text itself.

    Written to the project's ``licenses/`` as ``NOTICE.skin-<id>``."""

    name: str = ""
    """Shown in the viewer's Skin menu. Set by [SceneHandle.add_skin][]."""

    id: str = ""
    """``name2id(name)``, unique within the scene; the bundled file's stem."""

    def __post_init__(self) -> None:
        if not isinstance(self.bones, MatchByPosition) and not self.bones:
            raise ValueError(
                "ModelledSkinConfig.bones is empty: map a joint, or match by position."
            )
        if self.scale <= 0:
            raise ValueError(f"scale must be positive, got {self.scale}.")


@dataclass(frozen=True)
class ResolvedSkin:
    """A skin as [SceneHandle.add_skin][] resolved it against its file
    and the scene's model: what the build writes."""

    config: SkinConfig
    """With ``source`` a local file, ``name`` and ``id`` set."""
    file: SkinFile
    rig: Literal["vrm", "humanoid", "nodes"]
    nodes: dict[str, int]
    """A ``.glb``'s bone -> node index; empty for a VRM, which names its own."""
    root: str
    """The bone that carries the position."""
    limbs: list[tuple[str, str, str]]
    """The arms and legs ``retarget="hybrid"`` bends."""
    springs: list[dict[str, Any]]
    rest_offsets: dict[str, list[float]]
    """Bone -> ``[x, y, z, w]``: ``rest_pose`` and ``rest_offsets`` together."""
    root_height: float | None
    hips_offset: tuple[float, float, float]
    reparent: list[tuple[int, int]] = field(default_factory=list)
    """``(node, new parent)`` indices, in order, for the browser to nest as ``file`` is."""

    @property
    def path(self) -> str:
        """Where the build puts the file, relative to the scene directory."""
        return (
            f"assets/{self.config.id}.{'vrm' if self.file.format == 'vrm' else 'glb'}"
        )


@dataclass(frozen=True)
class ResolvedModelledSkin:
    """A modelled skin as [SceneHandle.add_skin][] resolved it against
    its file and the scene's model: what the build writes."""

    config: ModelledSkinConfig
    """With ``source`` a local file, ``name`` and ``id`` set."""
    file: SkinFile
    bones: dict[str, str]
    """Joint -> the body it follows, by the model's full name."""
    nodes: dict[str, int]
    """Joint -> node index."""
    align: tuple[float, float, float]
    """Added to the file to put it on the robot: MuJoCo's frame, metres."""
    rest_qpos: list[float] | None
    """The model's ``qpos`` at ``rest_pose``; None for the zero pose."""
    rig: Literal["modelled"] = "modelled"
    """Tells it from a ``ResolvedSkin`` where the object model is not imported."""

    @property
    def path(self) -> str:
        """Where the build puts the file, relative to the scene directory."""
        return f"assets/{self.config.id}.glb"


def resolve_skin(
    config: SkinConfig | ModelledSkinConfig, model: mujoco.MjModel | None
) -> ResolvedSkin | ResolvedModelledSkin:
    """*config* resolved: its file read and checked, its bones found, and, given the
    scene's *model*, its rest pose and hips measured against the robot, or a modelled
    skin's joints matched to the bodies they rest on.

    Raises ``FileNotFoundError`` for a missing file, ``urllib.error.URLError`` for
    a URL that does not download, and ``ValueError`` for a file or a map that does
    not fit.
    """
    if isinstance(config, ModelledSkinConfig):
        return _resolve_modelled(config, model)
    file, reparent = _reparented(config, read_skin_file(_local_source(config)))
    rig, nodes, root = _bones(config, file)
    springs = [_spring(chain, file) for chain in config.springs]
    limbs = _limbs(config, rig)

    at = file.positions(config.scale, config.facing)
    named = file.human_bones if file.format == "vrm" else nodes
    positions = {bone: at[n] for bone, n in named.items()}

    turns: dict[str, list[float]] = {}
    root_height = None
    hips = config.hips_offset or (0.0, 0.0, 0.0)
    if model is not None:
        bodies = _bodies(config, model)
        rest = pose_at_rest(model, config.rest_pose)
        turns = rest_offsets(model, bodies, root, rest)
        root_height = round(standing_height(model, bodies[root], rest), 6)
        # Each limb's first bone -> the mapped bone it hangs from.
        limb_roots = {
            upper: above
            for upper, _, _ in limbs
            if upper in positions and (above := _hangs_from(upper, config, file, nodes))
        }
        if config.hips_offset is None and root in positions:
            hips = hips_offset(
                model, bodies, root, rest, limb_roots=limb_roots, positions=positions
            )
        if config.retarget == "position":
            measured = [
                limb
                for limb in limbs
                if limb[0] in limb_roots and all(bone in positions for bone in limb)
            ]
            _warn_stretch(
                file,
                model,
                bodies,
                measured,
                limb_roots=limb_roots,
                positions=positions,
            )
    for bone, degrees in config.rest_offsets.items():
        turns[bone] = quat_mul(
            turns.get(bone, [0.0, 0.0, 0.0, 1.0]), euler_to_quat(degrees)
        )

    return ResolvedSkin(
        config=replace(config, source=str(file.path)),
        file=file,
        rig=rig,
        nodes=nodes,
        root=root,
        limbs=limbs,
        springs=springs,
        rest_offsets=turns,
        root_height=root_height,
        hips_offset=hips,
        reparent=reparent,
    )


def _resolve_modelled(
    config: ModelledSkinConfig, model: mujoco.MjModel | None
) -> ResolvedModelledSkin:
    file = read_skin_file(_local_source(config))
    name = file.path.name
    if file.format == "vrm":
        raise ValueError(
            f"{name} is a VRM, a character with a humanoid of its own: give it to "
            "SkinConfig, which fits it to the robot."
        )
    if not file.joints:
        raise ValueError(f"{name} has no skin: no joints to fix its meshes to.")
    if model is None:
        raise ValueError(
            "A modelled skin follows the robot's bodies, so it needs the scene's model."
        )
    rest = pose_at_rest(model, config.rest_pose)
    joints = sorted(file.joints)
    shift = np.zeros(3)
    match = config.bones
    if isinstance(match, MatchByPosition):
        found, shift = match_by_position(
            model,
            rest,
            file.mujoco_positions(config.scale)[joints],
            match.tolerance,
            match.align,
        )
        bodies = {j: b for j, b in zip(joints, found) if b is not None}
        if 2 * len(bodies) <= len(joints):
            raise ValueError(
                f"{name}: {len(bodies) or 'none'} of its {len(joints)} joints rest on "
                f"the robot (within {match.tolerance * 1000:g} mm of a body origin or a "
                "geom centre at rest_pose), too few to place it. Is it modelled on "
                "another robot, or at another rest_pose? A character goes in "
                "SkinConfig, which fits it to the robot."
            )
        # A name the file leaves empty or repeats keys no joint alone.
        count = Counter(file.names)
        keys = {j: file.names[j] for j in bodies}
        keys = {j: k if k and count[k] == 1 else f"{k}#{j}" for j, k in keys.items()}
    else:
        keys, bodies = {}, {}
        for node_name, body_name in match.items():
            node = file.node(node_name)
            if node not in file.joints:
                raise ValueError(f"{name}'s node {node_name!r} is not a joint.")
            keys[node] = node_name
            bodies[node] = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, resolve_body(model, body_name) or ""
            )
        missing = sorted({match[keys[j]] for j, b in bodies.items() if b < 0})
        if missing:
            raise ValueError(f"The scene's model has no body named {missing}.")

    trees = sorted({int(model.body_rootid[b]) for b in bodies.values()})
    if len(trees) > 1:
        warnings.warn(
            f"{name}'s joints rest on {len(trees)} trees of bodies "
            f"({', '.join(model.body(t).name for t in trees)}): is something else at "
            "the robot's joints at rest_pose?",
            stacklevel=4,
        )
    lost = [file.names[j] for j in joints if j not in bodies]
    if lost:
        shown = ", ".join(lost[:5]) + (", ..." if len(lost) > 5 else "")
        warnings.warn(
            f"{name}: {len(lost)} of its {len(joints)} joints follow no body ({shown}); "
            "the meshes they move are not drawn.",
            stacklevel=4,
        )
    if config.material is None and (file.without_material or file.without_normals):
        warnings.warn(
            f"{name}: {file.without_material} of its meshes have no material and "
            f"{file.without_normals} no normals, which the viewer draws metallic and "
            "faceted. material=SolidShading(color=...) draws them in one colour, smooth.",
            stacklevel=4,
        )
    # + 0.0 so a -0.0 is written as 0.0.
    ax, ay, az = (round(float(a), 6) + 0.0 for a in shift)
    return ResolvedModelledSkin(
        config=replace(config, source=str(file.path)),
        file=file,
        bones={keys[j]: model.body(b).name for j, b in bodies.items()},
        nodes={keys[j]: j for j in bodies},
        align=(ax, ay, az),
        rest_qpos=None if config.rest_pose is None else rest.qpos.tolist(),
    )


def _reparented(
    config: SkinConfig, file: SkinFile
) -> tuple[SkinFile, list[tuple[int, int]]]:
    """*file* nested as ``reparent`` says, and the moves as node indices.

    Only the nesting changes: ``rest`` holds each node where it stands in the file,
    which a move that keeps the rest pose leaves alone. A VRM is refused by ``_bones``.
    """
    if not config.reparent or file.format == "vrm":
        return file, []
    parents = list(file.parents)
    moves = []
    for name, parent_name in config.reparent.items():
        node, parent = file.node(name), file.node(parent_name)
        above: int | None = parent
        while above is not None:
            if above == node:
                raise ValueError(
                    f"reparent hangs {name!r} from {parent_name!r}, which hangs from it."
                )
            above = parents[above]
        parents[node] = parent
        moves.append((node, parent))
    return replace(file, parents=tuple(parents)), moves


def _local_source(config: SkinConfig | ModelledSkinConfig) -> Path:
    if config.source is None:
        raise ValueError(
            "SkinConfig.source is not set: give the .vrm's or .glb's path or URL."
        )
    if _URL.match(config.source):
        from .source import url

        return url.fetch_file(config.source)
    path = Path(config.source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Skin file not found: {path}")
    return path


#: Fields a VRM brings itself, so its config may not set them.
_GLTF_ONLY = (
    "humanoid",
    "limbs",
    "reparent",
    "scale",
    "facing",
    "springs",
    "material",
    "license",
    "notice",
)


def _bones(
    config: SkinConfig, file: SkinFile
) -> tuple[Literal["vrm", "humanoid", "nodes"], dict[str, int], str]:
    """Which rig the file is, each bone's node, and the bone that carries the position."""
    if file.format == "vrm":
        defaults = {f.name: f.default for f in fields(SkinConfig)}
        set_here = [
            name
            for name in _GLTF_ONLY
            if getattr(config, name) != defaults[name]
            and getattr(config, name) not in (None, (), [], {})
        ]
        if set_here:
            raise ValueError(
                f"{file.path.name} is a VRM: its humanoid, springs, units, materials and "
                f"license are the file's, bundled unmodified. Remove {', '.join(set_here)}."
            )
        _require_vrm_bones(config)
        absent = sorted(set(config.bones) - set(file.human_bones))
        if absent:
            warnings.warn(
                f"{file.path.name} has no {', '.join(absent)}; it stays at rest.",
                stacklevel=4,
            )
        return "vrm", {}, "hips"

    if config.humanoid is not None:
        if config.limbs:
            raise ValueError(
                "limbs are for a node map; a humanoid's come from its bones."
            )
        _require_vrm_bones(config)
        humanoid = resolve_humanoid(config.humanoid, file)
        unnamed = sorted(set(config.bones) - set(humanoid))
        if unnamed:
            raise ValueError(f"bones maps {unnamed}, which humanoid does not name.")
        rig = "humanoid"
        nodes = {bone: humanoid[bone] for bone in config.bones}
    else:
        rig = "nodes"
        nodes = _named_nodes(config, file)
    # The browser poses a .glb by its own nesting, the topmost mapped node carrying it.
    tops = [bone for bone in nodes if _above(bone, nodes, file) is None]
    if len(tops) != 1 or (rig == "humanoid" and tops != ["hips"]):
        which = "hips, " if rig == "humanoid" else ""
        raise ValueError(
            f"bones must have one topmost node, {which}which carries the position; "
            f"{tops} are."
        )
    for upper, lower, end in _limbs(config, rig):
        if _above(lower, nodes, file) != upper or _above(end, nodes, file) != lower:
            raise ValueError(
                f"limb {(upper, lower, end)!r} is not a chain of the file's nodes, "
                "each the nearest mapped one below the one before."
            )

    swinging = {n for chain in config.springs for n in _chain_joints(chain, file)}
    posed = sorted(bone for bone, n in nodes.items() if n in swinging)
    if posed:
        raise ValueError(f"springs would swing {posed}, which bones already poses.")
    return rig, nodes, tops[0]


def _named_nodes(config: SkinConfig, file: SkinFile) -> dict[str, int]:
    nodes = {}
    for bone in config.bones:
        try:
            nodes[bone] = file.node(bone)
        except ValueError as exc:
            hint = (
                " Give humanoid to key bones by VRM bone name."
                if bone in VRM_HUMAN_BONES
                else ""
            )
            raise ValueError(f"{exc}{hint}") from None
    return nodes


def _above(bone: str, nodes: Mapping[str, int], file: SkinFile) -> str | None:
    """The mapped bone whose node is nearest above *bone*'s."""
    by_node = {n: b for b, n in nodes.items()}
    found = file.nearest_ancestor(nodes[bone], by_node)
    return None if found is None else by_node[found]


def _require_vrm_bones(config: SkinConfig) -> None:
    unknown = sorted(set(config.bones) - VRM_HUMAN_BONES)
    if unknown:
        raise ValueError(f"Not VRM humanoid bones: {unknown}.")
    if "hips" not in config.bones:
        raise ValueError(
            "SkinConfig.bones must map 'hips', which carries the position."
        )


def _limbs(config: SkinConfig, rig: str) -> list[tuple[str, str, str]]:
    if rig == "nodes":
        return list(config.limbs)
    return [
        limb for limb in HUMANOID_LIMBS if all(bone in config.bones for bone in limb)
    ]


def _hangs_from(
    bone: str, config: SkinConfig, file: SkinFile, nodes: Mapping[str, int]
) -> str | None:
    """The nearest mapped bone *bone* hangs from: as VRM nests them in a VRM, as the
    file does in a .glb."""
    if file.format == "gltf":
        return _above(bone, nodes, file)
    return next((b for b in bone_ancestors(bone) if b in config.bones), None)


def _bodies(config: SkinConfig, model: mujoco.MjModel) -> dict[str, int]:
    found = {bone: resolve_body(model, body) for bone, body in config.bones.items()}
    missing = sorted(
        {config.bones[bone] for bone, name in found.items() if name is None}
    )
    if missing:
        raise ValueError(f"The scene's model has no body named {missing}.")
    return {
        bone: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for bone, name in found.items()
        if name is not None
    }


def _warn_stretch(
    file: SkinFile,
    model: mujoco.MjModel,
    bodies: Mapping[str, int],
    limbs: Sequence[tuple[str, str, str]],
    *,
    limb_roots: Mapping[str, str],
    positions: Mapping[str, Any],
) -> None:
    ratios = limb_ratios(
        model, bodies, limbs, limb_roots=limb_roots, positions=positions
    )
    off = sorted(r for r in ratios.values() if abs(r - 1) > STRETCH_TOLERANCE)
    if off:
        span = (
            f"x{off[0]:.2f}"
            if off[0] == off[-1]
            else f"x{off[0]:.2f} to x{off[-1]:.2f}"
        )
        warnings.warn(
            f"{file.path.name}: retarget='position' will stretch it: its arms and legs are "
            f"{span} the robot's lengths. 'hybrid' keeps its own.",
            stacklevel=4,
        )


def _chain_joints(chain: SpringChain, file: SkinFile) -> list[int]:
    """A spring chain's nodes: its root, then each first child down to the last."""
    joints = [file.node(chain.root)]
    while children := file.children(joints[-1]):
        joints.append(children[0])
    return joints


def _spring(chain: SpringChain, file: SkinFile) -> dict[str, Any]:
    joints = _chain_joints(chain, file)
    if len(joints) < 2 and chain.tip is None:
        raise ValueError(
            f"Spring {chain.root!r} has no child to swing toward; give it a tip."
        )
    return {
        "joints": joints,
        "stiffness": chain.stiffness,
        "drag": chain.drag,
        "gravity": chain.gravity,
        "gravity_dir": list(chain.gravity_dir),
        "hit_radius": chain.hit_radius,
        **({"tip": chain.tip} if chain.tip is not None else {}),
        "colliders": [
            {
                "node": file.node(c.node),
                "radius": c.radius,
                "offset": list(c.offset),
                **({"tail": list(c.tail)} if c.tail else {}),
            }
            for c in chain.colliders
        ],
    }


class SkinHandle:
    """A skin added to a scene.

    Returned by [SceneHandle.add_skin][]. Its config is frozen; to change a skin, add a
    new one.

    Args:
        skin: The skin as resolved: its file read and checked, its bones found.
        scene: The scene the skin was added to.
    """

    def __init__(
        self, skin: ResolvedSkin | ResolvedModelledSkin, scene: SceneHandle
    ) -> None:
        self._skin = skin
        self._scene = scene

    @property
    def config(self) -> SkinConfig | ModelledSkinConfig:
        """The config as added, its ``source`` a local file."""
        return self._skin.config

    @property
    def name(self) -> str:
        """Shown in the viewer's Skin menu."""
        return self._skin.config.name

    @property
    def id(self) -> str:
        """``name2id(name)``, unique within the scene; the bundled file's stem."""
        return self._skin.config.id

    @property
    def source(self) -> str | None:
        """The local file the build bundles, a URL source's download."""
        return self._skin.config.source

    @property
    def format(self) -> Literal["vrm", "gltf"]:
        """What the file is, read from its content."""
        return self._skin.file.format


__all__ = [
    "HUMANOID_PRESETS",
    "VRM_HUMAN_BONES",
    "MatchByPosition",
    "ModelledSkinConfig",
    "ResolvedModelledSkin",
    "ResolvedSkin",
    "SkinConfig",
    "SkinHandle",
    "SolidShading",
    "SpringChain",
    "SpringCollider",
    "ToonShading",
    "resolve_body",
    "resolve_skin",
]
