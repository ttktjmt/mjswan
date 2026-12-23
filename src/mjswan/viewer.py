"""Viewer configuration for mjswan scenes: the camera, graphics settings and muscles."""

from __future__ import annotations

import enum
import math
import numbers
from dataclasses import dataclass
from typing import Any, Literal, get_args

ColorManagement = Literal["classic", "filament"]

ToneMapping = Literal[
    # three.js's operators
    "none",
    "linear",
    "reinhard",
    "cineon",
    "aces_filmic",
    "agx",
    "neutral",
    # MuJoCo Filament's, as it means them: `pbr_neutral` is `neutral`, `aces_legacy` is
    # `aces_filmic`, `aces` is `aces_filmic` at 0.6 of the exposure, `filmic` Narkowicz's
    "pbr_neutral",
    "aces_legacy",
    "aces",
    "filmic",
]

ColorSpace = Literal["srgb", "linear"]

#: The settings only the Filament renderer reads.
_FILAMENT_FIELDS = ("tone_mapping", "exposure", "output_color_space", "base_color_type")


@dataclass
class ViewerConfig:
    """Viewer configuration for a scene: the camera, and how the scene is drawn.

    Applied to a scene with [SceneHandle.set_viewer][]. Matches the API of
    ``mjlab.viewer.ViewerConfig``, plus the graphics settings mjlab's viewer does not
    have (``color_management`` onwards).

    Each of ``lookat``, ``distance``, ``fovy``, ``elevation`` and ``azimuth`` left unset is
    MuJoCo's: the build takes it from the model as ``mjv_defaultFreeCamera`` places the
    free camera, so a scene opens as in MuJoCo's own viewer, whatever its size. A model
    sets these in its ``<statistic>`` and ``<visual><global>``.

    The four Filament settings (``tone_mapping``, ``exposure``, ``output_color_space``
    and ``base_color_type``) raise ``ValueError`` with ``color_management="classic"``,
    which would ignore them. Left unset, the build reads each from the model's
    ``<custom>`` flag under MuJoCo 4.0's name, then takes MuJoCo's default; a flag
    value MuJoCo does not know warns and takes the default. Every scene gets them, so
    the viewer can switch a classic one to Filament.

    Camera sensors are drawn as mujoco_warp draws them, whatever the settings: ``rgba``
    as written, textures as stored, no reflection or haze, shadows by the sensor's
    ``use_shadows``.

    Raises:
        ValueError: If a setting is not one of its choices, ``exposure`` is not a
            finite number, or a Filament setting is set with
            ``color_management="classic"``.
    """

    lookat: tuple[float, float, float] | None = None
    """Look-at point in MuJoCo coordinates (x forward, y left, z up), from the tracked
    body's position when ``origin_type`` tracks one. Unset, the model's center, or the
    body itself when ``body_name`` names the one to track."""

    distance: float | None = None
    """Distance from the look-at point to the viewer. Unset, 1.5 times the model's
    extent."""

    fovy: float | None = None
    """Vertical field of view in degrees. Unset, the model's, 45 in MuJoCo by default."""

    elevation: float | None = None
    """Viewer elevation in degrees (negative = viewer above the look-at point). Unset,
    the model's, -45 in MuJoCo by default."""

    azimuth: float | None = None
    """Viewer azimuth in degrees: the direction the viewer looks, CCW from the x-axis
    (forward), as MuJoCo's free camera and mjlab measure it. Unset, the model's, 90 in
    MuJoCo by default."""

    class OriginType(enum.Enum):
        """The frame in which the viewer position and target are defined."""

        AUTO = enum.auto()
        """Track the first non-fixed body, or fall back to a free viewer."""
        WORLD = enum.auto()
        """Free viewer at the configured lookat point."""
        ASSET_ROOT = enum.auto()
        """Track the root body of the asset defined by ``entity_name``."""
        ASSET_BODY = enum.auto()
        """Track the body defined by ``body_name`` in the asset defined by
        ``entity_name``."""

    origin_type: OriginType = OriginType.AUTO
    """How the camera tracks the scene: one of [ViewerConfig.OriginType][]."""

    entity_name: str | None = None
    """Name of the asset/entity (unused in single-entity scenes)."""

    body_name: str | None = None
    """Body to track when ``origin_type`` is ``ASSET_BODY``."""

    env_idx: int = 0
    """Environment index to follow."""

    max_extra_envs: int = 2
    """Number of neighboring environments to render around ``env_idx``."""

    enable_reflections: bool = True
    """Reflections, as MuJoCo's ``mjRND_REFLECTION``: the first opaque plane or box top
    with a material ``reflectance`` mirrors the model's geoms, scaled by it."""

    enable_shadows: bool = True
    """Shadows, as MuJoCo's ``mjRND_SHADOW``: cast from each directional or spot light
    with ``castshadow``."""

    height: int = 240
    """Viewer canvas height in pixels."""

    width: int = 320
    """Viewer canvas width in pixels."""

    color_management: ColorManagement = "classic"
    """How colours become pixels; three.js draws both. ``"classic"`` as MuJoCo's classic
    renderer: ``rgba`` as written, an sRGB 2D texture decoded and the output not
    encoded, so darker than the file, a cube or skybox as stored, and no tone mapping.
    ``"filament"`` as its Filament renderer: colour managed, tone mapped and exposed."""

    tone_mapping: ToneMapping | None = None
    """Filament only. Every operator three.js has (``"none"``, ``"linear"``,
    ``"reinhard"``, ``"cineon"``, ``"aces_filmic"``, ``"agx"``, ``"neutral"``) and
    MuJoCo's names with their meaning: ``"pbr_neutral"`` is ``"neutral"``,
    ``"aces_legacy"`` is ``"aces_filmic"``, ``"aces"`` is ``"aces_filmic"`` at 0.6 of
    the exposure, ``"filmic"`` Narkowicz's curve. Unset, the model's
    ``filament.cg.tone_mapping``, else ``"pbr_neutral"``."""

    exposure: float | None = None
    """Filament only, in stops, before tone mapping. Unset, the model's
    ``filament.cg.exposure``, else 0."""

    output_color_space: ColorSpace | None = None
    """Filament only: ``"srgb"`` encodes the output, ``"linear"`` leaves it. Unset, the
    model's ``filament.cg.output_color_space``, else ``"srgb"``."""

    base_color_type: ColorSpace | None = None
    """Filament only: how an ``rgba`` is read. ``"srgb"`` decodes it (and a
    [SolidShading][] colour, and the viewer's own: tendons, muscles, debug drawings,
    frustums), ``"linear"`` takes it as written. Unset, the model's
    ``filament.material.base_color_type``, else ``"srgb"``."""

    enable_haze: bool = True
    """Haze where the first infinite plane meets the skybox, as MuJoCo's ``mjRND_HAZE``:
    the model's ``<visual>`` ``haze`` and its colour, drawn only with a skybox."""

    def __post_init__(self) -> None:
        _check_choice("color_management", self.color_management, ColorManagement)
        _check_choice("tone_mapping", self.tone_mapping, ToneMapping)
        _check_choice("output_color_space", self.output_color_space, ColorSpace)
        _check_choice("base_color_type", self.base_color_type, ColorSpace)
        # JSON has no infinity: the browser would refuse the whole document.
        if self.exposure is not None and not math.isfinite(self.exposure):
            raise ValueError(
                f"ViewerConfig exposure={self.exposure!r} is not a finite number of stops."
            )
        if self.color_management == "classic":
            set_here = [
                name for name in _FILAMENT_FIELDS if getattr(self, name) is not None
            ]
            if set_here:
                raise ValueError(
                    f"ViewerConfig sets {', '.join(set_here)} with "
                    "color_management='classic', which draws as MuJoCo's classic renderer "
                    "does, with no tone mapping. Pass color_management='filament' to use "
                    "them."
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the manifest's ``camera`` entry (snake_case), leaving out what is
        unset."""
        d: dict[str, Any] = {
            "origin_type": self.origin_type.name,
            "height": self.height,
            "width": self.width,
        }
        if self.lookat is not None:
            d["lookat"] = [float(v) for v in self.lookat]
        for name in ("distance", "elevation", "azimuth", "fovy"):
            if (value := getattr(self, name)) is not None:
                d[name] = float(value)
        if self.entity_name is not None:
            d["entity_name"] = self.entity_name
        if self.body_name is not None:
            d["body_name"] = self.body_name
        return d

    @staticmethod
    def from_position(
        position: tuple[float, float, float],
        target: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        fovy: float | None = None,
        origin_type: "ViewerConfig.OriginType" = None,  # type: ignore[assignment]
        body_name: str | None = None,
    ) -> "ViewerConfig":
        """Create a ViewerConfig from an explicit viewer position and look-at target.

        Computes ``lookat``, ``distance``, ``elevation`` and ``azimuth`` from
        MuJoCo-coordinate position and target vectors.

        Args:
            position: Viewer position in MuJoCo coordinates (x forward, y left, z up).
            target: Look-at point in MuJoCo coordinates.
            fovy: Vertical field of view in degrees.
            origin_type: Tracking mode. Unset, ``ASSET_BODY`` when ``body_name`` is
                given, else ``WORLD``.
            body_name: Body to track.

        Returns:
            ViewerConfig looking at ``target`` from ``position``.
        """
        dx = position[0] - target[0]
        dy = position[1] - target[1]
        dz = position[2] - target[2]
        distance = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        elevation = math.degrees(math.asin(-dz / distance))
        azimuth = math.degrees(math.atan2(-dy, -dx))
        if origin_type is None:
            origin_type = (
                ViewerConfig.OriginType.ASSET_BODY
                if body_name is not None
                else ViewerConfig.OriginType.WORLD
            )
        return ViewerConfig(
            lookat=target,
            distance=distance,
            fovy=fovy,
            elevation=elevation,
            azimuth=azimuth,
            origin_type=origin_type,
            body_name=body_name,
        )


@dataclass(frozen=True)
class MuscleConfig:
    """How a scene draws its muscles until the viewer changes it.

    Applied to a scene with [SceneHandle.set_muscles][]. The fields are the viewer's
    **Muscle** folder, in the Scene section of a scene that has muscles: the muscles
    MyoSuite draws, muscle actuators on a spatial tendon that starts at a site. They are
    drawn only, never simulated. The defaults draw them as every other tendon.

    Raises:
        TypeError: If ``activation`` is not a bool, or ``scale`` or a colour channel is
            not a number.
        ValueError: If ``type`` is not one of its choices, ``scale`` is not positive and
            finite, or a colour is not three channels in [0, 1].
    """

    type: Literal["normal", "volumetric"] = "normal"
    """``normal`` draws the tendon path, as every tendon is drawn; ``volumetric``,
    MyoSuite's tube along it, a fusiform belly that keeps its volume as the path
    shortens."""

    activation: bool = False
    """Colour each muscle by its activation, from ``relaxed_rgb`` at 0% to ``active_rgb``
    at 100%; a path brightens by the activation's fourth root, as MyoSuite's does.
    Without it, a path is a tendon's colour and a tube MyoSuite's anatomical red."""

    relaxed_rgb: tuple[float, float, float] | None = None
    """The colour at 0% activation in [0, 1], read as a geom's ``rgba`` is. None takes
    MyoSuite's for the type."""

    active_rgb: tuple[float, float, float] | None = None
    """The colour at 100% activation, as ``relaxed_rgb``."""

    scale: float = 1.0
    """MyoSuite's ``muscle_scale``: multiplies every tube's radius."""

    def __post_init__(self) -> None:
        if self.type not in ("normal", "volumetric"):
            raise ValueError(
                f"MuscleConfig.type must be 'normal' or 'volumetric', not {self.type!r}"
            )
        if not isinstance(self.activation, bool):
            raise TypeError(
                f"MuscleConfig.activation must be a bool, not {self.activation!r}"
            )
        _check_number("MuscleConfig.scale", self.scale)
        if not (math.isfinite(self.scale) and self.scale > 0):
            raise ValueError(f"MuscleConfig.scale must be positive, not {self.scale!r}")
        for name in ("relaxed_rgb", "active_rgb"):
            rgb = getattr(self, name)
            if rgb is None:
                continue
            for channel in rgb:
                _check_number(f"MuscleConfig.{name}", channel)
            if not (
                len(rgb) == 3 and all(math.isfinite(c) and 0 <= c <= 1 for c in rgb)
            ):
                raise ValueError(
                    f"MuscleConfig.{name} must be three channels in [0, 1], not {rgb!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        """The manifest's ``muscles``: a colour left to MyoSuite's is absent."""
        # A numpy number passes the checks, but JSON writes only Python's own.
        entry: dict[str, Any] = {
            "type": self.type,
            "activation": self.activation,
            "scale": float(self.scale),
        }
        for name in ("relaxed_rgb", "active_rgb"):
            if (rgb := getattr(self, name)) is not None:
                entry[name] = [float(c) for c in rgb]
        return entry


def _check_number(name: str, value: Any) -> None:
    # A bool is an int, but the manifest would carry it as true, which the engine refuses.
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, not {value!r}")


def _check_choice(name: str, value: Any, choices: Any) -> None:
    if value is not None and value not in get_args(choices):
        raise ValueError(
            f"ViewerConfig {name}={value!r} is not one of {', '.join(get_args(choices))}."
        )


__all__ = [
    "ColorManagement",
    "ColorSpace",
    "MuscleConfig",
    "ToneMapping",
    "ViewerConfig",
]
