"""Command-term configuration and registration.

Named after ``mjlab.managers.command_manager``. As in mjlab, each policy owns a
dictionary of command terms, each producing a vector observations consume. The browser
UI is metadata on top: manual slider/button/checkbox controls are one built-in
``UiCommand`` term ([ui_command][]), and an mjlab command class is bound by cfg-class
name through [register_command][].
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

from .registry import Registry

CommandType = Literal["slider", "button", "checkbox"]


@dataclass
class SliderRangeConfig:
    """A companion ``Max <label>`` slider that rescales another slider's drag range.

    A [SliderConfig][] declares one through ``adjustable_range``. The control panel
    shows it just before the value slider, whose track then spans ``[-reach, reach]``,
    ``reach`` being the companion's value, as mjlab's own play GUI does for each
    velocity axis. It assumes symmetry around zero, which matches the velocity axes it
    exists for.

    Purely presentational: the companion has no command id, and its own value never
    reaches the engine or the policy. Narrowing the reach past the value slider's
    current value pulls that value in, as a drag would.
    """

    range: tuple[float, float] = (0.0, 2.0)
    """``(min, max)`` of the companion: how far the reach can be set."""

    default: float = 1.0
    """The reach the value slider starts with."""

    step: float = 0.05
    """The companion's increment."""

    label: str | None = None
    """The companion's label. Unset, the browser shows ``Max <label>``, ``<label>``
    being the value slider's."""

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "min": self.range[0],
            "max": self.range[1],
            "step": self.step,
            "default": self.default,
        }
        if self.label is not None:
            data["label"] = self.label
        return data


@dataclass
class SliderConfig:
    """A continuous slider in a command term's control panel.

    In a [ui_command][] term, its value is one component of the command.
    """

    name: str
    """Key of the input within its term. Its browser id is ``"<term>:<name>"``, with
    ``<term>`` the term's key in ``commands``, and the engine's
    [``commands``](engine.md#mjswanenginestate) controls take that id."""

    label: str
    """Human-readable label the control panel shows."""

    range: tuple[float, float] = (-1.0, 1.0)
    """``(min, max)`` bounds, which the engine clamps the value to. With
    ``adjustable_range`` set, the track spans the companion's ``[-reach, reach]``
    instead, and the value is still clamped to these bounds."""

    default: float = 0.0
    """Initial value, which each episode reset restores."""

    step: float = 0.01
    """The slider's increment."""

    enabled_when: str | None = None
    """``name`` of a checkbox in the same term that enables this slider. While it is
    unchecked, the slider and its companion are greyed out; greying out changes no
    value."""

    adjustable_range: SliderRangeConfig | None = None
    """A companion slider that rescales this one's drag range; see
    [SliderRangeConfig][]."""

    @property
    def min(self) -> float:
        """Lower bound of ``range``."""
        return self.range[0]

    @property
    def max(self) -> float:
        """Upper bound of ``range``."""
        return self.range[1]

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "type": "slider",
            "name": self.name,
            "label": self.label,
            "min": self.min,
            "max": self.max,
            "step": self.step,
            "default": self.default,
        }
        if self.enabled_when is not None:
            data["enabled_when"] = self.enabled_when
        if self.adjustable_range is not None:
            data["adjustable_range"] = self.adjustable_range.to_dict()
        return data


Slider = SliderConfig
"""The same class as [SliderConfig][]; use whichever name reads better."""


@dataclass
class CheckboxConfig:
    """A boolean toggle in a command term's control panel.

    In a [ui_command][] term, it is one component of the command: 1 when checked, 0 when
    not. A slider's ``enabled_when`` can name it, to grey that slider out while it is
    unchecked.
    """

    name: str
    """Key of the input within its term; its browser id is ``"<term>:<name>"``."""

    label: str
    """Human-readable label the control panel shows."""

    default: bool = False
    """Whether it starts checked; each episode reset restores it."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "checkbox",
            "name": self.name,
            "label": self.label,
            "default": self.default,
        }


Checkbox = CheckboxConfig
"""The same class as [CheckboxConfig][]; use whichever name reads better."""


@dataclass
class ButtonConfig:
    """A momentary push button in a command term's control panel.

    A button adds no value to the command. One named ``zero`` sets every slider of its
    term to 0, as mjlab's Zero button does; the engine has no action for any other name,
    and logs a warning the first time one is pressed.
    """

    name: str
    """Key of the input within its term; its browser id is ``"<term>:<name>"``."""

    label: str
    """Human-readable label the button shows."""

    icon: str | None = None
    """Tabler icon name, as viser's ``Icon`` spells it (``Icon.SQUARE_X`` is
    ``"square-x"``); the browser draws only the ones it bundles."""

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "type": "button",
            "name": self.name,
            "label": self.label,
        }
        if self.icon is not None:
            data["icon"] = self.icon
        return data


Button = ButtonConfig
"""The same class as [ButtonConfig][]; use whichever name reads better."""

CommandInput: TypeAlias = SliderConfig | ButtonConfig | CheckboxConfig
"""One input of a command term's control panel.

A [SliderConfig][], [ButtonConfig][] or [CheckboxConfig][]; a list of them makes a
[ui_command][].
"""


@dataclass
class CommandUiConfig:
    """The control panel of a command term."""

    inputs: list[CommandInput] = field(default_factory=list)
    """The inputs, in the order the panel lists them. In a [ui_command][] term this is
    also the order of their values in the command."""

    def to_dict(self) -> dict[str, Any]:
        return {"inputs": [inp.to_dict() for inp in self.inputs]}


@dataclass
class PendingCommandTrace:
    """An mjlab ``CommandTermCfg`` not yet traced to ONNX.

    Tracing needs a live env and an output directory, neither available at
    ``add_policy()`` time, so it is deferred to build time as for the other term kinds.
    """

    mjlab_cfg: Any
    """The raw mjlab ``CommandTermCfg``."""

    state_fields: list[str]
    """Attribute names on the built term constituting its hidden state."""

    command_field: str
    """Which state field is the command value."""

    trace_override: Callable[[Any], None] | None = None
    """Hook mutating a freshly ``build()``-constructed term in place, e.g. rebinding
    ``_resample_command`` to a trace-friendly implementation."""

    ui: dict[str, Any] | None = None
    """Author-authored control-panel descriptor, already resolved to a concrete dict."""

    viz: list[dict[str, Any]] | None = None
    """Debug-vis primitives, or ``None`` to draw nothing."""


@dataclass
class CommandTermConfig:
    """One command term, as the browser runs it.

    [ui_command][] and [velocity_command][] return one. Pass it in the ``commands`` of
    [SceneHandle.add_policy][], keyed by the name observations read the command by:
    ``params={"command_name": "velocity"}`` reads ``commands["velocity"]``. An mjlab
    command cfg passed there is adapted to one through its [CommandBinding][].
    """

    term_name: str
    """The browser class that runs the term: ``UiCommand`` for [ui_command][],
    ``OnnxCommand`` for a traced binding, ``TrackingCommand``, or the class a binding's
    ``ts_src`` exports."""

    params: dict[str, Any] = field(default_factory=dict)
    """Parameters that class reads, written into the term's manifest entry."""

    ui: CommandUiConfig | None = None
    """The term's control panel, as [ui_command][] builds it. A traced term's panel
    comes from its [CommandBinding][] instead."""

    pending_trace: PendingCommandTrace | None = None
    """The trace still owed when the term is a traced mjlab command:
    [SceneHandle.add_policy][] sets it, and the build traces the term into its graph and
    entry."""

    pending_reset_trace: PendingResetTrace | None = None
    """The trace still owed for a native term's reset-time body (a binding's
    ``reset_trace``): [SceneHandle.add_policy][] sets it, and the build traces it into
    the term's entry."""

    def to_dict(self) -> dict[str, Any]:
        if self.pending_trace is not None or self.pending_reset_trace is not None:
            raise TypeError(
                f"CommandTermConfig({self.term_name!r}) is pending ONNX trace. "
                "Use mjswan.build.mdp.serialize_command(name, cfg, env, out_dir) "
                "instead of to_dict() directly (the Builder does this automatically)."
            )
        data = {"name": self.term_name, **self.params}
        if self.ui is not None:
            data["ui"] = self.ui.to_dict()
        return data


@dataclass(frozen=True)
class PendingResetTrace:
    """A reset-time graph a *native* command term applies.

    A native command can still have randomization that is term math rather than a data
    lookup (``MotionCommand``'s reference-state jitter, say), which traces exactly like
    a reset Event while the class itself stays native.
    """

    func: Callable[..., None]
    """Event-shaped body, ``func(env, env_ids, **params)``, ending in ``write_*_to_sim``."""

    params: dict[str, Any]
    """Resolved params for *func* (``SceneEntityCfg``s included)."""


@dataclass(frozen=True)
class CommandBinding:
    """How an mjlab command cfg class becomes a browser command term.

    [register_command][] files a binding under the cfg class's name. It takes one of two
    shapes:

    - **Traced**: set ``state_fields`` and ``command_field``. The build constructs the
      term, traces it to ONNX with its hidden state as explicit graph inputs and
      outputs, and the browser's shared ``OnnxCommand`` runs the graph.
      ``trace_override``, ``ui`` and ``viz`` adjust it.
    - **Native**: set ``ts_name`` and ``serializer``. A TypeScript class runs the term
      from the params ``serializer`` builds: one the engine ships (``TrackingCommand``),
      or one of your own in ``ts_src`` for logic ONNX cannot express. ``reset_trace``
      can still trace its reset-time randomization: the class stays native, its
      randomization does not.
    """

    ts_name: str = ""
    """Native: the TypeScript class that runs the term, ``TrackingCommand`` or the class
    ``ts_src`` exports."""

    serializer: Callable[[Any], Mapping[str, Any]] | None = None
    """Native: maps the mjlab cfg to the params the class reads."""

    ts_src: str | None = None
    """Native: absolute path of a ``.ts`` file exporting the class ``ts_name`` names.
    The build bundles it into the app's plugin module, and ``manifest.json`` then reads
    ``uses_custom_js: true``."""

    state_fields: list[str] | None = None
    """Traced: attributes of the built term that make up its hidden state, carried from
    one step to the next as graph inputs and outputs."""

    command_field: str | None = None
    """Traced: the one of ``state_fields`` holding the command, the value observations
    read."""

    trace_override: Callable[[Any], None] | None = None
    """Traced: called with the built term before it is traced, to rebind a method the
    tracer cannot follow; see
    [A term cannot be traced](../guides/how-it-works.md#a-term-cannot-be-traced)."""

    ui: dict[str, Any] | Callable[[Any], dict[str, Any]] | None = None
    """Traced: the control panel as a dict in the shape [CommandUiConfig][] serializes
    to (``{"inputs": [...]}``), or a function of the mjlab cfg returning one. While a
    checkbox named ``enabled`` is checked, the sliders replace the command's leading
    components in order, and a button named ``zero`` zeroes them. Unset, the build
    records the term's own ``create_gui``, as mjlab's play viewer draws it."""

    viz: list[dict[str, Any]] | Callable[[Any], list[dict[str, Any]]] | None = None
    """Traced: debug drawings, as the primitives ``core/command/debugViz.ts`` reads, or
    a function of the mjlab cfg returning them. Unset, a cfg with ``debug_vis=True``
    draws nothing, and the build warns."""

    reset_trace: (
        Callable[[Any], tuple[Callable[..., None], dict[str, Any]] | None] | None
    ) = None
    """Native: a function of the mjlab cfg returning ``(func, params)``, one reset-time
    body to trace as a reset event is, or ``None`` when that cfg randomizes nothing.
    ``func`` takes ``(env, env_ids, **params)`` and ends in a ``write_*_to_sim``."""

    @property
    def is_onnx_traced(self) -> bool:
        """Whether the binding is traced.

        True when ``state_fields`` and ``command_field`` are both set.
        """
        return self.state_fields is not None and self.command_field is not None


_custom_registry: Registry[CommandBinding] = Registry(
    "register_command", "by a command config's class name"
)


def register_command(mjlab_name: str, spec: CommandBinding) -> None:
    """Register a binding from an mjlab command cfg class to a browser command term.

    [SceneHandle.add_policy][] looks each mjlab command cfg in a policy's ``commands``
    up here by its class name, so register before calling it, and adapts the cfg
    through the binding it finds. An mjlab cfg whose class has none is skipped with a
    ``RuntimeWarning``. Registering a name again replaces its binding, a built-in one
    included.

    mjswan binds two of mjlab's command classes itself: ``UniformVelocityCommandCfg``,
    traced from its own body and drawn with mjlab's arrows, and ``MotionCommandCfg``,
    native, with its reset jitter traced. The ``MotionCommandCfg`` binding needs mjlab's
    ``motion_file``, ``anchor_body_name`` and ``body_names``, so another class of that
    name (MyoSuite's) makes [SceneHandle.add_policy][] raise ``TypeError`` until it is
    registered with a binding of its own. A class only one task uses is that task's to
    register: ``examples/demo/main.py`` registers ``LiftingCommandCfg`` with a
    ``trace_override`` and a ``viz``.

    Args:
        mjlab_name: The cfg class's name, typically mjlab's (``"LiftingCommandCfg"``). A
            class of that name binds wherever it is defined, mjlab's or not.
        spec: How the browser runs the term.
    """

    _custom_registry[mjlab_name] = spec


__all__ = [
    "Button",
    "ButtonConfig",
    "Checkbox",
    "CheckboxConfig",
    "CommandBinding",
    "CommandInput",
    "CommandTermConfig",
    "CommandType",
    "CommandUiConfig",
    "PendingCommandTrace",
    "PendingResetTrace",
    "Slider",
    "SliderConfig",
    "_custom_registry",
    "register_command",
]
