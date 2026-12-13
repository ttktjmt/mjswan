"""The base ``ActionTermCfg``, mirroring ``mjlab.managers.action_manager``.

The concrete action-term configs in ``mjswan.envs.mdp.actions`` derive from it, as
mjlab's do. Example::

    from mjswan.envs.mdp.actions import JointPositionActionCfg

    actions = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            scale=0.5,
            use_default_offset=True,
        ),
    }

See ``context/tracing.md``.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Callable, Literal

from .registry import Registry


@dataclass(kw_only=True)
class ActionTermCfg(abc.ABC):
    """Base configuration for an action term.

    Mirrors ``mjlab.managers.action_manager.ActionTermCfg``. The concrete classes in
    ``mjswan.envs.mdp.actions`` mirror ``mjlab.envs.mdp.actions``, so an mjlab import
    translates directly. As in mjlab, a term processes the policy's action into a
    target once per control step and applies the target to the actuators once per
    physics substep. The browser runs both halves of mjlab's own classes natively. A
    task's own class is traced instead: its ``process_actions`` and ``reset`` become
    graphs, and its apply is the native one an [ActionBinding][] names.

    The classes, and how the browser runs them:

    - [JointPositionActionCfg][] and [JointEffortActionCfg][]: natively.
    - ``RelativeJointPositionActionCfg``: natively; the target is the measured joint
      position plus the scaled action, with no offset. Adds ``stiffness`` and
      ``damping``.
    - ``JointVelocityActionCfg``: natively. Adds ``use_default_offset`` and
      ``damping``, which acts on motor actuators only.
    - ``MuscleActivationActionCfg``: natively, on MuJoCo muscle actuators. Adds
      ``action_mode`` and its legacy spelling ``normalize``.
    - ``ReferenceJointPositionActionCfg``: natively, for a tracking task's class of that
      name; the target is the tracking command's reference pose plus the scaled action.
      Adds ``command_name``, ``stiffness`` and ``damping``.
    - ``CommandJointPositionActionCfg``: mjswan's own, joint targets from a command
      rather than the policy. Adds ``command_name``, ``stiffness`` and ``damping``; see
      [Joints a command drives](../guides/policy-config.md#joints-a-command-drives).
    - ``TendonLengthActionCfg``, ``TendonVelocityActionCfg``,
      ``TendonEffortActionCfg`` and ``SiteEffortActionCfg``: not at all. They are
      exported so an mjlab config imports cleanly, and raise ``NotImplementedError`` at
      build time, not at import time.

    Every concrete class adds ``actuator_names``, ``scale``, ``offset``,
    ``preserve_order`` and ``delay`` to this class's fields, documented on
    [JointPositionActionCfg][]; see also [Actions](../guides/policy-config.md#actions).

    Examples:
        ```python
        from mjswan.envs.mdp.actions import JointPositionActionCfg
        ```
    """

    entity_name: str = "robot"
    """The entity, in the scene's mjlab env config, whose joints the term drives. An
    mjlab term's ``actuator_names`` are prefixed with it to match the scene's namespaced
    joint names, and the build reads that entity's config for the actuator laws, command
    delays and default joint velocities of the term's joints. mjswan's own classes use
    their patterns as written."""

    clip: dict[str, tuple] | None = None
    """Per-target ``(min, max)`` bounds, applied after scale/offset.

    Keys are joint-name patterns, resolved with ``re.fullmatch`` as mjlab does; a
    target no pattern matches is unbounded. As in mjlab's ``BaseActionCfg.clip``, the
    clamp hits ``raw * scale + offset``, before any encoder-bias subtraction."""

    unsupported_reason: str | None = None
    """If set, raises ``NotImplementedError`` at build time."""

    def _add_clip(self, entry: dict[str, Any]) -> None:
        """Attach ``clip`` to a serialized entry, if this term declares any.

        Emitted as patterns and resolved browser-side with mjlab's fullmatch, unlike
        ``stiffness``/``damping``, which are mjswan's own and keyed by exact joint name.
        """
        if self.clip is not None:
            entry["clip"] = {k: list(v) for k, v in self.clip.items()}

    @abc.abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict for the TS runtime."""
        raise NotImplementedError


#: What a traced term's ``apply_actions`` does each substep, as the browser runs it.
ApplyKind = Literal[
    "joint_position", "joint_position_relative", "joint_velocity", "torque"
]


@dataclass(frozen=True)
class ActionBinding:
    """How the browser runs a task's own mjlab action class.

    The build traces a task's own action class mjswan has no class of its own for: its
    ``process_actions`` and ``reset`` become graphs. Its ``apply_actions`` runs every
    physics substep, so the browser runs it natively, and a class that overrides it
    needs a binding naming what it does. One that inherits mjlab's
    ``JointPositionAction`` (or the relative, velocity or effort one) gets that base's
    apply without a binding.

    ``hold_s`` and ``interpolate`` may each be a value or a ``(mjlab_cfg) -> value``
    callable, to read the task's own field, and act on a position target only. Register
    one with [register_action][]; see
    [Task-defined action terms](../guides/policy-config.md#task-defined-action-terms).
    """

    apply: ApplyKind | None = None
    """A position target, mjlab's relative one, a velocity target or a torque; ``None``
    infers it from the class's mjlab base."""

    hold_s: float | Callable[[Any], float | None] | None = None
    """Seconds from an episode's start during which each target is the joint's
    measured position, as a held get-up action does."""

    interpolate: bool | Callable[[Any], bool] = False
    """Ramp each target across the substeps, from the processed action before this
    control step to the new one, landing on it at the last substep."""

    trace_override: Callable[[Any], None] | None = None
    """Mutates the freshly built term before it is traced, e.g. to rebind a body the
    tracer cannot follow."""


_action_registry: Registry[ActionBinding] = Registry(
    "register_action", "by an action config's class name"
)


def register_action(mjlab_name: str, binding: ActionBinding) -> None:
    """Bind a task's action cfg class, by its name, to how the browser runs it.

    The build looks the binding up, so this may come before or after
    [SceneHandle.add_policy][]; a later call replaces an earlier one. See
    [Task-defined action terms](../guides/policy-config.md#task-defined-action-terms).

    Args:
        mjlab_name: The class name of the task's action cfg, e.g.
            ``"HeldJointPositionActionCfg"``.
        binding: What the class's ``apply_actions`` does, as the browser runs it.

    Examples:
        ```python
        # A term that holds each joint where the reset left it.
        mjswan.register_action(
            "HeldJointPositionActionCfg",
            ActionBinding(hold_s=lambda cfg: cfg.hold_duration_s),
        )
        ```
    """
    _action_registry[mjlab_name] = binding


#: ``(actuator, cmd) -> torque``, over mjlab's built actuator and its ``ActuatorCmd``.
ActuatorLaw = Callable[[Any, Any], Any]

_actuator_registry: Registry[ActuatorLaw] = Registry(
    "register_actuator", "by an actuator config's class name"
)


def register_actuator(mjlab_name: str, compute: ActuatorLaw) -> None:
    """Trace a given law in place of an mjlab actuator class's own ``compute``.

    Every actuator whose config class is named ``mjlab_name`` has ``compute`` traced
    instead of its own: for a law the build refuses, or for the law a policy was trained
    with where the pinned mjlab runs another. The build looks it up, so this may come
    before or after [SceneHandle.add_policy][]; a later call replaces an earlier one.
    See [Actuators](../guides/policy-config.md#actuators).

    Args:
        mjlab_name: The actuator config's class name, e.g. ``"UnitreeActuatorCfg"``.
        compute: ``compute(actuator, cmd)`` gets the built actuator and mjlab's
            ``ActuatorCmd`` and returns the torque, in elementwise, stateless tensor
            operations the browser can run.

    Examples:
        ```python
        # WBC-Mjlab's G1 policies were trained on mjlab 1.4.0, whose ideal PD clipped
        # through the actuator's torque-speed envelope.
        def unitree_with_envelope(actuator, cmd):
            torque = actuator.stiffness * (cmd.position_target - cmd.pos)
            torque += actuator.damping * (cmd.velocity_target - cmd.vel)
            torque = clip_unitree_effort(
                torque + cmd.effort_target, cmd.vel, actuator._envelope
            )
            stick = torch.tanh(cmd.vel / actuator._activation_vel)
            friction = actuator._friction_static * stick
            return torque - friction - actuator._friction_dynamic * cmd.vel

        mjswan.register_actuator("UnitreeActuatorCfg", unitree_with_envelope)
        ```
    """
    _actuator_registry[mjlab_name] = compute


__all__ = [
    "ActionBinding",
    "ActionTermCfg",
    "ActuatorLaw",
    "ApplyKind",
    "register_action",
    "register_actuator",
]
