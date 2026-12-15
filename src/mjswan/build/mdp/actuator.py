"""Actuators: each traced torque law's graph, and the MDP entry's ``actuators`` block.

See ``context/tracing.md``.
"""

from __future__ import annotations

import re
import reprlib
import warnings
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any

from ...managers.action_manager import _actuator_registry
from . import graph
from .provenance import graph_meta, term_provenance

#: Action kinds whose apply runs no PD on the term's gains, law or none.
_NO_PD_KINDS = frozenset({"torque", "muscle_activation"})


def _scene_joint(
    joint: str, entity_name: str, scene_joints: AbstractSet[str], what: str
) -> str:
    """*joint*, as the trace env's model names it, as the scene's model names it: the
    same, or without the entity's prefix where the trace env attached the scene's model
    under the entity's name, as ``build_single_entity_trace_env`` does."""
    if joint in scene_joints:
        return joint
    prefix = f"{entity_name}/"
    if joint.startswith(prefix) and joint[len(prefix) :] in scene_joints:
        return joint[len(prefix) :]
    raise ValueError(
        f"{what} drives the trace env's joint {joint!r}, which the scene's model, where "
        "the browser looks it up, does not have. Build the trace env from the scene's "
        "own model."
    )


def serialize_actuators(
    actuators: Sequence[tuple[str, Any]],
    scene_joints: AbstractSet[str],
    *,
    env: Any,
    out_dir: Path,
    scope: str | None = None,
) -> dict[str, Any]:
    """The MDP entry's ``actuators`` block.

    Each ``(entity name, cfg)`` is built on *env*, its law (a registered one before its
    own ``compute``) traced and written under *scope*, and keyed by its class name and
    place in *actuators*. The entry lists the joints the graph's columns follow, named
    as the scene's model, whose joint names are *scene_joints*, names them, and the
    state the graph carries between calls, if any.
    """
    from ...compile.actuator import trace_actuator
    from ...mjlab.actuator import build_actuator

    entries: dict[str, Any] = {}
    for index, (entity_name, cfg) in enumerate(actuators):
        actuator, joints = build_actuator(env, entity_name, cfg)
        cls_name = type(actuator).__name__
        law = _actuator_registry.lookup(type(cfg).__name__)
        func = law or type(actuator)
        name = f"{cls_name}_{index}"
        what = (
            f"Actuator {cls_name} on {entity_name!r} "
            f"{reprlib.repr(tuple(cfg.target_names_expr))}"
        )
        joints = [_scene_joint(j, entity_name, scene_joints, what) for j in joints]
        export = trace_actuator(
            actuator,
            len(joints),
            what=what,
            compute=law,
            num_envs=getattr(env, "num_envs", 1),
        )
        ref = graph.onnx_ref("actuator", name, scope)
        graph.write_onnx(
            out_dir, ref, export.onnx_bytes, meta=graph_meta("actuator", name, func)
        )
        entries[name] = {
            "joints": joints,
            "onnx": ref,
            **(
                {"state_fields": list(export.state_fields)}
                if export.state_fields
                else {}
            ),
            **term_provenance(func),
        }
    return entries


def _matches(pattern: str, name: str) -> bool:
    """*name* against an ``actuator_names`` pattern, anchored as the browser's are."""
    try:
        return re.fullmatch(pattern, name) is not None
    except re.error:
        return pattern == name


def warn_ignored_gains(
    actions: Mapping[str, Any], actuators: Mapping[str, Any]
) -> None:
    """Warn for each action entry whose ``stiffness`` or ``damping`` falls on joints a
    traced law in *actuators* drives: the browser runs the law there, not the term's PD.
    """
    driven = [joint for entry in actuators.values() for joint in entry["joints"]]
    for term_name, entry in actions.items():
        if not isinstance(entry, Mapping) or entry.get("type") in _NO_PD_KINDS:
            continue
        patterns = entry.get("actuator_names")
        if patterns is None:
            patterns = (".*",)
        covered = [j for j in driven if any(_matches(p, j) for p in patterns)]
        ignored: dict[str, list[str]] = {}
        for field in ("stiffness", "damping"):
            value = entry.get(field)
            if value is None:
                continue
            on = (
                [j for j in covered if j in value]
                if isinstance(value, Mapping)
                else covered
            )
            if on:
                ignored[field] = on
        if not ignored:
            continue
        joints = list(dict.fromkeys(j for on in ignored.values() for j in on))
        warnings.warn(
            f"Action term {term_name!r} sets {' and '.join(ignored)} on "
            f"{reprlib.repr(joints)}, which traced actuator laws drive: the browser runs "
            "each actuator's own law there and ignores the term's gains. Drop them, or "
            "trace the law you want with mjswan.register_actuator.",
            category=RuntimeWarning,
            stacklevel=2,
        )


__all__ = ["serialize_actuators", "warn_ignored_gains"]
