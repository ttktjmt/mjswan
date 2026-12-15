"""Custom observation registry.

mjswan reimplements none of mjlab's observation functions: a task's real function
object is traced to ONNX at build time. This module carries what replaces one that
will not trace as written: a trace-friendly callable, or the ``ObservationBinding``
escape hatch for a term that cannot be traced at all.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ...managers.registry import Registry


@dataclass(frozen=True)
class ObservationBinding:
    """A hand-written TS observation class, bound to an mjlab observation name.

    The escape hatch for a term ONNX tracing cannot express at all, registered with
    [register_observation][] or given as an [ObservationTermCfg][]'s ``func``.
    """

    ts_name: str
    """Class the ``.ts`` file exports, and the name the browser's ``Observations``
    registry resolves."""

    defaults: dict = field(default_factory=dict)
    """Default parameters for the term's JSON config entry; the term's own ``params``
    override them."""

    ts_src: str | None = None
    """Absolute path to the ``.ts`` file exporting ``ts_name``, which the builder
    injects into the browser bundle. Required: mjswan ships no built-in TS classes to
    fall back on, so a binding without it fails the build."""


_custom_registry: Registry[ObservationBinding | Callable[..., Any]] = Registry(
    "register_observation", "by an observation term's function name, else its own"
)
"""Maps an mjlab observation function name to its override.

Populated via [register_observation][]; consulted by the mjlab adapter when
the config's own ``func`` needs replacing."""


def register_observation(
    mjlab_name: str, sentinel: ObservationBinding | Callable[..., Any]
) -> None:
    """Override how one mjlab observation function is exported.

    Every observation term is normally traced to ONNX from its own Python function, so
    nothing needs registering to work. This overrides what one mjlab name resolves to,
    where tracing the term as authored will not do, with one of two things:

    - A trace-friendly replacement callable: a ``func(env, **params) -> Tensor`` with
      the original's signature, written so ``torch.onnx.export`` can follow it. Reach
      for it when the task's own function is correct but not exportable as written
      (tensor-method RNG, data-dependent control flow).
    - An [ObservationBinding][] naming a hand-written TS class, for a term ONNX tracing
      cannot express at all.

    A term that fails to trace and has neither fails the build, with a message naming
    both. It is never dropped silently: a missing observation shortens the vector the
    policy was trained on. See
    [How the Build Works](../guides/how-it-works.md#a-term-cannot-be-traced).

    Call it before adding the policy whose MDP holds the term
    ([SceneHandle.add_policy][], or [Builder.from_mjlab][], which adds its own): that
    is when mjlab terms are adapted and the name is looked up. A later call replaces an
    earlier one.

    Args:
        mjlab_name: The mjlab observation function's name (e.g. ``"height_scan"``), or
            the term's key in its group, which also names a closure.
        sentinel: The replacement callable, or an [ObservationBinding][] with
            ``ts_src`` set.

    Examples:
        ```python
        register_observation(
            "my_custom_obs",
            ObservationBinding(ts_name="MyCustomObs", ts_src="/path/to/MyCustomObs.ts"),
        )
        ```
    """
    _custom_registry[mjlab_name] = sentinel


__all__ = [
    "ObservationBinding",
    "register_observation",
    "_custom_registry",
]
