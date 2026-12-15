"""Custom termination registry.

mjswan reimplements none of mjlab's termination functions: a task's real function
object is traced to ONNX at build time. This module carries what replaces one that
will not trace as written: a trace-friendly callable, or the ``TerminationBinding``
escape hatch for a term that cannot be traced at all.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ...managers.registry import Registry


@dataclass(frozen=True)
class TerminationBinding:
    """A hand-written TS termination class, bound to an mjlab termination name.

    The escape hatch for a term ONNX tracing cannot express at all, registered with
    [register_termination][] or given as a [TerminationTermCfg][]'s ``func``.
    """

    ts_name: str
    """Class the ``.ts`` file exports, and the name the browser's ``Terminations``
    registry resolves."""

    defaults: dict = field(default_factory=dict)
    """Default parameters for the term's JSON config entry; the term's own ``params``
    override them."""

    ts_src: str | None = None
    """Absolute path to the ``.ts`` file exporting ``ts_name``, which the builder
    injects into the browser bundle. Required: mjswan ships no built-in TS classes to
    fall back on, so a binding without it fails the build."""


_custom_registry: Registry[TerminationBinding | Callable[..., Any]] = Registry(
    "register_termination", "by a termination term's function name, else its own"
)
"""Maps an mjlab termination function name to its override.

Populated via [register_termination][]; consulted by the mjlab adapter when
the config's own ``func`` needs replacing."""


def register_termination(
    mjlab_name: str, sentinel: TerminationBinding | Callable[..., Any]
) -> None:
    """Override how one mjlab termination function is exported.

    Every termination term is normally traced to ONNX from its own Python function, so
    nothing needs registering to work. This overrides what one mjlab name resolves to,
    where tracing the term as authored will not do, with one of two things:

    - A trace-friendly replacement callable: a ``func(env, **params) -> Tensor`` with
      the original's signature, written so ``torch.onnx.export`` can follow it.
    - A [TerminationBinding][] naming a hand-written TS class, for a term ONNX tracing
      cannot express at all; the builder injects its ``ts_src`` into the browser
      bundle.

    A termination that fails to trace and has neither fails the build. It is never
    dropped silently: a missing termination leaves the browser without a reset
    condition the task is configured to have. See
    [How the Build Works](../guides/how-it-works.md#a-term-cannot-be-traced).

    Call it before adding the policy whose MDP holds the term
    ([SceneHandle.add_policy][], or [Builder.from_mjlab][], which adds its own): that
    is when mjlab terms are adapted and the name is looked up. A later call replaces an
    earlier one.

    Args:
        mjlab_name: The mjlab termination function's name (e.g. ``"illegal_contact"``),
            or the term's key in the terminations dict, which also names a closure.
        sentinel: The replacement callable, or a [TerminationBinding][] with
            ``ts_src`` set.
    """
    _custom_registry[mjlab_name] = sentinel


__all__ = [
    "TerminationBinding",
    "register_termination",
    "_custom_registry",
]
