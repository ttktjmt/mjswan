"""Observation manager configuration for mjswan.

Provides ``ObservationTermCfg`` and ``ObservationGroupCfg`` with an API
compatible with ``mjlab.managers.observation_manager``.  mjswan only
runs inference in the browser, so training-only fields (noise,
nan_policy, ...) are accepted for API compatibility but silently ignored
at build time.

Example (identical to mjlab)::

    from mjlab.envs.mdp import observations as obs_fns
    from mjlab.managers.scene_entity_cfg import SceneEntityCfg
    from mjswan.managers.observation_manager import (
        ObservationGroupCfg,
        ObservationTermCfg,
    )

    observations = {
        "policy": ObservationGroupCfg(
            terms={
                "base_lin_vel": ObservationTermCfg(func=obs_fns.base_lin_vel),
                "base_ang_vel": ObservationTermCfg(func=obs_fns.base_ang_vel),
                "projected_gravity": ObservationTermCfg(
                    func=obs_fns.projected_gravity
                ),
                "joint_pos": ObservationTermCfg(
                    func=obs_fns.joint_pos_rel, scale=0.5
                ),
                "joint_vel": ObservationTermCfg(func=obs_fns.joint_vel_rel),
                "last_action": ObservationTermCfg(func=obs_fns.last_action),
            },
            enable_corruption=True,
        ),
    }
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..envs.mdp.observations import ObservationBinding


def observation_delay(term: ObservationTermCfg) -> dict[str, Any] | None:
    """*term*'s delay as the document holds it, or ``None`` where mjlab builds none.

    ``delay_per_env`` is left out: the browser runs one env.
    """
    if term.delay_max_lag <= 0:
        return None
    return {
        "min_lag": term.delay_min_lag,
        "max_lag": term.delay_max_lag,
        "hold_prob": term.delay_hold_prob,
        "update_period": term.delay_update_period,
        "per_env_phase": term.delay_per_env_phase,
    }


@dataclass
class ObservationTermCfg:
    """Configuration for a single observation term.

    Mirrors ``mjlab.managers.observation_manager.ObservationTermCfg`` and is
    API-compatible with it, so an mjlab config assigns straight across. mjlab runs a
    term as compute, noise, clip, scale, delay, history; the browser runs compute
    (``func``, traced to ONNX unless it is an [ObservationBinding][]), clip, scale,
    delay and history, and ignores noise.

    Examples:
        ```python
        from mjswan.managers.observation_manager import ObservationTermCfg
        ```
    """

    func: ObservationBinding | Callable[..., Any]
    """The term body: any traceable ``func(env, **params) -> Tensor``, mjlab's own
    included, or an [ObservationBinding][] naming a hand-written TS class."""

    params: dict[str, Any] = field(default_factory=dict)
    """Keyword arguments for ``func``, forwarded at trace time: ``SceneEntityCfg``
    patterns resolve against the scene to static indices baked into the graph. A
    binding's TS class gets them instead, merged over its ``defaults``."""

    scale: tuple[float, ...] | float | None = None
    """Scaling factor(s) applied element-wise to the observation output, after
    ``clip``."""

    clip: tuple[float, float] | None = None
    """``(min, max)`` range the output is clipped to before ``scale``, matching mjlab's
    order."""

    history_length: int = 0
    """Past frames to stack, oldest first (``[x_{t-n+1} … x_t]``), as mjlab's history
    buffer flattens them. ``0`` means the current frame only."""

    history_steps: tuple[int, ...] | None = None
    """Look-back offsets to stack, in the order the policy reads them, instead of a
    count. Says two things a count cannot: a *sparse* window (``(16, 8, 4, 2, 1, 0)``
    reaches 17 frames back at a width of 6, where ``history_length`` would give 17) and
    a different *order*, ``(0, 1, 2, 3)`` being ``history_length=4`` reversed. Takes
    precedence over ``history_length`` when both are set."""

    history_interleaved: bool = False
    """Isaac-style element-major layout: ``[a0_{t-n+1}, …, a0_t, a1_…]`` instead of
    frame-major ``[x_{t-n+1}, …, x_t]``. Only meaningful alongside history."""

    flatten_history_dim: bool = True
    """Whether to flatten history into the feature dimension. Accepted for mjlab
    compatibility and ignored: mjswan always flattens."""

    noise: Any = None
    """mjlab's noise config. Accepted for mjlab compatibility and ignored: the browser
    adds no observation noise."""

    delay_min_lag: int = 0
    """Fewest control steps the policy reads the term late. mjlab delays a term when it
    plays a policy as it does in training, and so does the browser."""

    delay_max_lag: int = 0
    """Most control steps the policy reads the term late. ``0`` is no delay, whatever the
    other ``delay_*`` fields say."""

    delay_per_env: bool = True
    """Whether each env samples its own lag in mjlab. Ignored: the browser runs one env."""

    delay_hold_prob: float = 0.0
    """Probability of keeping the lag where it would be drawn again."""

    delay_update_period: int = 0
    """Control steps between draws of the lag. ``0`` draws it every step."""

    delay_per_env_phase: bool = True
    """Whether the draws start at a random phase of ``delay_update_period``, drawn at each
    reset."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize an ``ObservationBinding`` term.

        A plain-callable term needs a live env this method has no access to; the Builder
        calls ``mjswan.build.mdp.serialize_observation_group`` for those.
        """
        if isinstance(self.func, ObservationBinding):
            return self._to_dict_legacy()
        raise TypeError(
            f"ObservationTermCfg.to_dict() cannot serialize a plain callable "
            f"func ({self.func!r}): it must be traced to ONNX against a live "
            f"env. Use mjswan.build.mdp.serialize_observation_group(group, "
            f"env, out_dir) instead (the Builder does this automatically)."
        )

    def _to_dict_legacy(self) -> dict[str, Any]:
        func: ObservationBinding = self.func  # type: ignore[assignment]
        entry: dict[str, Any] = {"name": func.ts_name}
        merged: dict[str, Any] = {**func.defaults, **self.params}
        if self.scale is not None:
            merged["scale"] = (
                list(self.scale) if isinstance(self.scale, tuple) else self.scale
            )
        if self.clip is not None:
            merged["clip"] = list(self.clip)
        if self.history_length > 0:
            merged["history_steps"] = self.history_length
        delay = observation_delay(self)
        if delay is not None:
            merged["delay"] = delay
        entry.update(merged)
        return entry


@dataclass
class ObservationGroupCfg:
    """Configuration for an observation group.

    Mirrors ``mjlab.managers.observation_manager.ObservationGroupCfg`` and is
    API-compatible with it, so an mjlab config assigns straight across. A group bundles
    terms into the one vector the policy reads.

    An mjlab config, or a task's subclass of one, is adapted field by field. Fields that
    only affect training are ignored. Any other field mjswan does not carry is refused
    with a ``ValueError`` when it holds a non-default value, since dropping it could
    reorder the observation the policy reads: a subclass's own field (PAC-MAN's
    ``history_ordering="time"``), ``flatten_history_dim=False`` with history, or a
    ``concatenate_dim`` other than the feature axis.

    Examples:
        ```python
        from mjlab.envs.mdp import observations as obs_fns
        from mjswan.managers.observation_manager import (
            ObservationGroupCfg,
            ObservationTermCfg,
        )

        actor = ObservationGroupCfg(
            terms={
                "base_ang_vel": ObservationTermCfg(func=obs_fns.base_ang_vel),
                "joint_vel": ObservationTermCfg(func=obs_fns.joint_vel_rel, scale=0.05),
            },
        )
        ```
    """

    terms: dict[str, ObservationTermCfg] = field(default_factory=dict)
    """Named observation terms, whose outputs the browser concatenates in the order the
    dict holds them."""

    concatenate_terms: bool = True
    """Accepted for mjlab compatibility; mjswan always concatenates."""

    enable_corruption: bool = False
    """Accepted for mjlab compatibility and ignored, as there is no training in the
    browser."""

    history_length: int | None = None
    """Group-level history override. If not None, replaces every term's own
    ``history_length`` (``0`` included, which switches history off for the group, as in
    mjlab); a term's ``history_steps`` still wins."""

    flatten_history_dim: bool = True
    """Accepted for mjlab compatibility; mjswan always flattens."""

    def to_list(self) -> list[dict[str, Any]]:
        """Serialize a group whose terms are all [ObservationBinding][] ones.

        A positive group-level ``history_length`` overrides each term's own. A group
        with a traced term is serialized by the build instead.

        Returns:
            One JSON-compatible entry per term, in ``terms`` order.

        Raises:
            TypeError: A term's ``func`` is a plain callable, which only the build can
                trace.
        """
        result = []
        for term_cfg in self.terms.values():
            d = term_cfg.to_dict()
            # Group-level history overrides term-level
            if self.history_length is not None and self.history_length > 0:
                d["history_steps"] = self.history_length
            result.append(d)
        return result


__all__ = ["ObservationTermCfg", "ObservationGroupCfg"]
