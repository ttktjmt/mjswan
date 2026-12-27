"""An observation term's delay, as the build writes it.

Layer: L1 (config serialization only, no env, no trace).

mjlab delays a term wherever ``delay_max_lag`` is above 0, playing a policy as in
training: ``enable_corruption`` only strips the noise. A delay the build drops feeds a
policy trained on late frames the current one, at the same width. The browser's half is
in ``core/observation/__tests__/observationDelay.test.ts``.
"""

from __future__ import annotations

from typing import Any

import pytest

# `mjswan.compile` imports torch, so the package import below waits for the skip.
torch = pytest.importorskip("torch")

from mjswan.build.mdp.observation import (  # noqa: E402
    _apply_observation_pipeline,
    _group_is_fusable,
)
from mjswan.envs.mdp.observations import ObservationBinding  # noqa: E402
from mjswan.managers.observation_manager import (  # noqa: E402
    ObservationGroupCfg,
    ObservationTermCfg,
)

DELAY: dict[str, Any] = {
    "delay_max_lag": 1,
    "delay_hold_prob": 0.9,
    "delay_update_period": 10,
}
WRITTEN = {
    "min_lag": 0,
    "max_lag": 1,
    "hold_prob": 0.9,
    "update_period": 10,
    "per_env_phase": True,
}


def _term(**kwargs) -> ObservationTermCfg:
    return ObservationTermCfg(func=lambda env: torch.zeros(1, 3), **kwargs)


def _entry(term_cfg: ObservationTermCfg) -> dict:
    return _apply_observation_pipeline({"name": "x"}, term_cfg, None)


def test_a_delay_ships_with_every_field_the_browser_reads():
    assert _entry(_term(**DELAY))["delay"] == WRITTEN


def test_a_max_lag_of_zero_ships_no_delay():
    """mjlab builds no delay buffer for it, whatever the other fields say."""
    assert "delay" not in _entry(_term(delay_hold_prob=0.5, delay_update_period=3))


def test_a_typescript_term_ships_its_delay():
    binding = ObservationBinding(ts_name="Mine", ts_src="mine.ts")
    entry = ObservationTermCfg(func=binding, **DELAY).to_dict()
    assert entry["delay"] == WRITTEN


def test_a_group_with_a_delayed_term_does_not_fuse():
    plain = ObservationGroupCfg(terms={"a": _term(), "b": _term()})
    delayed = ObservationGroupCfg(terms={"a": _term(), "b": _term(**DELAY)})
    assert _group_is_fusable(plain)
    assert not _group_is_fusable(delayed)


def test_mjlabs_delay_reaches_the_entry_of_a_group_played_without_corruption():
    mjlab = pytest.importorskip("mjlab.managers.observation_manager")
    from mjswan.mjlab.observation import adapt_observations

    def func(env):
        return torch.zeros(1, 3)

    group = mjlab.ObservationGroupCfg(
        terms={
            "late": mjlab.ObservationTermCfg(func=func, **DELAY),
            "now": mjlab.ObservationTermCfg(func=func),
        },
        enable_corruption=False,
    )
    adapted = adapt_observations({"actor": group})
    assert adapted is not None
    terms = adapted["actor"].terms
    assert _entry(terms["late"])["delay"] == WRITTEN
    assert "delay" not in _entry(terms["now"])
