"""Dump the observation-delay parity fixture from mjlab's own ``DelayBuffer``.

The browser's ``DelayedObservation`` reimplements that buffer and its lag schedule. A
wrong schedule serves plausible frames at the right width, so it is checked against
mjlab's, driven one env at a time as ``ObservationManager.compute_group`` drives it.

Regenerate with::

    MUJOCO_GL=disable .venv/bin/python tests/dump_observation_delay_fixture.py

Frame *i* of a case holds the number *i*. Each step lists the frame served and mjlab's
draws in call order, each as the uniform the browser's PRNG would have to return for
that draw: its stream differs from torch's, so the test hands it these.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from mjlab.utils.buffers import delay_buffer

OUT = (
    Path(__file__).resolve().parents[1]
    / "src/mjswan/template/src/core/observation/__tests__/fixtures/observationDelay.json"
)

# Name: (delay, seed, steps of each episode). A reset comes before each episode.
CASES: dict[str, tuple[dict[str, Any], int, list[int]]] = {
    "a lag drawn every step": (
        {"min_lag": 0, "max_lag": 3, "hold_prob": 0.0, "update_period": 0},
        1,
        [14, 8],
    ),
    "a constant lag": (
        {"min_lag": 2, "max_lag": 2, "hold_prob": 0.0, "update_period": 0},
        2,
        [6, 6],
    ),
    "a lag drawn every third step from a random phase, half the draws held": (
        {"min_lag": 1, "max_lag": 4, "hold_prob": 0.5, "update_period": 3},
        3,
        [30, 20],
    ),
    "a schedule with no phase": (
        {
            "min_lag": 0,
            "max_lag": 4,
            "hold_prob": 0.25,
            "update_period": 5,
            "per_env_phase": False,
        },
        4,
        [30, 20],
    ),
}


class _Draws:
    """``torch`` as ``delay_buffer`` sees it, keeping each draw as a uniform."""

    def __init__(self) -> None:
        self.kept: list[float] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(torch, name)

    def randint(self, low: int, high: int, *args: Any, **kwargs: Any) -> torch.Tensor:
        out = torch.randint(low, high, *args, **kwargs)
        # The middle of the integer's share of [0, 1), clear of rounding.
        self.kept.append((int(out[0]) - low + 0.5) / (high - low))
        return out

    def rand(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        out = torch.rand(*args, **kwargs)
        self.kept.append(float(out[0]))
        return out

    def take(self) -> list[float]:
        kept, self.kept = self.kept, []
        return kept


def _case(delay: dict[str, Any], seed: int, episodes: list[int]) -> dict[str, Any]:
    torch.manual_seed(seed)
    draws = _Draws()
    with mock.patch.object(delay_buffer, "torch", draws):
        buffer = delay_buffer.DelayBuffer(batch_size=1, **delay)
        draws.take()  # The phase it is built with, which the first reset draws again.
        frame = 0
        played = []
        for length in episodes:
            buffer.reset(batch_ids=torch.tensor([0]))
            episode: dict[str, Any] = {"reset": draws.take(), "steps": []}
            for _ in range(length):
                frame += 1
                buffer.append(torch.tensor([[float(frame)]]))
                served = int(buffer.compute()[0, 0])
                episode["steps"].append({"served": served, "draws": draws.take()})
            played.append(episode)
    return {"delay": delay, "episodes": played}


def main() -> None:
    fixture = {name: _case(*case) for name, case in CASES.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
