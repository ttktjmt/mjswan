"""Build-time tracing of mjlab MDP term bodies to ONNX graphs, plus a numeric parity
harness validating the exported graphs against the live mjlab env.

One pass records what a term reads (``record``), a second replays those reads
while torch traces the body (``replay``); ``slot`` names the reads and
``export`` holds the mechanics every tracer shares. ``term``, ``event``,
``command``, ``action`` and ``group`` trace one kind of term each. Files are
written by ``mjswan.build.mdp``.

See ``context/tracing.md``.
"""

from __future__ import annotations

from .command import CommandExport, trace_command_term
from .event import EventExport, trace_event_term
from .parity import ParityReport, TermReport, run_command_parity, run_parity
from .rng import DrawRecorder, ReplayRng
from .term import TermExport, trace_term

__all__ = [
    "TermExport",
    "EventExport",
    "CommandExport",
    "trace_term",
    "trace_event_term",
    "trace_command_term",
    "run_parity",
    "run_command_parity",
    "ParityReport",
    "TermReport",
    "DrawRecorder",
    "ReplayRng",
]
