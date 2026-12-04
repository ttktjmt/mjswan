"""An actuator's torque law: its ``compute`` traced to a graph the browser evaluates
synchronously every physics substep.

The browser's evaluator runs ``SUPPORTED_OPS`` over float32 and bool tensors of static
shape: elementwise operators, a network's dense layers and activations, and the few that
move values between shapes, reading integers only as the constant shapes, axes and
indices ``PARAMETER_INPUTS`` names. A graph using anything else is refused, naming it.

A law keeps state between calls only in mjlab's ``CircularBuffer``s, as the learned
actuator keeps its joints' recent history: each becomes explicit state (``prev_<name>``
in, ``next_<name>`` out) that the browser carries from substep to substep and empties at
an episode's reset, and the graph is checked against the live ``compute`` over a run of
calls with a reset among them, so any other state disagrees and is refused. So is an
actuator with its own ``update``, which mjlab calls every physics step and the check
never does. A TorchScript network the actuator holds is traced through.

See ``context/tracing.md``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from .command import _state_spec
from .export import (
    DivergentGraph,
    _apart,
    _export_onnx,
    _prepare_single_env_export,
    _runner,
    check_against_module,
)

#: ``(actuator, cmd) -> torque``: ``managers.action_manager.ActuatorLaw``.
_Compute = Callable[[Any, Any], Any]

#: What the graph reads per joint, in ``ActuatorCmd``'s order, and what it writes.
INPUTS: tuple[str, ...] = ("pos", "vel", "pos_target", "vel_target", "effort_target")
OUTPUT = "torque"

#: The operators ``template/src/core/actuator/evaluator.ts`` runs. Keep the two in step:
#: ``dump_actuator_fixture.py`` hands this set to the evaluator's test.
SUPPORTED_OPS: frozenset[str] = frozenset(
    {
        "Abs",
        "Add",
        "And",
        "Cast",
        "Celu",
        "Clip",
        "Concat",
        "Constant",
        "Div",
        "Elu",
        "Equal",
        "Exp",
        "Expand",
        "Flatten",
        "Gather",
        "Gemm",
        "Greater",
        "GreaterOrEqual",
        "HardSigmoid",
        "HardSwish",
        "Identity",
        "LeakyRelu",
        "Less",
        "LessOrEqual",
        "MatMul",
        "Max",
        "Min",
        "Mul",
        "Neg",
        "Not",
        "Or",
        "Pow",
        "Relu",
        "Reshape",
        "ScatterND",
        "Selu",
        "Sigmoid",
        "Sign",
        "Slice",
        "Softplus",
        "Softsign",
        "Sqrt",
        "Squeeze",
        "Sub",
        "Tanh",
        "Transpose",
        "Unsqueeze",
        "Where",
    }
)

#: Per operator, the inputs the evaluator reads once, as it compiles the graph, as
#: integer constants: the shapes, axes and indices that fix what moves where. The
#: evaluator's own table is held to this one as its operators are.
PARAMETER_INPUTS: Mapping[str, frozenset[int]] = {
    "Expand": frozenset({1}),
    "Gather": frozenset({1}),
    "Reshape": frozenset({1}),
    "ScatterND": frozenset({1}),
    "Slice": frozenset({1, 2, 3, 4}),
    "Squeeze": frozenset({1}),
    "Unsqueeze": frozenset({1}),
}

#: The largest graph the browser reads: ``LIMITS`` in ``onnx.ts``, held to these as
#: the operators are.
LIMITS: Mapping[str, int] = {
    "bytes": 1 << 22,
    "nodes": 4096,
    "dims": 8,
    "tensorElements": 1 << 18,
    "graphElements": 1 << 20,
}

#: The example's spread per input: joint speeds past a torque-speed envelope's corners.
_SPREAD = {"pos": 3.0, "vel": 60.0, "pos_target": 3.0, "vel_target": 20.0}
_EFFORT_SPREAD = 50.0

#: The run every graph is checked over, its state carried from call to call: the calls,
#: and the one before which the actuator is reset, past a full default history each side.
_RUN_CALLS = 12
_RESET_BEFORE = 7

_WAYS_OUT = (
    "Register a law the browser can run with mjswan.register_actuator(<cfg class "
    "name>, compute), written with elementwise tensor operations and dense layers, or "
    "drive these joints with one of mjlab's builtin actuators."
)


class UnsupportedActuator(ValueError):
    """An actuator whose torque law the browser cannot run."""


@dataclass(frozen=True)
class ActuatorExport:
    """One actuator's traced law, and the state its graph carries between calls."""

    onnx_bytes: bytes
    ops: tuple[str, ...]
    output_names: tuple[str, ...] = (OUTPUT,)
    #: ``{name, shape, dtype, init}`` per state field, read as ``prev_<name>`` and
    #: written as ``next_<name>``, as a stateful command's are.
    state_fields: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class _Kept:
    """A ``CircularBuffer`` the law appends to: the actuator's attribute, the state
    field its frames become, and their shape, ``(max_length, batch, ...)``."""

    attr: str
    name: str
    shape: tuple[int, ...]

    @property
    def length_name(self) -> str:
        return f"{self.name}_length"


class _History:
    """A ``CircularBuffer`` as the trace follows it: its frames newest first, and per
    batch row how many hold data, both carried in and out of the graph.

    mjlab's buffer copies a row's first frame after a reset into all its slots and
    clamps a lag past them to the oldest, so the newest-first frames, shifted by one
    each append, read the same at every lag.
    """

    def __init__(self, frames: torch.Tensor, length: torch.Tensor, kept: _Kept) -> None:
        self.frames = frames
        self.length = length
        # Held as Python ints: the trace would record a shape it reads as a value.
        self.max_length, self.batch_size = kept.shape[:2]

    @property
    def buffer(self) -> torch.Tensor:
        """Oldest to newest, ``(batch, max_length, ...)``, as mjlab's buffer gives."""
        return self.frames.flip(0).transpose(0, 1)

    def append(self, data: torch.Tensor) -> None:
        frame = data.unsqueeze(0)
        shifted = (
            frame
            if self.max_length == 1
            else torch.cat([frame, self.frames[:-1]], dim=0)
        )
        first = (self.length == 0).reshape(1, -1, *([1] * (data.ndim - 1)))
        self.frames = torch.where(first, frame, shifted)
        self.length = torch.clamp(self.length + 1, max=float(self.max_length))

    def __getitem__(self, lag: int) -> torch.Tensor:
        if not isinstance(lag, int):
            raise TypeError(
                "a history read at a tensor of lags, where the trace follows a lag "
                "fixed in the law's code only"
            )
        return self.frames[min(max(lag, 0), self.max_length - 1)]


class _Law(nn.Module):
    """*compute* of *actuator* over the five per-joint command fields and, for each
    history *kept*, its frames and lengths before the call; the torque, then each
    history's after it.

    The networks the actuator holds are this module's own, so a trace can call a
    TorchScript one.
    """

    def __init__(
        self, actuator: Any, compute: _Compute, kept: Sequence[_Kept] = ()
    ) -> None:
        super().__init__()
        self._actuator = actuator
        self._compute = compute
        self._kept = tuple(kept)
        self.networks = nn.ModuleList(
            value for value in vars(actuator).values() if isinstance(value, nn.Module)
        )

    def forward(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        pos_target: torch.Tensor,
        vel_target: torch.Tensor,
        effort_target: torch.Tensor,
        *state: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        cmd = _command(pos, vel, pos_target, vel_target, effort_target)
        if not self._kept:
            return self._compute(self._actuator, cmd)
        histories = [
            _History(state[2 * i], state[2 * i + 1], kept)
            for i, kept in enumerate(self._kept)
        ]
        live = {kept.attr: getattr(self._actuator, kept.attr) for kept in self._kept}
        try:
            for kept, history in zip(self._kept, histories):
                setattr(self._actuator, kept.attr, history)
            torque = self._compute(self._actuator, cmd)
        finally:
            for attr, buffer in live.items():
                setattr(self._actuator, attr, buffer)
        return (torque, *(t for h in histories for t in (h.frames, h.length)))


def _command(*fields: torch.Tensor) -> Any:
    from mjlab.actuator.actuator import ActuatorCmd

    pos, vel, pos_target, vel_target, effort_target = fields
    return ActuatorCmd(
        position_target=pos_target,
        velocity_target=vel_target,
        effort_target=effort_target,
        pos=pos,
        vel=vel,
    )


def _own_compute(actuator: Any, cmd: Any) -> torch.Tensor:
    return actuator.compute(cmd)


def _draw(width: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    def draw(spread: float) -> torch.Tensor:
        return (torch.rand(1, width, generator=generator) * 2 - 1) * spread

    return (*(draw(_SPREAD[name]) for name in INPUTS[:-1]), draw(_EFFORT_SPREAD))


def _example(width: int) -> tuple[torch.Tensor, ...]:
    return _draw(width, torch.Generator().manual_seed(0))


def _has_own_update(actuator: Any) -> bool:
    from mjlab.actuator.actuator import Actuator

    return getattr(type(actuator), "update", Actuator.update) is not Actuator.update


def _kept_histories(
    actuator: Any, compute: _Compute, example: tuple[torch.Tensor, ...]
) -> tuple[_Kept, ...]:
    """The ``CircularBuffer``s on *actuator* that *compute* appends to, found by one
    call on *example* between two resets, which leave them as an episode starts."""
    from mjlab.utils.buffers import CircularBuffer

    buffers = {
        attr: value
        for attr, value in vars(actuator).items()
        if isinstance(value, CircularBuffer)
    }
    if not buffers:
        return ()
    actuator.reset()
    with torch.no_grad():
        compute(actuator, _command(*(x.clone() for x in example)))
    kept = []
    for attr, buffer in buffers.items():
        if not bool((buffer.current_length > 0).any()):
            continue
        frames = buffer.buffer
        if frames.dtype != torch.float32:
            raise UnsupportedActuator(
                f"keeps {str(frames.dtype).replace('torch.', '')} values in "
                f"{attr!r}, where the browser carries float32 state only"
            )
        shape = (buffer.max_length, frames.shape[0], *frames.shape[2:])
        kept.append(_Kept(attr, attr.lstrip("_") or attr, shape))
    actuator.reset()
    return tuple(kept)


def _state(kept: Sequence[_Kept]) -> dict[str, torch.Tensor]:
    """Each history's state as an episode starts: no frames held."""
    state: dict[str, torch.Tensor] = {}
    for history in kept:
        state[history.name] = torch.zeros(history.shape)
        state[history.length_name] = torch.zeros(history.shape[1])
    return state


def _example_state(kept: Sequence[_Kept]) -> tuple[torch.Tensor, ...]:
    """A mid-episode state to trace on: frames drawn, every row holding one."""
    generator = torch.Generator().manual_seed(1)
    state: list[torch.Tensor] = []
    for history in kept:
        state.append(torch.rand(history.shape, generator=generator) * 2 - 1)
        state.append(torch.ones(history.shape[1]))
    return tuple(state)


def _exportable(law: _Law, example: tuple[torch.Tensor, ...]) -> nn.Module:
    """*law* as ``torch.onnx.export`` can follow it: traced first when it holds a
    TorchScript network, which the exporter's own trace does not call."""
    if not any(isinstance(m, torch.jit.ScriptModule) for m in law.modules()):
        return law
    with torch.no_grad():
        traced = torch.jit.trace(law, example, check_trace=False)
    return cast(nn.Module, traced)


def _evaluator_refusal(model: Any, width: int) -> str | None:
    """Why ``evaluator.ts`` would refuse *model* over *width* joints past its operator
    set, or ``None``.

    It computes float32 and bool tensors of static shape within ``LIMITS``, casts to
    those two types only, reads an integer only as a constant ``PARAMETER_INPUTS``
    names, and writes the torque as one value per joint or one for all.
    """
    import onnx
    from onnx import TensorProto

    data_types = (TensorProto.FLOAT, TensorProto.BOOL)
    integer_types = (TensorProto.INT64, TensorProto.INT32)

    def type_name(data_type: int) -> str:
        return TensorProto.DataType.Name(data_type).lower()

    if model.ByteSize() > LIMITS["bytes"]:
        return f"it is {model.ByteSize()} bytes, past the {LIMITS['bytes']} it reads"
    if len(model.graph.node) > LIMITS["nodes"]:
        return (
            f"it has {len(model.graph.node)} nodes, past the {LIMITS['nodes']} it reads"
        )
    try:
        graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    except Exception as exc:  # onnx's own InferenceError, and the checker's
        return f"its tensors' shapes do not resolve ({exc})"

    # The constants, and each one's type and shape.
    constants: dict[str, tuple[int, list[int]]] = {
        t.name: (t.data_type, list(t.dims)) for t in graph.initializer
    }
    for node in graph.node:
        if node.domain not in ("", "ai.onnx"):
            return f"a {node.op_type} node is in operator domain {node.domain!r}"
        attrs = {a.name: a for a in node.attribute}
        if node.op_type == "Constant":
            if "value" in attrs:
                tensor = attrs["value"].t
                constants[node.output[0]] = (tensor.data_type, list(tensor.dims))
            elif "value_float" in attrs:
                constants[node.output[0]] = (TensorProto.FLOAT, [])
            elif "value_floats" in attrs:
                count = len(attrs["value_floats"].floats)
                constants[node.output[0]] = (TensorProto.FLOAT, [count])
            elif "value_int" in attrs:
                constants[node.output[0]] = (TensorProto.INT64, [])
            elif "value_ints" in attrs:
                count = len(attrs["value_ints"].ints)
                constants[node.output[0]] = (TensorProto.INT64, [count])
            else:
                return "a Constant holds neither numbers nor bools"
        elif node.op_type == "Cast" and attrs["to"].i not in data_types:
            return (
                f"a Cast makes {type_name(attrs['to'].i)} values, where it casts to "
                "float and bool only (keep tensors float32)"
            )

    # What each node reads: data, or a parameter it fixes at compile time.
    for node in graph.node:
        parameters = PARAMETER_INPUTS.get(node.op_type, frozenset())
        for index, value in enumerate(node.input):
            if not value:
                continue
            if index in parameters:
                if constants.get(value, (None,))[0] not in integer_types:
                    schema = onnx.defs.get_schema(node.op_type)
                    what = schema.inputs[min(index, len(schema.inputs) - 1)].name
                    return (
                        f"a {node.op_type} reads its {what} from a computed value, "
                        "where it reads shapes, axes and indices as constants only"
                    )
            elif value in constants and constants[value][0] not in data_types:
                return (
                    f"a {node.op_type} reads {type_name(constants[value][0])} values, "
                    "where it reads floats and bools only (write 1.0 rather than 1, "
                    "and keep tensors float32)"
                )

    # Every value's type and shape: static, and within the limits.
    typed = {v.name: v.type.tensor_type for v in (*graph.value_info, *graph.output)}
    typed.update({v.name: v.type.tensor_type for v in graph.input})
    values: dict[str, tuple[int, list[int]]] = dict(constants)
    for name in (
        *(i.name for i in graph.input),
        *(o for node in graph.node if node.op_type != "Constant" for o in node.output),
    ):
        tensor_type = typed.get(name)
        dims = (
            [
                d.dim_value if d.HasField("dim_value") else -1
                for d in tensor_type.shape.dim
            ]
            if tensor_type is not None and tensor_type.HasField("shape")
            else None
        )
        if tensor_type is None or dims is None or any(d < 0 for d in dims):
            return f"the shape of {name!r} is not fixed when it is built"
        if tensor_type.elem_type not in data_types:
            return (
                f"{name!r} holds {type_name(tensor_type.elem_type)} values, where it "
                "computes floats and bools only (keep tensors float32)"
            )
        values[name] = (tensor_type.elem_type, dims)
    for name, (_, dims) in values.items():
        if len(dims) > LIMITS["dims"]:
            return f"{name!r} has {len(dims)} dimensions, past the {LIMITS['dims']} it reads"
        if math.prod(dims) > LIMITS["tensorElements"]:
            return (
                f"{name!r} holds {math.prod(dims)} values, past the "
                f"{LIMITS['tensorElements']} it reads in one tensor"
            )
    total = sum(math.prod(dims) for _, dims in values.values())
    if total > LIMITS["graphElements"]:
        return (
            f"its tensors hold {total} values, past the {LIMITS['graphElements']} it "
            "reads in one graph"
        )

    torque = values.get(OUTPUT, (None, []))[1]
    if not (
        math.prod(torque) == 1 or (math.prod(torque) == width and torque[-1] == width)
    ):
        return f"its torque has shape {torque}, neither one value per joint nor one for all"
    return None


def _check_run(
    compute: _Compute,
    actuator: Any,
    onnx_bytes: bytes,
    *,
    output_names: Sequence[str],
    state: Mapping[str, torch.Tensor],
    width: int,
    what: str,
) -> None:
    """Refuse a graph that disagrees with *compute* on the live *actuator* over a run
    of calls, its *state* carried from call to call and reset with the actuator, as the
    browser carries and resets it."""
    import onnx

    run = _runner(onnx.load_from_string(onnx_bytes), output_names)
    start = {name: value.numpy() for name, value in state.items()}
    carried = dict(start)
    generator = torch.Generator().manual_seed(2)
    actuator.reset()
    try:
        for call in range(_RUN_CALLS):
            if call == _RESET_BEFORE:
                actuator.reset()
                carried = dict(start)
            fields = _draw(width, generator)
            feeds = {name: x.numpy() for name, x in zip(INPUTS, fields)}
            feeds.update({f"prev_{name}": value for name, value in carried.items()})
            with np.errstate(all="ignore"):
                outputs = run(feeds)
            with torch.no_grad():
                want = compute(actuator, _command(*fields))
            if detail := _apart(outputs[OUTPUT], want, ()):
                when = f"call {call + 1} of {_RUN_CALLS}" + (
                    f", {call - _RESET_BEFORE + 1} after a reset"
                    if call >= _RESET_BEFORE
                    else ""
                )
                raise DivergentGraph(
                    f"{what} traced to a graph that disagrees with its own compute "
                    f"over a run of calls ({when}: {detail}). The browser carries the "
                    "CircularBuffer histories a law appends to from call to call and "
                    "empties them at a reset, as mjlab's does; other state kept "
                    "between calls is fixed at its trace-time value, and a reset that "
                    f"does not empty a history is not run. {_WAYS_OUT}"
                )
            carried = {name: outputs[f"next_{name}"] for name in carried}
    finally:
        actuator.reset()


def trace_actuator(
    actuator: Any,
    width: int,
    *,
    what: str,
    compute: _Compute | None = None,
    num_envs: int = 1,
    opset: int = 17,
) -> ActuatorExport:
    """Trace *actuator*'s torque law over *width* joints, or *compute* in its place.

    Raises :class:`UnsupportedActuator` for an actuator with its own ``update``, a law
    that does not export, or a graph the browser's evaluator would refuse, and
    ``DivergentGraph`` for one the graph does not reproduce over a run of calls, as a
    law keeping state outside its ``CircularBuffer``s does not. *num_envs* is the trace
    env's, which must be one.
    """
    import onnx

    _prepare_single_env_export(num_envs)
    if compute is None and _has_own_update(actuator):
        raise UnsupportedActuator(
            f"{what} has its own update(), which mjlab calls after every physics step "
            "and the browser cannot: any state it advances would be frozen into the "
            f"graph. {_WAYS_OUT}"
        )
    law_of = compute or _own_compute
    example = _example(width)
    try:
        kept = _kept_histories(actuator, law_of, example)
        law = _Law(actuator, law_of, kept)
        state = _state(kept)
        inputs = (*example, *_example_state(kept))
        input_names = [*INPUTS, *(f"prev_{name}" for name in state)]
        output_names = [OUTPUT, *(f"next_{name}" for name in state)]
        with warnings.catch_warnings():
            # Both sound here: an exported ScriptModule has no Python signature to
            # read, and the in-place write the exporter removes (DcMotorActuator's
            # `_joint_vel_clipped[:] = cmd.vel`) is read back within the graph.
            warnings.filterwarnings("ignore", message="no signature found for builtin")
            warnings.filterwarnings(
                "ignore", message="ONNX Preprocess - Removing mutation from node aten::"
            )
            onnx_bytes = _export_onnx(
                _exportable(law, inputs),
                inputs,
                input_names=input_names,
                output_names=output_names,
                batch_axis=[],
                opset=opset,
            )
    except UnsupportedActuator as exc:
        raise UnsupportedActuator(f"{what} {exc}. {_WAYS_OUT}") from exc
    except Exception as exc:
        reason = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        raise UnsupportedActuator(
            f"{what} does not trace to a graph ({type(exc).__name__}: {reason}). "
            f"{_WAYS_OUT}"
        ) from exc
    model = onnx.load_from_string(onnx_bytes)
    ops = tuple(sorted({n.op_type for n in model.graph.node}))
    if unsupported := [op for op in ops if op not in SUPPORTED_OPS]:
        raise UnsupportedActuator(
            f"{what} traces to {', '.join(unsupported)}, which the browser's actuator "
            "evaluator does not run: it runs elementwise operators, dense layers and "
            f"the reshapes between them, every physics substep. {_WAYS_OUT}"
        )
    if why := _evaluator_refusal(model, width):
        raise UnsupportedActuator(
            f"{what} traces to a graph the browser's actuator evaluator does not run: "
            f"{why}. {_WAYS_OUT}"
        )
    check_against_module(
        law,
        onnx_bytes,
        inputs,
        input_names=input_names,
        output_names=output_names,
        what=what,
    )
    _check_run(
        law_of,
        actuator,
        onnx_bytes,
        output_names=output_names,
        state=state,
        width=width,
        what=what,
    )
    return ActuatorExport(
        onnx_bytes=onnx_bytes,
        ops=ops,
        output_names=tuple(output_names),
        state_fields=tuple(_state_spec(name, value) for name, value in state.items()),
    )


__all__ = [
    "INPUTS",
    "LIMITS",
    "OUTPUT",
    "PARAMETER_INPUTS",
    "SUPPORTED_OPS",
    "ActuatorExport",
    "UnsupportedActuator",
    "trace_actuator",
]
