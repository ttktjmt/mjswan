"""An actuator's torque law, traced to a graph the browser's evaluator runs every
physics substep: what traces, what is refused and why, and the MDP's ``actuators``."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

pytest.importorskip("mjlab")
torch = pytest.importorskip("torch")

import mujoco  # noqa: E402
import onnx  # noqa: E402
from onnx.reference import ReferenceEvaluator  # noqa: E402

from mjswan.build.mdp.actuator import (  # noqa: E402
    serialize_actuators,
    warn_ignored_gains,
)
from mjswan.compile.actuator import (  # noqa: E402
    INPUTS,
    OUTPUT,
    SUPPORTED_OPS,
    UnsupportedActuator,
    trace_actuator,
)
from mjswan.compile.export import DivergentGraph  # noqa: E402
from mjswan.managers import action_manager  # noqa: E402
from mjswan.mdp import MdpConfig  # noqa: E402
from mjswan.mjlab.actuator import build_actuator  # noqa: E402
from mjswan.mjlab.env import build_single_entity_trace_env  # noqa: E402

XML = """<mujoco><worldbody><body name="base"><freejoint/><geom size="0.1"/>
<body name="thigh"><joint name="hip" type="hinge"/><geom size="0.05"/>
<body name="shin"><joint name="knee" type="hinge"/><geom size="0.05"/>
</body></body></body></worldbody></mujoco>"""


@pytest.fixture(scope="module")
def env():
    return build_single_entity_trace_env(lambda: mujoco.MjSpec.from_string(XML))


@pytest.fixture
def actuator():
    return pytest.importorskip("mjlab.actuator")


def _ideal_pd(actuator, **fields):
    return actuator.IdealPdActuatorCfg(
        target_names_expr=(".*",), stiffness=40.0, damping=2.0, **fields
    )


def _dc_motor(actuator):
    return actuator.DcMotorActuatorCfg(
        target_names_expr=(".*",),
        stiffness=40.0,
        damping=2.0,
        effort_limit=20.0,
        saturation_effort=30.0,
        velocity_limit=10.0,
    )


def _learned(actuator, tmp_path, *, history_length=3, cfg_class=None, **fields):
    """A learned actuator over a small scripted network, as one trained offline is."""
    from mjlab.actuator.learned_actuator import LearnedMlpActuatorCfg

    torch.manual_seed(0)
    network = torch.nn.Sequential(
        torch.nn.Linear(2 * history_length, 16),
        torch.nn.ELU(),
        torch.nn.Linear(16, 16),
        torch.nn.Softsign(),
        torch.nn.Linear(16, 1),
    )
    path = tmp_path / "actuator_net.pt"
    torch.jit.script(network).save(str(path))
    return (cfg_class or LearnedMlpActuatorCfg)(
        target_names_expr=(".*",),
        network_file=str(path),
        pos_scale=1.0,
        vel_scale=0.1,
        torque_scale=5.0,
        effort_limit=20.0,
        saturation_effort=30.0,
        velocity_limit=10.0,
        history_length=history_length,
        **fields,
    )


def _agrees(built, export, width: int, *, calls=32, reset_before=19) -> None:
    """The graph gives what the live ``compute`` gives over a run of calls, joint
    speeds well past a torque-speed curve's corner included, its state carried from
    call to call and restarted, with the actuator's, partway through."""
    from mjlab.actuator.actuator import ActuatorCmd

    run = ReferenceEvaluator(onnx.load_from_string(export.onnx_bytes))
    start = {
        field["name"]: np.asarray(field["init"], np.float32).reshape(field["shape"])
        for field in export.state_fields
    }
    state = dict(start)
    rng = np.random.default_rng(0)
    built.reset()
    for call in range(calls):
        if call == reset_before:
            built.reset()
            state = dict(start)
        feeds = {
            name: (rng.uniform(-1, 1, (1, width)) * spread).astype(np.float32)
            for name, spread in zip(INPUTS, (3.0, 40.0, 3.0, 10.0, 30.0))
        }
        want = built.compute(
            ActuatorCmd(
                position_target=torch.from_numpy(feeds["pos_target"]),
                velocity_target=torch.from_numpy(feeds["vel_target"]),
                effort_target=torch.from_numpy(feeds["effort_target"]),
                pos=torch.from_numpy(feeds["pos"]),
                vel=torch.from_numpy(feeds["vel"]),
            )
        )
        want = want.detach().numpy()
        feeds.update({f"prev_{name}": value for name, value in state.items()})
        got = dict(
            zip(
                export.output_names,
                run.run(
                    list(export.output_names),
                    {k: v for k, v in feeds.items() if k in run.input_names},
                ),
            )
        )
        np.testing.assert_allclose(got[OUTPUT], want, rtol=1e-5, atol=1e-5)
        state = {name: got[f"next_{name}"] for name in state}


@pytest.mark.parametrize("make", [_ideal_pd, _dc_motor], ids=["ideal-pd", "dc-motor"])
def test_an_ideal_pd_family_law_traces_to_elementwise_operators(env, actuator, make):
    built, targets = build_actuator(env, "robot", make(actuator))
    export = trace_actuator(built, len(targets), what="Actuator")

    model = onnx.load_from_string(export.onnx_bytes)
    assert [o.name for o in model.graph.output] == [OUTPUT]
    assert {i.name for i in model.graph.input} <= set(INPUTS)
    assert set(export.ops) <= SUPPORTED_OPS
    assert targets == ["robot/hip", "robot/knee"]
    assert export.state_fields == ()
    _agrees(built, export, len(targets))


@pytest.mark.parametrize("input_order", ["pos_vel", "vel_pos"])
def test_a_learned_actuator_traces_its_network_and_history(
    env, actuator, tmp_path, input_order
):
    built, targets = build_actuator(
        env, "robot", _learned(actuator, tmp_path, input_order=input_order)
    )
    export = trace_actuator(built, len(targets), what="Actuator")

    assert set(export.ops) <= SUPPORTED_OPS
    assert {"Gemm", "Elu"} <= set(export.ops)
    fields = {f["name"]: (f["shape"], f["dtype"]) for f in export.state_fields}
    assert fields == {
        "pos_error_history": ([3, 1, 2], "float32"),
        "pos_error_history_length": ([1], "float32"),
        "vel_history": ([3, 1, 2], "float32"),
        "vel_history_length": ([1], "float32"),
    }
    assert all(not any(f["init"]) for f in export.state_fields)
    assert export.output_names == (OUTPUT, *(f"next_{name}" for name in fields))
    _agrees(built, export, len(targets))


def test_a_learned_actuator_of_one_frame_keeps_only_the_latest(env, actuator, tmp_path):
    built, targets = build_actuator(
        env, "robot", _learned(actuator, tmp_path, history_length=1)
    )
    export = trace_actuator(built, len(targets), what="Actuator")

    assert export.state_fields[0]["shape"] == [1, 1, 2]
    _agrees(built, export, len(targets))


def test_a_history_kept_through_a_reset_is_refused(env, actuator, tmp_path):
    # The browser empties every history at an episode's reset, as mjlab's own reset
    # does; one this actuator's reset leaves full would run apart from the second
    # episode on.
    from dataclasses import dataclass

    from mjlab.actuator.learned_actuator import (
        LearnedMlpActuator,
        LearnedMlpActuatorCfg,
    )

    class KeepsItsHistory(LearnedMlpActuator):
        def reset(self, env_ids=None):
            pass

    @dataclass(kw_only=True)
    class KeepsItsHistoryCfg(LearnedMlpActuatorCfg):
        def build(self, entity, target_ids, target_names):
            return KeepsItsHistory(self, entity, target_ids, target_names)

    built, targets = build_actuator(
        env, "robot", _learned(actuator, tmp_path, cfg_class=KeepsItsHistoryCfg)
    )

    with pytest.raises(
        DivergentGraph,
        match=r"over a run of calls.*a reset that does not empty a history is not run",
    ):
        trace_actuator(built, len(targets), what="Actuator")


def test_a_law_outside_the_evaluator_is_refused_naming_its_operator(env, actuator):
    built, targets = build_actuator(env, "robot", _ideal_pd(actuator))

    with pytest.raises(
        UnsupportedActuator, match=r"traces to CumSum.*register_actuator"
    ):
        trace_actuator(
            built,
            len(targets),
            what="Actuator",
            compute=lambda a, cmd: torch.cumsum(cmd.vel, dim=1),
        )


def test_a_custom_network_and_history_are_traced_as_mjlabs_own(env, actuator):
    # A network an actuator holds, eager or scripted, and a CircularBuffer of any frame
    # shape it appends to: a target held one call back, as a command delay holds it.
    from dataclasses import dataclass

    from mjlab.actuator.pd_actuator import IdealPdActuator
    from mjlab.utils.buffers import CircularBuffer

    class HeldTargetActuator(IdealPdActuator):
        def initialize(self, mj_model, model, data, device):
            super().initialize(mj_model, model, data, device)
            self._targets = CircularBuffer(max_len=2, batch_size=1, device=device)
            torch.manual_seed(1)
            self.mix = torch.nn.Linear(len(self._target_names), 1)

        def reset(self, env_ids=None):
            super().reset(env_ids)
            self._targets.reset(env_ids)

        def compute(self, cmd):
            self._targets.append(torch.stack([cmd.position_target, cmd.pos], dim=-1))
            held = self._targets[1]
            torque = self.stiffness * (held[..., 0] - held[..., 1])
            return torque + self.mix(cmd.vel) - self.damping * cmd.vel

    @dataclass(kw_only=True)
    class HeldTargetActuatorCfg(actuator.IdealPdActuatorCfg):
        def build(self, entity, target_ids, target_names):
            return HeldTargetActuator(self, entity, target_ids, target_names)

    built, targets = build_actuator(
        env,
        "robot",
        HeldTargetActuatorCfg(target_names_expr=(".*",), stiffness=40.0, damping=2.0),
    )
    export = trace_actuator(built, len(targets), what="Actuator")

    assert [f["shape"] for f in export.state_fields] == [[2, 1, 2, 2], [1]]
    assert "Gemm" in export.ops or "MatMul" in export.ops
    _agrees(built, export, len(targets))


def test_a_law_past_the_evaluators_limits_is_refused(env, actuator):
    built, targets = build_actuator(env, "robot", _ideal_pd(actuator))
    spread = torch.ones(len(targets), 600)
    mix = torch.ones(600, 600)

    with pytest.raises(UnsupportedActuator, match=r"holds 360000 values, past the"):
        trace_actuator(
            built,
            len(targets),
            what="Actuator",
            compute=lambda a, cmd: ((cmd.vel @ spread) @ mix)[:, : len(targets)],
        )


def test_a_law_keeping_state_between_calls_is_refused(env, actuator):
    built, targets = build_actuator(env, "robot", _ideal_pd(actuator))
    held = {"vel": torch.zeros(1, len(targets))}

    def filtered(a, cmd):
        held["vel"] = 0.5 * held["vel"] + 0.5 * cmd.vel
        return a.stiffness * (cmd.position_target - cmd.pos) - a.damping * held["vel"]

    with pytest.raises(DivergentGraph, match="state kept between calls"):
        trace_actuator(built, len(targets), what="Actuator", compute=filtered)


def test_a_law_that_does_not_export_is_refused(env, actuator):
    built, targets = build_actuator(env, "robot", _ideal_pd(actuator))
    net = torch.jit.script(torch.nn.Linear(len(targets), len(targets)))

    with pytest.raises(UnsupportedActuator, match="does not trace to a graph"):
        trace_actuator(
            built, len(targets), what="Actuator", compute=lambda a, cmd: net(cmd.vel)
        )


def test_an_actuator_with_its_own_update_is_refused(env, actuator):
    # mjlab calls `update` every physics step and the check never does, so the state it
    # advances would be frozen into the graph.
    from dataclasses import dataclass

    from mjlab.actuator.pd_actuator import IdealPdActuator

    class FilteredPdActuator(IdealPdActuator):
        def initialize(self, mj_model, model, data, device):
            super().initialize(mj_model, model, data, device)
            self._vel = torch.zeros(data.nworld, len(self._target_names))
            self._last = torch.zeros_like(self._vel)

        def compute(self, cmd):
            self._last = cmd.vel.clone()
            torque = self.stiffness * (cmd.position_target - cmd.pos)
            return torque - self.damping * self._vel

        def update(self, dt):
            self._vel = 0.5 * self._vel + 0.5 * self._last

    @dataclass(kw_only=True)
    class FilteredPdActuatorCfg(actuator.IdealPdActuatorCfg):
        def build(self, entity, target_ids, target_names):
            return FilteredPdActuator(self, entity, target_ids, target_names)

    built, targets = build_actuator(
        env,
        "robot",
        FilteredPdActuatorCfg(target_names_expr=(".*",), stiffness=40.0, damping=2.0),
    )

    with pytest.raises(UnsupportedActuator, match=r"own update\(\).*register_actuator"):
        trace_actuator(built, len(targets), what="Actuator")
    trace_actuator(
        built,
        len(targets),
        what="Actuator",
        compute=lambda a, cmd: a.stiffness * (cmd.position_target - cmd.pos),
    )


@pytest.mark.parametrize(
    ("law", "cause"),
    [
        (lambda a, cmd: torch.where(cmd.vel >= 0, 1, -1) * cmd.vel, "int64 values"),
        (lambda a, cmd: (cmd.vel.double() * 2).float(), "double values"),
    ],
    ids=["integer-literals", "double"],
)
def test_a_graph_the_evaluator_cannot_read_is_refused(env, actuator, law, cause):
    # ONNX runs these, but the browser's evaluator reads floats and bools only.
    built, targets = build_actuator(env, "robot", _ideal_pd(actuator))

    with pytest.raises(UnsupportedActuator, match=cause):
        trace_actuator(built, len(targets), what="Actuator", compute=law)


def test_a_trace_env_of_several_worlds_is_refused(env, actuator):
    built, targets = build_actuator(env, "robot", _ideal_pd(actuator))

    with pytest.raises(ValueError, match="num_envs=2"):
        trace_actuator(built, len(targets), what="Actuator", num_envs=2)


def test_term_gains_on_joints_a_law_drives_warn():
    # v0.13.1 ran a term's own gains there; the traced law ignores them.
    actuators = {"IdealPdActuator_0": {"joints": ["robot/hip", "robot/knee"]}}
    pd = {"type": "joint_position", "actuator_names": ["robot/.*"]}
    actions = {
        "joint_pos": {**pd, "stiffness": 80.0},
        "every_joint": {"type": "joint_position", "damping": 2.0},
        "wheels": {
            "type": "joint_velocity",
            "actuator_names": ["robot/w"],
            "damping": 1,
        },
        "elbow": {**pd, "damping": {"robot/elbow": 1.0}},
        "thrust": {**pd, "type": "torque", "stiffness": 1.0},
        "plain": pd,
    }

    with pytest.warns(RuntimeWarning) as record:
        warn_ignored_gains(actions, actuators)

    messages = [str(w.message) for w in record]
    assert len(messages) == 2
    assert messages[0].startswith(
        "Action term 'joint_pos' sets stiffness on ['robot/hip', 'robot/knee']"
    )
    assert messages[1].startswith("Action term 'every_joint' sets damping")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_ignored_gains(actions, {})


def test_the_mdp_entry_lists_each_graph_and_its_joints(env, actuator, tmp_path):
    entries = serialize_actuators(
        [("robot", _ideal_pd(actuator)), ("robot", _dc_motor(actuator))],
        {"robot/hip", "robot/knee"},
        env=env,
        out_dir=tmp_path,
        scope="mdp/walk",
    )

    assert list(entries) == ["IdealPdActuator_0", "DcMotorActuator_1"]
    entry = entries["DcMotorActuator_1"]
    assert entry["joints"] == ["robot/hip", "robot/knee"]
    assert entry["onnx"] == "mdp/walk/actuator/DcMotorActuator_1.onnx"
    assert entry["func"] == "mjlab.actuator.dc_actuator:DcMotorActuator"
    written = onnx.load(str(tmp_path / entry["onnx"]))
    meta = {p.key: p.value for p in written.metadata_props}
    assert meta["mjswan.kind"] == "actuator"
    json.dumps(entries)


def test_a_plain_scene_names_its_joints_as_its_own_model_does(env, actuator, tmp_path):
    # The trace env attaches the scene's model under the entity's name; the scene's
    # model, which the browser loads, names its joints bare.
    entries = serialize_actuators(
        [("robot", _ideal_pd(actuator))],
        {"hip", "knee"},
        env=env,
        out_dir=tmp_path,
        scope="mdp/walk",
    )

    assert entries["IdealPdActuator_0"]["joints"] == ["hip", "knee"]


def test_a_second_entity_names_its_joints_as_the_scenes_model_does(actuator, tmp_path):
    # A term driving `arm` beside a `robot/...` policy: the policy's names say nothing
    # of `arm`'s.
    arm = build_single_entity_trace_env(
        lambda: mujoco.MjSpec.from_string(XML), entity_name="arm"
    )
    entries = serialize_actuators(
        [("arm", _ideal_pd(actuator))],
        {"robot/hip", "robot/knee", "arm/hip", "arm/knee"},
        env=arm,
        out_dir=tmp_path,
    )

    assert entries["IdealPdActuator_0"]["joints"] == ["arm/hip", "arm/knee"]
    assert entries["IdealPdActuator_0"]["onnx"] == "actuator/IdealPdActuator_0.onnx"


def test_a_joint_the_scenes_model_lacks_fails_the_build(env, actuator, tmp_path):
    # The browser would stop loading the policy, the joint not found in its model.
    with pytest.raises(ValueError, match=r"joint 'robot/knee'.*own model"):
        serialize_actuators(
            [("robot", _ideal_pd(actuator))],
            {"robot/hip", "shin/knee"},
            env=env,
            out_dir=tmp_path,
        )


def test_a_registered_law_is_traced_in_place_of_the_actuators_own(
    env, actuator, tmp_path, monkeypatch
):
    def half_torque(a, cmd):
        return 0.5 * a.compute(cmd)

    monkeypatch.setitem(
        action_manager._actuator_registry, "IdealPdActuatorCfg", half_torque
    )
    entries = serialize_actuators(
        [("robot", _ideal_pd(actuator))],
        {"robot/hip", "robot/knee"},
        env=env,
        out_dir=tmp_path,
        scope="mdp/walk",
    )

    entry = entries["IdealPdActuator_0"]
    assert entry["func"].endswith("half_torque")
    run = ReferenceEvaluator(onnx.load(str(tmp_path / entry["onnx"])))
    feeds = {name: np.zeros((1, 2), np.float32) for name in run.input_names}
    feeds["pos_target"] = np.ones((1, 2), np.float32)
    (torque,) = run.run(None, feeds)
    np.testing.assert_allclose(torque, [[20.0, 20.0]])


def _mdp_entry(actuator, env, tmp_path):
    from types import SimpleNamespace

    from mjswan.build.manifest import mdp_entry

    mdp = MdpConfig()
    mdp._actuators = (("robot", _ideal_pd(actuator)),)
    owner = SimpleNamespace(
        id="walk",
        name="Walk",
        policy_joint_names=["robot/hip", "robot/knee"],
        policy_num_actions=None,
    )
    return mdp_entry(
        mdp,
        "walk",
        [owner],
        sidecars={"walk": {}},
        env=env,
        scene_dir=tmp_path,
        scene_joints={"robot/hip", "robot/knee"},
        on_term=lambda kind: None,
    )


def test_the_built_mdp_entry_carries_its_actuators(env, actuator, tmp_path):
    entry = _mdp_entry(actuator, env, tmp_path)

    law = entry["actuators"]["IdealPdActuator_0"]
    assert law["onnx"] == "mdp/walk/actuator/IdealPdActuator_0.onnx"
    assert law["joints"] == ["robot/hip", "robot/knee"]
    assert (tmp_path / law["onnx"]).is_file()


def test_actuators_on_a_scene_without_a_trace_env_are_refused(actuator, tmp_path):
    with pytest.raises(ValueError, match="has no trace env to build them on"):
        _mdp_entry(actuator, None, tmp_path)
