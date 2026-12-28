"""Tests for mjswan.managers.command_manager and mjswan.envs.mdp.commands.

Layer: L1 (pure Python, no MuJoCo/ONNX required).
"""

from pathlib import Path

import pytest

import mjswan
from mjswan.envs.mdp.commands import ui_command, velocity_command
from mjswan.managers.command_manager import (
    ButtonConfig,
    CommandBinding,
    CommandTermConfig,
    SliderConfig,
    _custom_registry,
    register_command,
)


class TestSliderConfig:
    def test_min_max_derived_from_range(self):
        s = SliderConfig(name="x", label="X", range=(-2.0, 3.0))
        assert s.min == -2.0
        assert s.max == 3.0

    def test_to_dict_includes_all_fields(self):
        s = SliderConfig(
            name="lin_vel_x",
            label="Forward Velocity",
            range=(-1.0, 1.0),
            default=0.5,
            step=0.05,
        )
        d = s.to_dict()
        assert d["type"] == "slider"
        assert d["name"] == "lin_vel_x"
        assert d["label"] == "Forward Velocity"
        assert d["min"] == -1.0
        assert d["max"] == 1.0
        assert d["default"] == 0.5
        assert d["step"] == 0.05

    def test_slider_is_alias_for_slider_config(self):
        assert mjswan.Slider is SliderConfig

    def test_adjustable_range_is_absent_unless_asked_for(self):
        # A UI affordance, not a default: a config that never asked keeps no companion.
        assert "adjustable_range" not in SliderConfig(name="x", label="X").to_dict()

    def test_adjustable_range_travels_as_its_own_bounds(self):
        # mjlab's "Max <label>" meta-slider: presentational, so it carries only its bounds.
        s = SliderConfig(
            name="lin_vel_x",
            label="Forward Velocity",
            range=(-1.5, 1.5),
            adjustable_range=mjswan.SliderRangeConfig(
                range=(0.0, 1.5), default=1.5, step=0.05
            ),
        )
        assert s.to_dict()["adjustable_range"] == {
            "min": 0.0,
            "max": 1.5,
            "step": 0.05,
            "default": 1.5,
        }

    def test_adjustable_range_label_is_optional(self):
        # Omitted means the browser writes `Max <label>`; naming it overrides that.
        default = mjswan.SliderRangeConfig()
        assert "label" not in default.to_dict()
        named = mjswan.SliderRangeConfig(label="Speed cap")
        assert named.to_dict()["label"] == "Speed cap"


class TestButtonConfig:
    def test_to_dict_includes_name_and_label(self):
        b = ButtonConfig(name="reset", label="Reset Simulation")
        assert b.to_dict() == {
            "type": "button",
            "name": "reset",
            "label": "Reset Simulation",
        }

    def test_button_is_alias_for_button_config(self):
        assert mjswan.Button is ButtonConfig


class TestUiCommand:
    def test_ui_command_serializes_as_ui_term(self):
        command = ui_command(
            [
                SliderConfig(name="x", label="X", range=(-1.0, 1.0)),
                ButtonConfig(name="reset", label="Reset"),
            ]
        )
        assert command.to_dict() == {
            "name": "UiCommand",
            "ui": {
                "inputs": [
                    {
                        "type": "slider",
                        "name": "x",
                        "label": "X",
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.01,
                        "default": 0.0,
                    },
                    {
                        "type": "button",
                        "name": "reset",
                        "label": "Reset",
                    },
                ]
            },
        }


class TestVelocityCommand:
    def test_velocity_command_is_ui_command(self):
        cmd = velocity_command()
        assert isinstance(cmd, CommandTermConfig)
        assert cmd.term_name == "UiCommand"

    def test_velocity_command_has_exactly_three_sliders(self):
        cmd = velocity_command()
        inputs = cmd.ui.inputs if cmd.ui is not None else []
        assert len(inputs) == 3
        assert all(isinstance(inp, SliderConfig) for inp in inputs)

    def test_slider_names_are_canonical(self):
        cmd = velocity_command()
        inputs = cmd.ui.inputs if cmd.ui is not None else []
        assert [inp.name for inp in inputs] == ["lin_vel_x", "lin_vel_y", "ang_vel_z"]

    def test_velocity_command_is_accessible_from_mjswan(self):
        assert mjswan.velocity_command is velocity_command


class TestCommandRegistry:
    def test_register_command_is_accessible_from_mjswan(self):
        assert mjswan.register_command is register_command

    def test_custom_term_spec_can_be_registered(self):
        register_command(
            "DummyCommandCfg",
            CommandBinding(
                ts_name="DummyCommand",
                serializer=lambda cfg: {"value": cfg.value},
            ),
        )

        class DummyCfg:
            value = 3

        spec = _custom_registry["DummyCommandCfg"]
        assert spec.ts_name == "DummyCommand"
        assert spec.serializer(DummyCfg()) == {"value": 3}


class TestMotionRsiRegistration:
    """`MotionCommandCfg` stays native, with its reset jitter traced from mjlab's math."""

    class MotionCommandCfg:
        # mjlab's play override: pose/velocity cleared, joint jitter kept.
        entity_name = "robot"
        pose_range: dict = {}
        velocity_range: dict = {}
        joint_position_range = (-0.1, 0.1)

    def test_the_builtin_binding_carries_the_jitter_graph(self):
        from mjswan.envs.mdp.commands import _motion_rsi_trace

        spec = _custom_registry["MotionCommandCfg"]
        assert spec.ts_name == "TrackingCommand"
        assert spec.reset_trace is _motion_rsi_trace

    def test_a_joint_jitter_alone_is_traced(self):
        pytest.importorskip("mjlab")
        from mjswan.envs.mdp.commands import _motion_rsi_trace, motion_rsi_offset

        func, params = _motion_rsi_trace(self.MotionCommandCfg())
        assert func is motion_rsi_offset
        assert params["joint_position_range"] == (-0.1, 0.1)
        assert params["asset_cfg"].name == "robot"

    def test_a_cfg_that_jitters_nothing_has_no_graph(self):
        pytest.importorskip("mjlab")
        from mjswan.envs.mdp.commands import _motion_rsi_trace

        class MotionCommandCfg:
            pose_range: dict = {}
            velocity_range: dict = {}
            joint_position_range = (0.0, 0.0)

        assert _motion_rsi_trace(MotionCommandCfg()) is None


class TestMotionGhost:
    """The ghost mjlab's `MotionCommand._debug_vis_impl` draws, carried to the browser."""

    class MotionCommandCfg:
        debug_vis = True

        class viz:
            mode = "ghost"
            ghost_color = (0.2, 0.4, 0.6, 0.8)

    def test_debug_vis_and_ghost_color_reach_the_browser(self):
        from mjswan.envs.mdp.commands import serialize_motion_command

        data = serialize_motion_command(self.MotionCommandCfg())
        assert data["debug_vis"] is True
        assert data["ghost_color"] == [0.2, 0.4, 0.6, 0.8]

    def test_debug_vis_defaults_off_as_mjlabs_does(self):
        from mjswan.envs.mdp.commands import serialize_motion_command

        class MotionCommandCfg:
            anchor_body_name = "torso_link"

        assert serialize_motion_command(MotionCommandCfg())["debug_vis"] is False

    def test_viz_mode_reaches_the_browser(self):
        from mjswan.envs.mdp.commands import serialize_motion_command

        class MotionCommandCfg:
            debug_vis = True

            class viz:
                mode = "frames"

        assert serialize_motion_command(MotionCommandCfg())["viz_mode"] == "frames"
        assert serialize_motion_command(self.MotionCommandCfg())["viz_mode"] == "ghost"

    def test_mjlabs_own_tracking_task_shows_the_ghost(self):
        pytest.importorskip("mjlab")
        from mjlab.tasks.tracking.config.g1.env_cfgs import (
            unitree_g1_flat_tracking_env_cfg,
        )

        from mjswan.envs.mdp.commands import serialize_motion_command

        motion = unitree_g1_flat_tracking_env_cfg(play=True).commands["motion"]
        data = serialize_motion_command(motion)
        assert data["debug_vis"] is True
        assert data["ghost_color"] == list(motion.viz.ghost_color)


class TestMotionResetFrame:
    """Which frame a reset's first step observes: mjlab's one past it, unless held."""

    def test_mjlabs_command_leaves_it_out(self):
        from mjswan.envs.mdp.commands import serialize_motion_command

        class MotionCommandCfg:
            anchor_body_name = "torso_link"

        assert "hold_reset_frame" not in serialize_motion_command(MotionCommandCfg())

    def test_a_cfg_that_holds_the_frame_says_so(self):
        from mjswan.envs.mdp.commands import serialize_motion_command

        class MotionCommandCfg:
            hold_reset_frame = True

        assert serialize_motion_command(MotionCommandCfg())["hold_reset_frame"] is True

    @staticmethod
    def _entry(build, **params):
        from types import SimpleNamespace

        from mjswan.build.mdp.command import serialize_command
        from mjswan.managers.command_manager import CommandTermConfig

        commands = {} if build is None else {"motion": SimpleNamespace(build=build)}
        env = SimpleNamespace(cfg=SimpleNamespace(commands=commands))
        cmd = CommandTermConfig(term_name="TrackingCommand", params=params)
        return serialize_command("motion", cmd, env, Path())

    @staticmethod
    def _term(advance):
        torch = pytest.importorskip("torch")

        class Term:
            def __init__(self, env):
                self.time_steps = torch.zeros(1, dtype=torch.long)
                self.time_left = torch.zeros(1)

            def compute(self, dt):
                self.time_left -= dt
                assert (self.time_left > 0).all(), "the probe resampled"
                self.time_steps += advance(dt)

        return Term

    def test_a_term_that_steps_after_a_reset_leaves_it_out(self):
        assert "hold_reset_frame" not in self._entry(self._term(lambda dt: 1))

    def test_a_term_that_advances_only_where_time_passes_is_told_from_what_it_does(
        self,
    ):
        assert self._entry(self._term(lambda dt: int(dt > 0)))["hold_reset_frame"]

    def test_the_configs_own_word_is_taken_without_running_the_term(self):
        def build(env):
            raise AssertionError("built")

        assert self._entry(build, hold_reset_frame=True)["hold_reset_frame"] is True

    def test_a_command_the_trace_env_does_not_have_is_taken_to_step(self):
        assert "hold_reset_frame" not in self._entry(None)

    def test_a_term_that_cannot_be_run_warns_and_is_taken_to_step(self):
        def build(env):
            raise RuntimeError("no clip")

        with pytest.warns(RuntimeWarning, match="hold_reset_frame = True"):
            assert "hold_reset_frame" not in self._entry(build)


class TestVelocityViz:
    """The drawing restated from mjlab's `_debug_vis_impl`, pinned against its source.

    A drift in scale, axis, or source field still draws a plausible arrow, pointing
    at the wrong thing.
    """

    class UniformVelocityCommandCfg:
        entity_name = "robot"

        class viz:
            z_offset = 0.2
            scale = 0.5

    def _viz(self) -> list:
        return _custom_registry["UniformVelocityCommandCfg"].viz(
            self.UniformVelocityCommandCfg()
        )

    def test_velocity_draws_mjlabs_four_arrows(self):
        primitives = self._viz()
        assert [p["shape"] for p in primitives] == ["arrow"] * 4
        # Commanded pair reads the term's state; actual pair reads the entity.
        assert [p["vector"].get("state") for p in primitives[:2]] == [
            "vel_command_b"
        ] * 2
        assert [p["vector"].get("field") for p in primitives[2:]] == [
            "root_link_lin_vel_b",
            "root_link_ang_vel_b",
        ]
        # Linear arrows take xy, angular arrows take z alone.
        assert primitives[0]["vector"]["components"] == [0, 1, None]
        assert primitives[1]["vector"]["components"] == [None, None, 2]

    def test_velocity_scales_base_and_vector_as_mjlab_does(self):
        """mjlab scales `([0, 0, z_offset] + v) * scale`, so the base rises too."""
        primitive = self._viz()[0]
        assert primitive["origin"] == {"const": [0.0, 0.0, 0.1]}
        assert primitive["vector"]["scale"] == 0.5
        assert primitive["frame"]["entity"] == "robot"

    def test_a_binding_without_viz_draws_nothing(self):
        """mjswan draws nothing it was not told to, whatever the class is called."""
        from mjswan.mjlab.command import _adapt_command_cfg

        class CustomCommandCfg:
            debug_vis = True

        register_command(
            "CustomCommandCfg",
            CommandBinding(state_fields=["target"], command_field="target"),
        )
        try:
            pending = _adapt_command_cfg(CustomCommandCfg()).pending_trace
        finally:
            _custom_registry.pop("CustomCommandCfg", None)
        assert pending is not None
        assert pending.viz is None
