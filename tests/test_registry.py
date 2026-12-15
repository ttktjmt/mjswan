"""The ``register_*`` registries: a registration no term looks up is reported once, after
a build, with the lookup it was likely meant for."""

from __future__ import annotations

import warnings

import pytest

from mjswan.managers import registry as registry_module
from mjswan.managers.registry import Registry, resolve, warn_unused


@pytest.fixture
def isolated(monkeypatch):
    """Registries made in the test, apart from the process's own."""
    monkeypatch.setattr(registry_module, "_REGISTRIES", [])


def test_a_registration_no_term_looked_up_warns_once(isolated):
    actuators = Registry("register_actuator", "by an actuator config's class name")
    actuators["UnitreeActuator"] = object()

    assert actuators.lookup("UnitreeActuatorCfg") is None
    with pytest.warns(RuntimeWarning) as record:
        warn_unused()

    (warning,) = record
    assert str(warning.message) == (
        "mjswan.register_actuator('UnitreeActuator', ...) is unused: no term of this "
        "build or an earlier one looked it up (by an actuator config's class name). "
        "Did you mean 'UnitreeActuatorCfg'? If it is meant for a later build, register "
        "it after this one."
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_unused()


def test_a_registration_a_term_looked_up_is_not_reported(isolated):
    actions = Registry("register_action", "by an action config's class name")
    binding = object()
    actions["HeldJointPositionActionCfg"] = binding

    assert actions.lookup("HeldJointPositionActionCfg") is binding
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_unused()


def test_an_earlier_builds_lookup_counts(isolated):
    # The registries are the process's: a name one build used is not reported by the
    # next, which has no such term.
    commands = Registry("register_command", "by a command config's class name")
    commands["LiftingCommandCfg"] = object()
    commands.lookup("LiftingCommandCfg")
    warn_unused()

    commands.lookup("UniformVelocityCommandCfg")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_unused()


def test_mjswans_own_registrations_are_not_reported_until_replaced(isolated):
    commands = Registry("register_command", "by a command config's class name")
    commands.builtin("MotionCommandCfg", object())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_unused()
    commands["MotionCommandCfg"] = object()
    with pytest.warns(RuntimeWarning, match=r"register_command\('MotionCommandCfg'"):
        warn_unused()


def test_resolve_looks_up_the_function_then_the_term_name(isolated):
    class Binding:
        pass

    def joint_pos(env):
        return env

    observations = Registry("register_observation", "by function name, else its own")
    by_term = observations["arm_pos"] = object()

    assert resolve(joint_pos, "arm_pos", observations, Binding) is by_term
    by_function = observations["joint_pos"] = object()
    assert resolve(joint_pos, "arm_pos", observations, Binding) is by_function
    bound = Binding()
    assert resolve(bound, "arm_pos", observations, Binding) is bound
    assert resolve(len, None, observations, Binding) is len
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_unused()


def test_a_build_reports_a_registration_it_left_unused(
    build_manifest, minimal_model, tmp_path, monkeypatch
):
    from mjswan import Builder
    from mjswan.managers.action_manager import _actuator_registry

    monkeypatch.setattr(_actuator_registry, "_warned", set())
    monkeypatch.setitem(_actuator_registry, "UnitreeActuator", lambda a, cmd: cmd.vel)
    builder = Builder()
    builder.add_project("Robots").add_scene("Ball", model=minimal_model)

    with pytest.warns(RuntimeWarning, match=r"register_actuator\('UnitreeActuator'"):
        build_manifest(builder, tmp_path / "dist")
