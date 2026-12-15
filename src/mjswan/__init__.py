"""mjswan: Browser-based MuJoCo Playground

Interactive MuJoCo simulations with ONNX policies running entirely in the browser.
"""

import os

from ._version import __version__ as __version__

os.environ.setdefault("MUJOCO_GL", "disable")

from .app import MjswanApp
from .builder import Builder
from .envs.mdp import MdpBinding
from .envs.mdp.actions import (
    ActionTermCfg,
    JointEffortActionCfg,
    JointPositionActionCfg,
)
from .envs.mdp.commands import ui_command, velocity_command
from .envs.mdp.events import EventBinding, register_event
from .envs.mdp.observations import ObservationBinding, register_observation
from .envs.mdp.terminations import TerminationBinding, register_termination
from .managers.action_manager import ActionBinding, register_action, register_actuator
from .managers.command_manager import (
    Button,
    ButtonConfig,
    Checkbox,
    CheckboxConfig,
    CommandBinding,
    CommandInput,
    CommandTermConfig,
    CommandUiConfig,
    Slider,
    SliderConfig,
    SliderRangeConfig,
    register_command,
)
from .managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from .managers.termination_manager import TerminationTermCfg
from .mdp import MdpConfig, TerminationDefault
from .mjlab.env import build_single_entity_trace_env
from .motion import MotionConfig, MotionHandle
from .policy import PolicyConfig, PolicyHandle
from .project import ProjectConfig, ProjectHandle
from .scene import SceneConfig, SceneHandle
from .skin import (
    MatchByPosition,
    ModelledSkinConfig,
    SkinConfig,
    SkinHandle,
    SolidShading,
    SpringChain,
    SpringCollider,
    ToonShading,
)
from .splat import SplatConfig, SplatHandle
from .viewer import MuscleConfig, ViewerConfig

__all__ = [
    # Builder and App
    "Builder",
    "MjswanApp",
    # Handles
    "ProjectHandle",
    "SceneHandle",
    "SplatHandle",
    "SkinHandle",
    "PolicyHandle",
    "MotionHandle",
    # Configs
    "ProjectConfig",
    "SceneConfig",
    "ViewerConfig",
    "MuscleConfig",
    "SkinConfig",
    "ModelledSkinConfig",
    "MatchByPosition",
    "SpringChain",
    "SpringCollider",
    "ToonShading",
    "SolidShading",
    "SplatConfig",
    "PolicyConfig",
    "MdpConfig",
    "TerminationDefault",
    "MotionConfig",
    # MDP bindings (mjlab-name → browser impl)
    "MdpBinding",
    "ObservationBinding",
    "register_observation",
    "EventBinding",
    "register_event",
    "TerminationBinding",
    "register_termination",
    "ActionBinding",
    "register_action",
    "register_actuator",
    # MDP config (mjlab-compatible)
    "ObservationGroupCfg",
    "ObservationTermCfg",
    "ActionTermCfg",
    "JointPositionActionCfg",
    "JointEffortActionCfg",
    "TerminationTermCfg",
    # Commands
    "Slider",
    "SliderConfig",
    "SliderRangeConfig",
    "Button",
    "ButtonConfig",
    "Checkbox",
    "CheckboxConfig",
    "CommandInput",
    "CommandTermConfig",
    "CommandBinding",
    "CommandUiConfig",
    "register_command",
    "ui_command",
    "velocity_command",
    # ONNX tracing
    "build_single_entity_trace_env",
]
