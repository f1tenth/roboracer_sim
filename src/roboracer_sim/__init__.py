"""RoboRacer accelerated simulation, racing tasks, and local replay."""

import contextlib as _contextlib
import io as _io

# MuJoCo MJX prints "Failed to import warp" on import whenever its optional
# NVIDIA Warp backend is not installed (every CPU-only setup). That backend is
# only used with the `cuda` extra, so import MJX once here with the notice hushed.
try:
    with _contextlib.redirect_stdout(_io.StringIO()):
        import mujoco.mjx  # noqa: F401
except ImportError:  # pragma: no cover - mujoco-mjx is a hard dependency
    pass

from .config import (
    ActionConfig,
    EnvConfig,
    EpisodeConfig,
    LidarConfig,
    ObservationConfig,
    ReplayConfig,
    ResetConfig,
    ResetMode,
    RewardConfig,
    RoadHeadingMode,
    TrackConfig,
    VehicleConfig,
    WarpExecutionConfig,
    WarpGraphMode,
)
from .env_types import (
    AutoResetInfo,
    EnvState,
    RewardTerms,
    StepInfo,
    TerminationCode,
    TruncationCode,
    VisionObservation,
)
from .factory import make
from .tracks import TrackSpec, list_tracks, load_track

__all__ = [
    "ActionConfig",
    "AutoResetInfo",
    "EnvConfig",
    "EnvState",
    "EpisodeConfig",
    "LidarConfig",
    "ObservationConfig",
    "ReplayConfig",
    "ResetConfig",
    "ResetMode",
    "RoadHeadingMode",
    "RewardConfig",
    "RewardTerms",
    "StepInfo",
    "TrackConfig",
    "TrackSpec",
    "TerminationCode",
    "TruncationCode",
    "VehicleConfig",
    "VisionObservation",
    "WarpExecutionConfig",
    "WarpGraphMode",
    "list_tracks",
    "load_track",
    "make",
]
