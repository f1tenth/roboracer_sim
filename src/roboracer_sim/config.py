"""Typed host-side configuration for RoboRacer environments.

The configuration objects are deliberately ordinary frozen dataclasses.  They are
created outside JAX transformations and describe the static shape of a compiled
environment (track, backend, observation layout, and control decimation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, Literal

Backend = Literal["auto", "mjx", "warp"]
ObservationMode = Literal["state", "rgb", "depth", "rgbd"]
ActionMode = Literal["normalized", "physical"]
ResetMode = Literal["authored", "road_randomized"]
LapTimeRewardMode = Literal["episode_fraction", "reference_ratio"]

# A finite cap keeps the inverse-time completion impulse statically bounded for
# safety-weight validation and prevents an unrealistically short lap from
# dominating an update.
REFERENCE_LAP_TIME_RATIO_CAP = 1.5


def _positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")


def _nonnegative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")


def _integer(name: str, value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}, got {value!r}")


@dataclass(frozen=True, slots=True)
class VehicleConfig:
    """Static vehicle and integration parameters."""

    physics_timestep: float = 0.002
    control_decimation: int = 10
    steering_limit: float = 0.38
    minimum_target_speed: float = -2.0
    maximum_target_speed: float = 5.0
    wheelbase: float = 0.48
    track_width: float = 0.44
    wheel_radius: float = 0.10
    settling_steps: int = 100
    spawn_xy_noise: float = 0.05
    spawn_yaw_noise: float = 0.03
    rolling_resistance_scale: float = 1.0

    def __post_init__(self) -> None:
        _positive("physics_timestep", self.physics_timestep)
        _integer("control_decimation", self.control_decimation, minimum=1)
        _positive("steering_limit", self.steering_limit)
        if not math.isfinite(self.minimum_target_speed) or not math.isfinite(
            self.maximum_target_speed
        ):
            raise ValueError("target speed limits must be finite")
        _positive("maximum_target_speed", self.maximum_target_speed)
        if self.minimum_target_speed >= self.maximum_target_speed:
            raise ValueError("minimum_target_speed must be below maximum_target_speed")
        _positive("wheelbase", self.wheelbase)
        _positive("track_width", self.track_width)
        _positive("wheel_radius", self.wheel_radius)
        _integer("settling_steps", self.settling_steps, minimum=0)
        _nonnegative("spawn_xy_noise", self.spawn_xy_noise)
        _nonnegative("spawn_yaw_noise", self.spawn_yaw_noise)
        _nonnegative("rolling_resistance_scale", self.rolling_resistance_scale)

    @property
    def control_timestep(self) -> float:
        return self.physics_timestep * self.control_decimation


@dataclass(frozen=True, slots=True)
class TrackConfig:
    """Track selection and search configuration.

    ``track`` accepts a registered ID, a bundle path, or a programmatic TrackSpec.
    It is intentionally typed as ``Any`` to avoid importing the optional track
    implementation while configuration objects are being deserialized.
    """

    track: Any = "flat_debug"
    search_paths: tuple[Path, ...] = ()
    projection_window: int = 24
    projection_reach_scale: float = 2.0
    projection_continuity_slack: float = 0.05
    maximum_progress_speed_scale: float = 3.0

    def __post_init__(self) -> None:
        _integer("projection_window", self.projection_window, minimum=2)
        _positive("projection_reach_scale", self.projection_reach_scale)
        _nonnegative("projection_continuity_slack", self.projection_continuity_slack)
        _positive("maximum_progress_speed_scale", self.maximum_progress_speed_scale)
        object.__setattr__(
            self,
            "search_paths",
            tuple(Path(path).expanduser() for path in self.search_paths),
        )


def _finite_interval(
    name: str,
    value: tuple[float, float],
    *,
    minimum: float,
    maximum: float,
) -> tuple[float, float]:
    """Validate and normalize a closed finite interval."""

    try:
        interval = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a two-value interval") from exc
    if len(interval) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    lower, upper = interval
    if any(isinstance(item, bool) for item in interval):
        raise ValueError(f"{name} values must be finite numbers")
    try:
        finite = math.isfinite(lower) and math.isfinite(upper)
    except TypeError as exc:
        raise ValueError(f"{name} values must be finite numbers") from exc
    if not finite:
        raise ValueError(f"{name} values must be finite numbers")
    if lower > upper:
        raise ValueError(f"{name} lower bound must not exceed its upper bound")
    if lower < minimum or upper > maximum:
        raise ValueError(f"{name} must lie within [{minimum}, {maximum}]")
    return float(lower), float(upper)


@dataclass(frozen=True, slots=True)
class ResetConfig:
    """Controller-free initial-state sampling configuration.

    Road-randomized offsets are expressed in the local reference frame.
    Positive lateral fractions point along the authored lateral axis (left),
    while corridor and contact margins are measured in metres.
    """

    mode: ResetMode = "authored"
    authored_spawn_index: int | None = None
    reference_fraction_start: float = 0.0
    reference_fraction_span: float = 1.0
    lateral_offset_fraction_range: tuple[float, float] = (-0.35, 0.35)
    heading_error_range: tuple[float, float] = (-0.20, 0.20)
    corridor_edge_margin: float = 0.05
    contact_margin: float = 0.005

    def __post_init__(self) -> None:
        if self.mode not in ("authored", "road_randomized"):
            raise ValueError(f"unsupported reset mode: {self.mode!r}")
        if self.authored_spawn_index is not None:
            _integer("authored_spawn_index", self.authored_spawn_index, minimum=0)
            if self.mode != "authored":
                raise ValueError(
                    "authored_spawn_index is only valid when reset mode is 'authored'"
                )
        try:
            start_is_finite = math.isfinite(self.reference_fraction_start)
        except TypeError as exc:
            raise ValueError("reference_fraction_start must be finite") from exc
        if isinstance(self.reference_fraction_start, bool) or not start_is_finite:
            raise ValueError("reference_fraction_start must be finite")
        if not 0.0 <= self.reference_fraction_start < 1.0:
            raise ValueError("reference_fraction_start must lie in [0, 1)")
        try:
            span_is_finite = math.isfinite(self.reference_fraction_span)
        except TypeError as exc:
            raise ValueError("reference_fraction_span must be finite") from exc
        if isinstance(self.reference_fraction_span, bool) or not span_is_finite:
            raise ValueError("reference_fraction_span must be finite")
        if not 0.0 < self.reference_fraction_span <= 1.0:
            raise ValueError("reference_fraction_span must lie in (0, 1]")
        lateral_range = _finite_interval(
            "lateral_offset_fraction_range",
            self.lateral_offset_fraction_range,
            minimum=-1.0,
            maximum=1.0,
        )
        heading_range = _finite_interval(
            "heading_error_range",
            self.heading_error_range,
            minimum=-0.5 * math.pi,
            maximum=0.5 * math.pi,
        )
        if heading_range[0] <= -0.5 * math.pi or heading_range[1] >= 0.5 * math.pi:
            raise ValueError("heading_error_range must lie strictly within (-pi/2, pi/2)")
        for name in ("corridor_edge_margin", "contact_margin"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise ValueError(f"{name} must be finite and non-negative")
            try:
                _nonnegative(name, value)
            except TypeError as exc:
                raise ValueError(f"{name} must be finite and non-negative") from exc
        object.__setattr__(
            self,
            "reference_fraction_start",
            float(self.reference_fraction_start),
        )
        object.__setattr__(
            self,
            "reference_fraction_span",
            float(self.reference_fraction_span),
        )
        object.__setattr__(self, "lateral_offset_fraction_range", lateral_range)
        object.__setattr__(self, "heading_error_range", heading_range)


@dataclass(frozen=True, slots=True)
class ObservationConfig:
    """Observation layout and Warp camera configuration."""

    mode: ObservationMode = "state"
    width: int = 128
    height: int = 128
    camera: str = "first_person"
    include_proprioception: bool = True
    lookahead_distances: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
    depth_max: float = 30.0
    include_track_phase: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"state", "rgb", "depth", "rgbd"}:
            raise ValueError(f"unsupported observation mode: {self.mode!r}")
        _integer("width", self.width, minimum=1)
        _integer("height", self.height, minimum=1)
        if not self.camera:
            raise ValueError("camera name cannot be empty")
        if not self.lookahead_distances:
            raise ValueError("lookahead_distances cannot be empty")
        if any(
            not math.isfinite(distance) or distance < 0 for distance in self.lookahead_distances
        ):
            raise ValueError("lookahead distances must be finite and non-negative")
        _positive("depth_max", self.depth_max)


@dataclass(frozen=True, slots=True)
class ActionConfig:
    """Policy action representation."""

    mode: ActionMode = "normalized"

    def __post_init__(self) -> None:
        if self.mode not in {"normalized", "physical"}:
            raise ValueError(f"unsupported action mode: {self.mode!r}")


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Dimensionless reward component weights.

    Dense terms are normalized by track width or track length.  Lap-time reward
    is emitted only on a valid lap completion, preventing an early-crash exploit.
    """

    # A complete, valid lap contributes ``progress`` in dense shaping.  Keep
    # this large enough that target-speed forward motion is immediately
    # preferable to the low-speed local optimum seen with the original 10/0.2
    # progress/speed-tracking balance.
    progress: float = 15.0
    cross_track: float = 0.40
    # Bound the dense squared corridor error.  Catastrophic departures are
    # handled separately by off-road and terminal impulses.
    cross_track_cost_clip: float = 1.0
    heading: float = 0.20
    # Potential-based correction credit.  Each underlying error cost is clipped
    # to [0, 1], so these weights are also exact per-step reward bounds.
    lateral_error_improvement: float = 0.50
    heading_error_improvement: float = 0.25
    speed_tracking: float = 1.0
    lap_completion: float = 5.0
    lap_time: float = 2.0
    lap_time_mode: LapTimeRewardMode = "episode_fraction"
    offroad: float = 1.0
    offroad_termination: float = 20.0
    reverse: float = 2.0
    stall: float = 0.10
    slip: float = 0.02
    action_rate: float = 0.002
    # Jerk shaping is deliberately disabled until the vehicle is lapping.  When
    # enabled, the physical jerk is normalized and clipped before this weight is
    # applied so contact impulses cannot dominate the racing objective.
    jerk: float = 0.0
    jerk_scale: float = 50.0
    jerk_clip: float = 4.0
    collision: float = 20.0
    rollover: float = 20.0
    unrecoverable: float = 20.0

    @classmethod
    def lap_time_focused(cls) -> RewardConfig:
        """Return a pure-RL preset centered on valid lap completion and time."""

        return cls(
            progress=5.0,
            cross_track=0.15,
            heading=0.10,
            lateral_error_improvement=0.20,
            heading_error_improvement=0.10,
            speed_tracking=0.0,
            lap_completion=10.0,
            lap_time=40.0,
            lap_time_mode="reference_ratio",
            offroad=2.0,
            offroad_termination=100.0,
            collision=100.0,
            rollover=100.0,
            unrecoverable=100.0,
        )

    def __post_init__(self) -> None:
        if self.lap_time_mode not in {"episode_fraction", "reference_ratio"}:
            raise ValueError(f"unsupported lap_time_mode: {self.lap_time_mode!r}")
        for name in self.__dataclass_fields__:
            if name == "lap_time_mode":
                continue
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"reward weight {name} must be finite and non-negative")
        _positive("jerk_scale", self.jerk_scale)
        _positive("jerk_clip", self.jerk_clip)
        _positive("cross_track_cost_clip", self.cross_track_cost_clip)
        lap_time_bonus_bound = self.lap_time * (
            REFERENCE_LAP_TIME_RATIO_CAP if self.lap_time_mode == "reference_ratio" else 1.0
        )
        maximum_single_step_bonus = (
            0.5 * self.progress
            + self.lateral_error_improvement
            + self.heading_error_improvement
            + self.lap_completion
            + lap_time_bonus_bound
        )
        terminal_penalties = (
            self.collision,
            self.rollover,
            self.offroad_termination,
            self.unrecoverable,
        )
        if any(value <= maximum_single_step_bonus for value in terminal_penalties):
            raise ValueError(
                "terminal safety penalties must dominate every possible single-step bonus"
            )


@dataclass(frozen=True, slots=True)
class EpisodeConfig:
    """Timed-session and safety termination parameters."""

    duration_seconds: float = 120.0
    offroad_grace_seconds: float = 2.0
    rollover_up_z: float = 0.35
    minimum_progress_speed: float = 0.05

    def __post_init__(self) -> None:
        _positive("duration_seconds", self.duration_seconds)
        _positive("offroad_grace_seconds", self.offroad_grace_seconds)
        if not math.isfinite(self.rollover_up_z) or not 0 < self.rollover_up_z < 1:
            raise ValueError("rollover_up_z must lie strictly between zero and one")
        _nonnegative("minimum_progress_speed", self.minimum_progress_speed)


@dataclass(frozen=True, slots=True)
class ReplayConfig:
    """Completed-rollout recording configuration."""

    enabled: bool = False
    root: Path = Path("artifacts/rollouts")
    chunk_size: int = 512
    policy_name: str = "unconfigured"

    def __post_init__(self) -> None:
        _integer("chunk_size", self.chunk_size, minimum=1)
        if not self.policy_name:
            raise ValueError("policy_name cannot be empty")
        object.__setattr__(self, "root", Path(self.root).expanduser())


@dataclass(frozen=True, slots=True)
class EnvConfig:
    """Complete static environment configuration."""

    backend: Backend = "auto"
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    reset: ResetConfig = field(default_factory=ResetConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    warp_batch_size: int = 1

    def __post_init__(self) -> None:
        if self.backend not in {"auto", "mjx", "warp"}:
            raise ValueError(f"unsupported backend: {self.backend!r}")
        _integer("warp_batch_size", self.warp_batch_size, minimum=1)
        resolved = self.resolved_backend
        if self.observation.mode == "state" and resolved != "mjx":
            raise ValueError("state observations use the MJX backend")
        if self.observation.mode != "state" and resolved != "warp":
            raise ValueError("image observations require the Warp backend")

    @property
    def resolved_backend(self) -> Literal["mjx", "warp"]:
        if self.backend == "auto":
            return "mjx" if self.observation.mode == "state" else "warp"
        return self.backend

    @property
    def max_steps(self) -> int:
        return max(
            1,
            math.ceil(self.episode.duration_seconds / self.vehicle.control_timestep),
        )
