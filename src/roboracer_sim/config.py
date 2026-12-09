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
ArrayBackend = Literal["numpy", "jax"]
ProprioceptionLayout = Literal["legacy", "sim_to_real"]
ActionMode = Literal["normalized", "physical"]
ResetMode = Literal["authored", "road_randomized"]
RoadHeadingMode = Literal["forward", "bidirectional"]
LapTimeRewardMode = Literal["episode_fraction", "reference_ratio", "average_speed"]
WarpGraphMode = Literal["warp", "warp_staged", "warp_staged_ex"]

# A finite cap prevents an unrealistically short or numerically tiny lap time
# from producing an unbounded inverse-time completion impulse.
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
    # The RoboRacer car (model v2, roboracer_car_v2): servo limit 0.4189 rad,
    # 0.325 m wheelbase, 0.226 m track, 0.048 m tyres. ``body_scale`` scales
    # every other chassis dimension (body, mounts, cameras, collision box).
    steering_limit: float = 0.4189
    minimum_target_speed: float = -2.0
    maximum_target_speed: float = 5.0
    wheelbase: float = 0.325
    track_width: float = 0.226
    wheel_radius: float = 0.048
    body_scale: float = 1.0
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
        _positive("body_scale", self.body_scale)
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
    # Load the trackside props saved for the map (roboracer_sim.props) with it.
    props: bool = True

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
    # Appended after the original fields to preserve positional construction.
    # Authored sector curricula may start partway around a circuit.  The next
    # ordered checkpoint may emit one-shot curriculum credit, but official lap
    # validity remains disabled until the first clean forward start crossing.
    defer_task_until_start: bool = False
    # Road-randomized resets normally face along increasing reference
    # progress. ``bidirectional`` samples the forward or reverse tangent with
    # equal probability before applying the bounded local heading error.
    road_heading_mode: RoadHeadingMode = "forward"

    def __post_init__(self) -> None:
        if self.mode not in ("authored", "road_randomized"):
            raise ValueError(f"unsupported reset mode: {self.mode!r}")
        if self.road_heading_mode not in ("forward", "bidirectional"):
            raise ValueError(f"unsupported road heading mode: {self.road_heading_mode!r}")
        if self.road_heading_mode != "forward" and self.mode != "road_randomized":
            raise ValueError("bidirectional road headings require reset mode 'road_randomized'")
        if self.authored_spawn_index is not None:
            _integer("authored_spawn_index", self.authored_spawn_index, minimum=0)
            if self.mode != "authored":
                raise ValueError(
                    "authored_spawn_index is only valid when reset mode is 'authored'"
                )
        if not isinstance(self.defer_task_until_start, bool):
            raise ValueError("defer_task_until_start must be a boolean")
        if self.defer_task_until_start and self.mode != "authored":
            raise ValueError(
                "defer_task_until_start is only valid when reset mode is 'authored'"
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
    # ``legacy`` preserves the original 15-value fixed-track actor input.
    # ``sim_to_real`` exposes only signals available from a depth camera, IMU,
    # the previous command, and a local route provider.
    proprioception_layout: ProprioceptionLayout = "legacy"
    route_waypoint_distances: tuple[float, float] = (1.5, 3.5)
    lookahead_distances: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
    depth_min: float = 0.1
    depth_max: float = 30.0
    include_track_phase: bool = True
    # The functional Warp environment remains device-resident in JAX mode.
    # NumPy preserves the original array-at-the-boundary public behavior while
    # the opaque functional state stays on the accelerator.
    array_backend: ArrayBackend = "numpy"

    def __post_init__(self) -> None:
        if self.mode not in {"state", "rgb", "depth", "rgbd"}:
            raise ValueError(f"unsupported observation mode: {self.mode!r}")
        if self.array_backend not in {"numpy", "jax"}:
            raise ValueError(f"unsupported observation array backend: {self.array_backend!r}")
        if self.proprioception_layout not in {"legacy", "sim_to_real"}:
            raise ValueError(
                f"unsupported proprioception layout: {self.proprioception_layout!r}"
            )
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
        try:
            route_distances = tuple(self.route_waypoint_distances)
        except TypeError as exc:
            raise ValueError(
                "route_waypoint_distances must contain near and far distances"
            ) from exc
        if len(route_distances) != 2:
            raise ValueError("route_waypoint_distances must contain exactly two values")
        near, far = route_distances
        if any(isinstance(distance, bool) for distance in route_distances):
            raise ValueError("route waypoint distances must be finite and positive")
        try:
            distances_are_valid = all(
                math.isfinite(distance) and distance > 0.0 for distance in route_distances
            )
        except TypeError as exc:
            raise ValueError("route waypoint distances must be finite and positive") from exc
        if not distances_are_valid:
            raise ValueError("route waypoint distances must be finite and positive")
        if near >= far:
            raise ValueError("far route waypoint distance must exceed near distance")
        object.__setattr__(
            self,
            "route_waypoint_distances",
            (float(near), float(far)),
        )
        _positive("depth_min", self.depth_min)
        _positive("depth_max", self.depth_max)
        if self.depth_min >= self.depth_max:
            raise ValueError("depth_min must be below depth_max")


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
    # Fraction of the corridor half-width with no absolute lateral cost.  Zero
    # preserves the original centerline-tracking semantics.  Values above zero
    # turn the term into a boundary-margin hinge whose cost reaches one at the
    # authored corridor edge.
    cross_track_deadzone_fraction: float = 0.0
    heading: float = 0.20
    # Potential-based correction credit.  Each underlying error cost is clipped
    # to [0, 1], so these weights are also exact per-step reward bounds.
    lateral_error_improvement: float = 0.50
    heading_error_improvement: float = 0.25
    speed_tracking: float = 1.0
    # Ordered checkpoint and start-line potentials are event based.  The racing
    # core claws checkpoint credit back when an attempt is abandoned, so these
    # terms cannot be farmed by repeatedly crossing a subset of the course.
    checkpoint_progress: float = 0.0
    # Interpret ``checkpoint_progress`` as total potential for all ordered
    # checkpoints rather than a per-gate weight.  This removes a track-count
    # bias when a learner is continued across circuits with different numbers
    # of gates.  Existing presets retain their per-gate interpretation.
    normalize_checkpoint_progress: bool = False
    lap_arming: float = 0.0
    lap_invalidation: float = 0.0
    lap_completion: float = 5.0
    lap_time: float = 2.0
    lap_time_mode: LapTimeRewardMode = "episode_fraction"
    # Global speed scale used only by ``average_speed`` completion scoring.  It
    # deliberately does not depend on a track's authored target-speed profile.
    lap_speed_normalization: float = 5.0
    offroad: float = 1.0
    offroad_termination: float = 20.0
    reverse: float = 2.0
    stall: float = 0.10
    # Zero preserves the legacy EpisodeConfig.minimum_progress_speed threshold.
    # Positive values define a smooth squared speed-deficit cost below this
    # forward speed.
    stall_speed: float = 0.0
    slip: float = 0.02
    slip_cost_clip: float = 4.0
    # Wheel-weighted off-road exposure is sticky within an attempted circuit.
    # Brief shoulder contact is tolerated, while a cut invalidates its lap and
    # checkpoint potential before the longer safety termination grace expires.
    lap_offroad_exposure_limit: float = 0.25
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

    @classmethod
    def course_completion_focused(cls) -> RewardConfig:
        """Return a pure-PPO preset that first teaches valid course completion.

        Target-speed tracking is deliberately disabled.  Dense Frenet terms
        remain small stabilizers.  Signed forward progress supplies a usable
        dense gradient, while ordered checkpoint potential, a clean start
        boundary, and valid completion make finishing the full course much
        more valuable than repeatedly making partial attempts.
        """

        return cls(
            progress=100.0,
            cross_track=5.0,
            heading=1.0,
            lateral_error_improvement=5.0,
            heading_error_improvement=2.0,
            speed_tracking=0.0,
            checkpoint_progress=5.0,
            lap_arming=5.0,
            lap_invalidation=1.0,
            lap_completion=100.0,
            lap_time=0.0,
            lap_time_mode="reference_ratio",
            offroad=2.0,
            offroad_termination=15.0,
            reverse=2.0,
            stall=0.25,
            stall_speed=1.0,
            slip=0.005,
            slip_cost_clip=4.0,
            action_rate=0.0001,
            collision=50.0,
            rollover=50.0,
            unrecoverable=50.0,
        )

    @classmethod
    def traversability_focused(cls, *, lap_time: float = 0.0) -> RewardConfig:
        """Return the sim-to-real, terrain-general course-completion preset.

        The actor is rewarded for locally safe signed physical progress across
        the whole corridor, rather than for following its centerline or an
        authored speed profile.  Dense progress resumes after a car rejoins;
        whole-attempt validity gates only ordered checkpoint and lap credit.
        The ordered checkpoints on any track share five units of telescoping
        potential in total.  A valid completion contributes 25 units plus
        ``lap_time`` times achieved average speed normalized by a global 5 m/s
        scale.  Passing ``lap_time=0`` is the completion-first curriculum stage;
        increasing it later adds speed pressure without changing any dense term.
        """

        return cls(
            progress=40.0,
            cross_track=0.25,
            cross_track_deadzone_fraction=0.55,
            heading=0.25,
            lateral_error_improvement=2.0,
            heading_error_improvement=1.0,
            speed_tracking=0.0,
            checkpoint_progress=5.0,
            normalize_checkpoint_progress=True,
            lap_arming=0.0,
            lap_invalidation=0.0,
            lap_completion=25.0,
            lap_time=lap_time,
            lap_time_mode="average_speed",
            lap_speed_normalization=5.0,
            offroad=1.0,
            offroad_termination=15.0,
            reverse=2.0,
            stall=0.0,
            stall_speed=0.0,
            slip=0.0,
            action_rate=0.0001,
            jerk=0.0,
            collision=15.0,
            rollover=15.0,
            unrecoverable=15.0,
        )

    @classmethod
    def crawler_completion_focused(cls, *, lap_time: float = 0.0) -> RewardConfig:
        """Return the obstacle-crawl curriculum preset.

        This stage rewards safe net course progress and ordered obstacle exits,
        without pulling the actor back toward the geometric centerline while it
        is choosing a route around a boulder.  Checkpoint credit dominates
        partial-approach shaping, while off-road, collision, and rollover retain
        equal safety impulses.  Once the policy completes the course reliably,
        callers can introduce ``lap_time`` pressure in a later stage.
        """

        return cls(
            # Keep partial-sector failure negative: a 2.53 m approach earns at
            # most about 4.3 dense units on the crawler circuit, while the
            # ordered exit itself contributes ten and safety failures cost 15.
            progress=50.0,
            cross_track=0.25,
            cross_track_deadzone_fraction=0.55,
            heading=0.25,
            lateral_error_improvement=0.0,
            heading_error_improvement=0.0,
            speed_tracking=0.0,
            # Ten crawler exit gates share 100 units: one clean obstacle
            # passage is worth ten while remaining telescoping.
            checkpoint_progress=100.0,
            normalize_checkpoint_progress=True,
            lap_arming=0.0,
            lap_invalidation=0.0,
            lap_completion=25.0,
            lap_time=lap_time,
            lap_time_mode="average_speed",
            lap_speed_normalization=5.0,
            offroad=1.0,
            offroad_termination=15.0,
            reverse=2.0,
            stall=0.0,
            stall_speed=0.0,
            slip=0.0,
            action_rate=0.0001,
            jerk=0.0,
            collision=15.0,
            rollover=15.0,
            unrecoverable=15.0,
        )

    def __post_init__(self) -> None:
        if self.lap_time_mode not in {
            "episode_fraction",
            "reference_ratio",
            "average_speed",
        }:
            raise ValueError(f"unsupported lap_time_mode: {self.lap_time_mode!r}")
        for name in self.__dataclass_fields__:
            if name in {"lap_time_mode", "normalize_checkpoint_progress"}:
                continue
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"reward weight {name} must be finite and non-negative")
        _positive("jerk_scale", self.jerk_scale)
        _positive("jerk_clip", self.jerk_clip)
        _positive("cross_track_cost_clip", self.cross_track_cost_clip)
        if not 0.0 <= self.cross_track_deadzone_fraction < 1.0:
            raise ValueError("cross_track_deadzone_fraction must be finite and lie in [0, 1)")
        _positive("lap_speed_normalization", self.lap_speed_normalization)
        _positive("slip_cost_clip", self.slip_cost_clip)
        _positive("lap_offroad_exposure_limit", self.lap_offroad_exposure_limit)
        # ``reward_terms`` masks every positive-capable shaping component on an
        # unsafe transition and applies exactly one terminal cause by
        # precedence.  Requiring a positive impulse is therefore the sound
        # local safety contract; coupling its magnitude to the (masked) lap
        # bonus made useful sparse completion rewards force destabilizing
        # terminal impulses during early PPO exploration.
        for name in ("collision", "rollover", "offroad_termination", "unrecoverable"):
            _positive(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class EpisodeConfig:
    """Timed-session and safety termination parameters."""

    duration_seconds: float = 120.0
    offroad_grace_seconds: float = 2.0
    rollover_up_z: float = 0.35
    minimum_progress_speed: float = 0.05
    # Terrain rising more than this within one heightfield cell is a wall
    # (scanned walls, posts). A tyre striking it head-on is a collision, like
    # the chassis: on the 1/10 car the front tyres stand ahead of the body.
    # Climbable steps and boulders (the rock gardens reach 0.48 m) are not.
    wall_height: float = 0.5

    def __post_init__(self) -> None:
        _positive("duration_seconds", self.duration_seconds)
        _positive("wall_height", self.wall_height)
        _positive("offroad_grace_seconds", self.offroad_grace_seconds)
        if not math.isfinite(self.rollover_up_z) or not 0 < self.rollover_up_z < 1:
            raise ValueError("rollover_up_z must lie strictly between zero and one")
        _nonnegative("minimum_progress_speed", self.minimum_progress_speed)


LidarPreset = Literal["f1tenth", "sick_tim5xx"]


@dataclass(frozen=True, slots=True)
class LidarConfig:
    """A planar 2-D laser scanner, simulated exactly as the F1TENTH gym does.

    Off by default. The model is ``f1tenth_gym``'s ``ScanSimulator2D``: beams
    ray-marched over a Euclidean distance transform of an occupancy map, beam
    angles from ``-fov/2`` to ``+fov/2`` in ``num_beams - 1`` equal steps,
    looked up in a ``theta_dis``-entry sine/cosine table, ranges capped at
    ``max_range``, then Gaussian noise of ``std_dev`` metres (unclipped). In
    races the scan is also cut short by the other cars' footprints, as the gym
    does. Here the occupancy map comes from the terrain: a cell is an obstacle
    when it rises more than ``obstacle_height`` above its lowest neighbour.

    The ``f1tenth`` preset keeps the gym's defaults (1080 beams over 4.7 rad,
    30 m, 0.01 m noise). ``sick_tim5xx`` switches to the SICK TiM5xx field of
    view of 270 degrees (the -135..+135 degree span of SICK's ``sick_scan_xd``
    driver); set ``num_beams``, ``max_range``, or ``std_dev`` to match a
    particular unit's datasheet.

    ``surface_hits`` (on by default) ends each beam where it enters the
    obstacle cell it marched into, so returns lie on the walls' faces. The
    gym's march stops wherever it lands inside that cell, up to a cell deep,
    which scatters a straight wall into a ripple a cell wide; set it to
    ``False`` to reproduce the gym beam for beam.
    """

    enabled: bool = False
    preset: LidarPreset = "f1tenth"
    num_beams: int = 1080
    fov: float = 4.7
    max_range: float = 30.0
    std_dev: float = 0.01
    eps: float = 0.0001
    theta_dis: int = 2000
    # Mounting point in the chassis frame (m): forward of and above its origin
    # (the car's ``lidar`` site, the f1tenth_gym_ros laser offset).
    mount_x: float = 0.1125
    mount_z: float = 0.092
    obstacle_height: float = 0.1
    # End beams on the face of the obstacle cell they enter (False: the gym's
    # march exactly, which stops anywhere inside that cell).
    surface_hits: bool = True
    # Also append the scan (ranges / max_range) to the state observation.
    in_observation: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        if self.preset not in {"f1tenth", "sick_tim5xx"}:
            raise ValueError(f"unsupported lidar preset: {self.preset!r}")
        if self.preset == "sick_tim5xx" and self.fov == 4.7:
            object.__setattr__(self, "fov", 1.5 * math.pi)
        _integer("num_beams", self.num_beams, minimum=2)
        _integer("theta_dis", self.theta_dis, minimum=8)
        _integer("seed", self.seed, minimum=0)
        if not math.isfinite(self.fov) or not 0 < self.fov <= 2 * math.pi:
            raise ValueError("fov must lie in (0, 2*pi] radians")
        _positive("max_range", self.max_range)
        _nonnegative("std_dev", self.std_dev)
        _positive("eps", self.eps)
        _positive("obstacle_height", self.obstacle_height)
        for name in ("mount_x", "mount_z"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")

    @property
    def angle_increment(self) -> float:
        return self.fov / (self.num_beams - 1)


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
class WarpExecutionConfig:
    """Static MuJoCo-Warp graph and per-world capacity configuration."""

    graph_mode: WarpGraphMode = "warp"
    contact_capacity_per_world: int = 128
    ccd_contact_capacity_per_world: int = 128
    constraint_capacity_per_world: int = 768
    # MuJoCo's per-heightfield/geom candidate storage is the compile-time
    # ``mjMAXCONPAIR`` constant (50), independent of the aggregate capacities
    # above.  Dense authored fields therefore use a bounds-preserving contact
    # proxy while their exact visual mesh remains the depth/render surface.
    # Zero explicitly disables this protection.
    minimum_collision_heightfield_spacing: float = 0.08

    def __post_init__(self) -> None:
        if self.graph_mode not in {"warp", "warp_staged", "warp_staged_ex"}:
            raise ValueError(f"unsupported Warp graph mode: {self.graph_mode!r}")
        for name in (
            "contact_capacity_per_world",
            "ccd_contact_capacity_per_world",
            "constraint_capacity_per_world",
        ):
            _integer(name, getattr(self, name), minimum=1)
        if isinstance(self.minimum_collision_heightfield_spacing, bool):
            raise ValueError(
                "minimum_collision_heightfield_spacing must be a finite non-negative number"
            )
        _nonnegative(
            "minimum_collision_heightfield_spacing",
            self.minimum_collision_heightfield_spacing,
        )
        if self.ccd_contact_capacity_per_world > self.contact_capacity_per_world:
            raise ValueError(
                "ccd_contact_capacity_per_world must not exceed contact_capacity_per_world"
            )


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
    lidar: LidarConfig = field(default_factory=LidarConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    warp_execution: WarpExecutionConfig = field(default_factory=WarpExecutionConfig)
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
        if self.lidar.enabled and resolved != "mjx":
            raise ValueError("the lidar is simulated with the MJX backend")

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
